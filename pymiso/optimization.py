"""Simulated annealing for nonconvex objectives."""

from collections import namedtuple
import math
import operator

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsp_linalg

from .core import PositionCodec, metropolis


AnnealingResult = namedtuple(
    "AnnealingResult",
    "best_position best_value best_values final_positions temperatures",
)


def geometric_schedule(start, stop, num_steps):
    """ Construct a geometrically decreasing, positive schedule.

        Parameters
        ----------
        start, stop : float
            Initial and final positive temperatures.
        num_steps : int
            Number of temperatures. A single step uses the start value.

        Returns
        -------
        (num_steps,) jax.Array
            Temperatures in decreasing order.
    """
    start, stop = float(start), float(stop)
    num_steps = operator.index(num_steps)
    if (num_steps < 1 or not all(map(math.isfinite, (start, stop)))
            or not 0 < stop <= start):
        raise ValueError("Expected positive temperatures with stop <= start.")
    return jnp.geomspace(start, stop, num_steps)


def _temperature_array(temperatures, dtype):
    temperatures = jnp.asarray(temperatures, dtype=dtype)
    if temperatures.ndim != 1 or temperatures.size < 1:
        raise ValueError("Expected a nonempty vector of temperatures.")
    if (not bool(jnp.all(jnp.isfinite(temperatures) & (temperatures >= 0)))
            or bool(jnp.any(temperatures[1:] > temperatures[:-1]))):
        raise ValueError("Temperatures must be finite and nonincreasing.")
    return temperatures


def _positive_step_size(step_size):
    step_size = float(step_size)
    if not math.isfinite(step_size) or step_size <= 0:
        raise ValueError("The step size must be finite and positive.")
    return step_size


def _anneal(key, initial, objective, temperatures, transition, num_chains,
            resample_every):
    positions = jnp.broadcast_to(initial, (num_chains, *initial.shape))
    start_value = jnp.asarray(objective(initial))
    if start_value.ndim or not bool(jnp.isfinite(start_value)):
        raise ValueError("The initial objective must be a finite scalar.")
    values = jnp.broadcast_to(start_value, (num_chains,))

    def advance(carry, item):
        positions, values, best_position, best_value, key = carry
        iteration, temperature = item
        key, move_key, resample_key = jax.random.split(key, 3)
        move_keys = jax.random.split(move_key, num_chains)

        positions, values = jax.vmap(transition, in_axes=(0, 0, 0, None))(
            move_keys, positions, values, temperature)
        best_index = jnp.argmin(values)
        improved = values[best_index] < best_value
        candidate = positions[best_index]
        best_position = jnp.where(improved, candidate, best_position)
        best_value = jnp.where(improved, values[best_index], best_value)

        if resample_every:
            def resample(_):
                indices = jax.random.categorical(
                    resample_key, values[best_index] - values,
                    shape=(num_chains - 1,))
                indices = jnp.concatenate((best_index[None], indices))
                return positions[indices], values[indices]

            positions, values = jax.lax.cond(
                (iteration + 1) % resample_every == 0, resample,
                lambda _: (positions, values), None)

        return (positions, values, best_position, best_value, key), best_value

    @jax.jit
    def run(carry):
        return jax.lax.scan(advance, carry,
                            (jnp.arange(temperatures.size), temperatures))

    carry = positions, values, initial, start_value, key
    final, history = run(carry)
    history = jnp.concatenate((start_value[None], history))
    return final[2], final[3], history, final[0]


def simulated_annealing(key, objective, initial_position, temperatures, *,
                        step_size=0.1, feasible=None):
    """ Minimize an objective using Gaussian random-walk annealing.

        Parameters
        ----------
        key : jax.Array
            JAX random key.
        objective : callable
            Scalar objective evaluated on an input vector or floating PyTree.
        initial_position : PyTree
            Feasible starting point.
        temperatures : (num_steps,) array-like
            Nonnegative, nonincreasing temperatures. At zero the chain
            accepts only moves that preserve or lower the objective.
        step_size : float
            Standard deviation of the Gaussian random-walk proposal.
        feasible : callable, optional
            Boolean predicate on the structure of the initial position.

        Returns
        -------
        AnnealingResult
            Best point and objective, best-value trace including the start,
            final points, and the schedule used.
    """
    codec = PositionCodec(initial_position)
    initial = codec.pack(initial_position)
    temperatures = _temperature_array(temperatures, initial.dtype)
    step_size = _positive_step_size(step_size)

    if feasible is not None and not bool(feasible(initial_position)):
        raise ValueError("The starting position must be feasible.")

    def flat_objective(position):
        return jnp.asarray(objective(codec.unpack(position)), initial.dtype)

    def transition(key, position, value, temperature):
        noise_key, choice_key = jax.random.split(key)
        proposal = position + step_size * jax.random.normal(
            noise_key, position.shape, dtype=position.dtype)
        allowed = jnp.all(jnp.isfinite(proposal))

        if feasible is not None:
            allowed = allowed & feasible(codec.unpack(proposal))

        proposed_value = flat_objective(jnp.where(allowed, proposal, position))
        safe_temperature = jnp.where(temperature > 0, temperature, 1.0)
        accepted, _ = metropolis(choice_key,
                                 (value - proposed_value) / safe_temperature)
        descent = proposed_value <= value
        accepted = jnp.where(temperature > 0, accepted, descent)
        accepted = allowed & jnp.isfinite(proposed_value) & accepted
        return (jnp.where(accepted, proposal, position),
                jnp.where(accepted, proposed_value, value))

    best, value, history, final = _anneal(
        key, initial, flat_objective, temperatures, transition, 1, 0)
    return AnnealingResult(codec.unpack(best), value, history,
                           codec.unpack_draws(final), temperatures)


def interacting_dikin_annealing(key, objective, initial_position, domain,
                               temperatures, *, step_size=0.01, num_chains=5,
                               resample_every=50, regularization=1e-6):
    """ Minimize a polytope-constrained objective with interacting chains.

        The annealed Dikin dynamics use the inverse barrier Hessian. At
        resampling times the current best particle is retained and the other
        particles are sampled with probabilities proportional to exp(-f).

        Parameters
        ----------
        key : jax.Array
            JAX random key.
        objective : callable
            Differentiable scalar objective on the position structure.
        initial_position : PyTree
            Strictly interior starting point for all particles.
        domain : Polytope or Box
            Geometry in the packed coordinates of the initial position.
        temperatures : (num_steps,) array-like
            Nonnegative, nonincreasing temperatures. Zero uses deterministic
            barrier-preconditioned descent.
        step_size, regularization : float
            Integration step and nonnegative added metric precision.
        num_chains, resample_every : int
            Ensemble size and number of updates between resampling. Zero
            for the latter runs independent annealing replicas.

        Returns
        -------
        AnnealingResult
            Best feasible point, objective trace, and final ensemble.

        References
        ----------
        Chok and Petzinna, Constrained Dikin--Langevin diffusion for
        polyhedra, Section 3.3. https://arxiv.org/abs/2510.04582
    """
    codec = PositionCodec(initial_position)
    initial = codec.pack(initial_position)
    temperatures = _temperature_array(temperatures, initial.dtype)
    step_size = _positive_step_size(step_size)
    regularization = float(regularization)
    num_chains = operator.index(num_chains)
    resample_every = operator.index(resample_every)

    if num_chains < 1 or resample_every < 0:
        raise ValueError("Expected positive chains and nonnegative period.")
    if not math.isfinite(regularization) or regularization < 0:
        raise ValueError("Regularization must be finite and nonnegative.")
    if not bool(domain.interior(initial)):
        raise ValueError("The starting position must be strictly interior.")

    def flat_objective(position):
        return jnp.asarray(objective(codec.unpack(position)), initial.dtype)

    gradient = jax.grad(flat_objective)

    def transition(key, position, value, temperature):
        chol, divergence = domain.dikin_terms(position, regularization)
        force = jsp_linalg.cho_solve((chol, True), gradient(position))
        normal = jax.random.normal(key, position.shape, dtype=position.dtype)
        noise = jsp_linalg.solve_triangular(chol.T, normal, lower=False)
        proposal = (position + step_size * (temperature * divergence - force)
                    + jnp.sqrt(2 * step_size * temperature) * noise)

        interior = jnp.all(jnp.isfinite(proposal))
        interior = interior & domain.interior(proposal)
        candidate = jnp.where(interior, proposal, position)
        proposed_value = flat_objective(candidate)
        accepted = interior & jnp.isfinite(proposed_value)
        return (jnp.where(accepted, candidate, position),
                jnp.where(accepted, proposed_value, value))

    best, value, history, final = _anneal(
        key, initial, flat_objective, temperatures, transition, num_chains,
        resample_every if num_chains > 1 else 0)
    return AnnealingResult(codec.unpack(best), value, history,
                           codec.unpack_draws(final), temperatures)
