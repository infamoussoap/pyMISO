"""Replica exchange across temperature and constraint paths."""

from collections import namedtuple
import math
import operator

import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp

from .core import PositionCodec, metropolis


TemperingResult = namedtuple(
    "TemperingResult",
    "cold_draws replica_draws swap_attempts swap_accepts replica_ids "
    "round_trips",
)
SMCResult = namedtuple("SMCResult", "particles log_normalizer_ratio "
                       "effective_sample_sizes")


def _flatten_targets(codec, targets):
    def flatten(target):
        return lambda position: target(codec.unpack(position))

    return tuple(map(flatten, targets))


def _path_kernels(kernel_factory, log_densities):
    kernels = tuple(map(kernel_factory, log_densities))
    if any(not getattr(kernel, "preserves_target", False)
           for kernel in kernels):
        raise ValueError("Every path member needs a target-invariant kernel.")
    return kernels


def _inverse_temperatures(values, allow_zero):
    betas = tuple(map(float, values))
    if (len(betas) < 2 or betas[0] != 1.0
            or any(not math.isfinite(beta) or beta < 0 for beta in betas)
            or any(a < b for a, b in zip(betas, betas[1:]))
            or (not allow_zero and betas[-1] == 0.0)):
        raise ValueError("Expected a decreasing inverse-temperature ladder "
                         "starting at 1 with a valid endpoint.")
    return betas


def energy_targets(log_density, inverse_temperatures):
    """ Build the path with log densities beta * log_density(position).

        Parameters
        ----------
        log_density : callable
            Unnormalized density on a flat vector or floating PyTree.
        inverse_temperatures : iterable of float
            Nonincreasing positive coefficients starting at 1. Each
            resulting target must be normalizable.

        Returns
        -------
        tuple of callable
            Log densities ordered from cold to hot.
    """
    betas = _inverse_temperatures(inverse_temperatures, allow_zero=False)
    return tuple(lambda position, beta=beta: beta * log_density(position)
                 for beta in betas)


def likelihood_targets(log_prior, log_likelihood, inverse_temperatures):
    """ Build a likelihood-tempered path from posterior to prior.

        Parameters
        ----------
        log_prior, log_likelihood : callable
            Scalar functions of the same position structure.
        inverse_temperatures : iterable of float
            Nonincreasing coefficients between 0 and 1, starting at 1.

        Returns
        -------
        tuple of callable
            Log densities ordered from cold to hot.
    """
    betas = _inverse_temperatures(inverse_temperatures, allow_zero=True)

    def tempered(beta):
        if beta == 0.0:
            return log_prior

        def log_density(position):
            return log_prior(position) + beta * log_likelihood(position)

        return log_density

    return tuple(tempered(beta) for beta in betas)


def soft_constraint_targets(log_density, violation, strengths):
    """ Build a hard cold target and quadratic-penalty hot targets.

        Parameters
        ----------
        log_density : callable
            Scalar log density on an extension of the feasible set. It
            must agree with the desired log density on that set.
        violation : callable
            Nonnegative scalar violation, zero exactly on the feasible set.
        strengths : iterable of float
            At least one finite, nonnegative penalty coefficient, ordered
            from strongest to weakest. Each path member must be normalizable.

        Returns
        -------
        tuple of callable
            Hard target followed by soft targets.
    """
    penalties = tuple(map(float, strengths))
    if (not penalties or any(not math.isfinite(s) or s < 0 for s in penalties)
            or any(a < b for a, b in zip(penalties, penalties[1:]))):
        raise ValueError("Expected decreasing, nonnegative penalty strengths.")

    def hard_target(position):
        value = jnp.asarray(log_density(position))
        return jnp.where(violation(position) <= 0, value, -jnp.inf)

    def soft_target(strength):
        if strength == 0.0:
            return log_density

        def log_target(position):
            return log_density(position) - strength * violation(position) ** 2

        return log_target

    return (hard_target, *map(soft_target, penalties))


def _swap(key, states, labels, kernels, log_densities, index):
    left, right = states[index:index + 2]
    left_density, right_density = log_densities[index:index + 2]
    decide, left_key, right_key = jax.random.split(key, 3)

    log_ratio = (
        left_density(right.position) + right_density(left.position)
        - left.log_density - right.log_density
    )
    swapped, _ = metropolis(decide, log_ratio)

    def exchange(_):
        new_left = kernels[index].init(right.position, left_key)
        new_right = kernels[index + 1].init(left.position, right_key)
        return new_left, new_right

    pair = jax.lax.cond(swapped, exchange, lambda _: (left, right), None)
    exchanged = labels.at[index].set(labels[index + 1])
    exchanged = exchanged.at[index + 1].set(labels[index])
    labels = jnp.where(swapped, exchanged, labels)
    return (*states[:index], *pair, *states[index + 2:]), labels, swapped


def parallel_tempering(key, targets, kernel_factory, initial_positions,
                       num_draws, *, steps_per_swap=1,
                       swap_schedule="alternating"):
    """ Run adjacent replica exchange with fixed invariant local kernels.

        Parameters
        ----------
        key : jax.Array
            JAX random key.
        targets : sequence of callable
            Scalar log densities, ordered from the cold target through hot
            or softened targets. Each accepts the initial position structure.
        kernel_factory : callable
            Receives a flat-vector log density and returns a kernel that
            preserves its target. The kernel's init draws any auxiliary state.
        initial_positions : sequence of PyTree
            One floating vector or identically structured PyTree per replica.
        num_draws, steps_per_swap : int
            Number of rounds and local steps in each round.
        swap_schedule : {'alternating', 'random'}
            Alternate the even and odd disjoint edge sets, or select their
            parity independently each round for a reversible swap update.

        Returns
        -------
        TemperingResult
            Cold and replica draws have leading shape (draw,) or
            (draw, replica), followed by the input leaf shape. Swap attempts
            and acceptances have shape (draw, replica - 1). Replica IDs
            follow walkers, and round-trip counts are indexed by walker.
    """
    targets = tuple(targets)
    initial_positions = tuple(initial_positions)
    replicas = len(targets)
    num_draws = operator.index(num_draws)
    steps_per_swap = operator.index(steps_per_swap)

    if replicas < 2 or len(initial_positions) != replicas:
        raise ValueError("Expected at least two targets and one start each.")
    if num_draws < 1 or steps_per_swap < 1:
        raise ValueError("Expected positive draw and local-step counts.")
    if swap_schedule not in ("alternating", "random"):
        raise ValueError("Expected swap schedule 'alternating' or 'random'.")

    codec = PositionCodec(initial_positions[0])
    positions = tuple(map(codec.pack, initial_positions))

    log_densities = _flatten_targets(codec, targets)
    kernels = _path_kernels(kernel_factory, log_densities)

    key, init_key = jax.random.split(key)
    init_keys = jax.random.split(init_key, replicas)
    states = tuple(kernel.init(position, init_key)
                   for kernel, position, init_key in
                   zip(kernels, positions, init_keys))
    if any(not bool(jnp.isfinite(state.log_density)) for state in states):
        raise ValueError("Each starting position must have finite density.")

    labels = jnp.arange(replicas, dtype=jnp.int32)
    phase = jnp.zeros_like(labels).at[0].set(1)
    trips = jnp.zeros_like(labels)

    def round_step(carry, iteration):
        states, labels, phase, trips, key = carry
        key, local_key, swap_key = jax.random.split(key, 3)
        local_keys = jax.random.split(local_key, replicas)
        if swap_schedule == "random":
            swap_key, schedule_key = jax.random.split(swap_key)
            parity = jax.random.bernoulli(schedule_key)
        else:
            parity = iteration % 2
        swap_keys = jax.random.split(swap_key, replicas - 1)

        def advance(kernel, state, local_key):
            def step(index, state):
                return kernel.step(jax.random.fold_in(local_key, index),
                                   state)[0]

            return jax.lax.fori_loop(0, steps_per_swap, step, state)

        states = tuple(advance(kernel, state, k) for kernel, state, k
                       in zip(kernels, states, local_keys))
        attempts = (jnp.arange(replicas - 1) % 2 == parity)
        attempts = attempts | (replicas == 2)
        acceptances = []

        for index, swap_key in enumerate(swap_keys):
            def attempt(operand):
                states, labels = operand
                return _swap(swap_key, states, labels, kernels,
                             log_densities, index)

            def skip(operand):
                return (*operand, jnp.bool_(False))

            states, labels, accepted = jax.lax.cond(
                attempts[index], attempt, skip, (states, labels))
            acceptances.append(accepted)

        cold, hot = labels[0], labels[-1]
        trips = trips.at[cold].add((phase[cold] == 2).astype(trips.dtype))
        hot_phase = jnp.where(phase[hot] == 1, 2, phase[hot])
        phase = phase.at[cold].set(1).at[hot].set(hot_phase)

        positions = jnp.stack([state.position for state in states])
        carry = states, labels, phase, trips, key
        return carry, (positions, attempts, jnp.stack(acceptances), labels)

    @jax.jit
    def run(carry):
        return jax.lax.scan(round_step, carry, jnp.arange(num_draws))

    final, history = run((states, labels, phase, trips, key))
    draws, attempts, acceptances, replica_ids = history
    cold_draws = codec.unpack_draws(draws[:, 0])
    replica_draws = codec.unpack_draws(draws)
    return TemperingResult(cold_draws, replica_draws, attempts, acceptances,
                           replica_ids, final[3])


def _systematic_indices(key, weights):
    count = weights.size
    offset = jax.random.uniform(key, dtype=weights.dtype)
    quantiles = (jnp.arange(count, dtype=weights.dtype) + offset) / count
    quantiles = jnp.minimum(quantiles, jnp.nextafter(1.0, 0.0))
    cumulative = jnp.cumsum(weights)
    cumulative /= cumulative[-1]
    return jnp.searchsorted(cumulative, quantiles, side="right")


def annealed_smc(key, targets, kernel_factory, initial_particles, *,
                 mutation_steps=1):
    """ Run annealed sequential Monte Carlo with systematic resampling.

        Parameters
        ----------
        key : jax.Array
            JAX random key.
        targets : sequence of callable
            Unnormalized log densities, ordered from base to final target.
            Each target's support must lie within the preceding support.
        kernel_factory : callable
            Receives a flat-vector log density and constructs a kernel that
            preserves that target, with any support restrictions enforced.
        initial_particles : sequence of PyTree
            Independent draws from the normalized base distribution. All
            particles must have the same parameter shapes and structure.
        mutation_steps : int
            Kernel steps per particle after resampling at each stage.

        Returns
        -------
        SMCResult
            Equally weighted final particles, the estimated log ratio of the
            final and base normalizing constants, and the incremental ESS
            at each stage before resampling.

        References
        ----------
        Del Moral, Doucet, and Jasra, Sequential Monte Carlo Samplers.
        https://doi.org/10.1111/j.1467-9868.2006.00553.x
    """
    targets = tuple(targets)
    particles = tuple(initial_particles)
    mutation_steps = operator.index(mutation_steps)
    if len(targets) < 2 or not particles or mutation_steps < 1:
        raise ValueError("Expected a path, particles, and positive mutations.")

    codec = PositionCodec(particles[0])
    positions = jnp.stack(tuple(map(codec.pack, particles)))
    log_densities = _flatten_targets(codec, targets)
    kernels = _path_kernels(kernel_factory, log_densities[1:])
    count = positions.shape[0]

    initial_density = jax.vmap(log_densities[0])(positions)
    if not bool(jnp.all(jnp.isfinite(initial_density))):
        raise ValueError("Initial particles must have finite base density.")

    def mutate(kernel, positions, key):
        key, init_key = jax.random.split(key)
        states = jax.vmap(kernel.init)(positions,
                                      jax.random.split(init_key, count))

        def step(index, states):
            keys = jax.random.split(jax.random.fold_in(key, index), count)
            return jax.vmap(kernel.step)(keys, states)[0]

        return jax.lax.fori_loop(0, mutation_steps, step, states).position

    @jax.jit
    def run(key, positions):
        log_ratio = jnp.zeros((), dtype=positions.dtype)
        valid = jnp.bool_(True)
        effective_sizes = []

        for old_density, new_density, kernel in zip(
                log_densities, log_densities[1:], kernels):
            key, resample_key, mutation_key = jax.random.split(key, 3)
            increments = jax.vmap(new_density)(positions)
            increments -= jax.vmap(old_density)(positions)
            log_sum = logsumexp(increments)
            valid = valid & jnp.isfinite(log_sum)

            def advance(positions):
                weights = jnp.exp(increments - log_sum)
                ess = jnp.reciprocal(jnp.sum(weights ** 2))
                indices = _systematic_indices(resample_key, weights)
                positions = mutate(kernel, positions[indices], mutation_key)
                return positions, ess.astype(positions.dtype)

            positions, ess = jax.lax.cond(
                valid, advance, lambda x: (x, jnp.zeros((), x.dtype)),
                positions)
            log_ratio = log_ratio + log_sum - jnp.log(count)
            effective_sizes.append(ess)

        return positions, log_ratio, jnp.stack(effective_sizes), valid

    positions, log_ratio, ess, valid = run(key, positions)
    if not bool(valid):
        raise ValueError("A stage has no finite particle weight sum.")
    return SMCResult(codec.unpack_draws(positions), log_ratio, ess)
