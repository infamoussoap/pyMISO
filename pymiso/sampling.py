"""Compiled chain execution and finite warmup."""

from copy import copy
from math import log
from operator import index

import jax
import jax.numpy as jnp

from . import diagnostics
from .core import PositionCodec, Target


class SamplingResult:
    """ Post-warmup draws, transition diagnostics, and final chain state.

        Each draw leaf begins with chain and draw axes. The remaining axes
        match the corresponding parameter in the initial position.
    """

    def __init__(self, draws, info, final_state, kernel):
        self.draws = draws
        self.info = info
        self.final_state = final_state
        self.kernel = kernel
        self.weights = info.weight

    def _diagnostic_draws(self):
        if getattr(self.kernel, "weighted", False):
            raise ValueError("Standard R-hat and ESS require equal weights.")

        return self.draws

    @property
    def rhat(self):
        return diagnostics.rhat(self._diagnostic_draws())

    @property
    def ess(self):
        return diagnostics.ess(self._diagnostic_draws())

    @property
    def ess_tail(self):
        return diagnostics.ess(self._diagnostic_draws(), method="tail")

    def expectation(self, observable=None):
        """Estimate a parameter mean or a JAX observable using draw weights."""
        values = self.draws
        if observable is not None:
            values = jax.vmap(jax.vmap(observable))(values)

        weights = self.weights / jnp.sum(self.weights)
        return jax.tree.map(lambda x: jnp.tensordot(weights, x, axes=2),
                            values)


def _map_chains(function, arguments, chain_method):
    if chain_method == "vectorized":
        return jax.vmap(function)(*arguments)

    return jax.lax.map(lambda args: function(*args), arguments)


def _initialize(kernel, keys, positions):
    states = jax.jit(jax.vmap(lambda key, x: kernel.init(x, key=key)))(
        keys, positions
    )
    if not bool(jnp.all(jnp.isfinite(states.log_density))):
        raise ValueError("Each initial position must have finite log density.")

    if states.gradient is not None:
        if not bool(jnp.all(jnp.isfinite(states.gradient))):
            raise ValueError("Each initial position needs a finite gradient.")

    return states


def _simulate(kernel, keys, states, num_draws, chain_method):
    def chain(key, state):
        def transition(carry, unused):
            key, state = carry
            key, subkey = jax.random.split(key)
            state, info = kernel.step(subkey, state)
            return (key, state), (state.position, info)

        (_, final), history = jax.lax.scan(transition, (key, state),
                                           None, length=num_draws)
        return final, history

    run = jax.jit(lambda k, s: _map_chains(chain, (k, s), chain_method))
    return run(keys, states)


def _step_size_window(kernel, key, states, length, target_accept,
                      chain_method):
    initial = jnp.asarray(log(kernel.step_size), dtype=states.position.dtype)
    anchor = initial + jnp.log(10.0)

    def transition(carry, iteration):
        key, states, error, log_step, log_average = carry
        key, subkey = jax.random.split(key)
        keys = jax.random.split(subkey, states.position.shape[0])
        tuned = copy(kernel)
        tuned.step_size = jnp.exp(log_step)
        states, info = _map_chains(tuned.step, (keys, states), chain_method)

        probability = jnp.mean(info.acceptance_probability)
        probability = jnp.where(jnp.isfinite(probability), probability, 0)
        error += (target_accept - probability - error) / (iteration + 10)
        log_step = jnp.clip(anchor - jnp.sqrt(iteration) * error / 0.05,
                            -20, 5)
        log_average += iteration ** -0.75 * (log_step - log_average)
        return (key, states, error, log_step, log_average), states.position

    def run(key, states):
        carry = (key, states, jnp.zeros_like(initial), initial, initial)
        iterations = jnp.arange(1, length + 1, dtype=initial.dtype)
        (_, states, _, _, average), positions = jax.lax.scan(
            transition, carry, iterations
        )
        return states, jnp.exp(average), positions

    return jax.jit(run)(key, states)


def _warmup(kernel, key, states, length, target_accept, adapt_metric,
            chain_method):
    keys = jax.random.split(key, 3)
    first = length // 2 if adapt_metric and length >= 20 else length
    states, step_size, positions = _step_size_window(
        kernel, keys[0], states, first, target_accept, chain_method
    )

    if first == length:
        return kernel.with_parameters(float(step_size)), states

    metric = jnp.maximum(jnp.var(positions[first // 2:], axis=(0, 1)), 1e-3)
    if not bool(jnp.all(jnp.isfinite(metric))):
        raise ValueError("Warmup could not estimate a finite diagonal metric.")

    tuned = kernel.with_parameters(float(step_size), metric=metric)
    init_keys = jax.random.split(keys[1], states.position.shape[0])
    states = _initialize(tuned, init_keys, states.position)
    states, step_size, _ = _step_size_window(
        tuned, keys[2], states, length - first, target_accept, chain_method
    )
    return tuned.with_parameters(float(step_size)), states


def sample(kernel, key, initial_position, num_draws, *, num_chains=1,
           chain_positions=None, num_warmup=0, adapt_step_size=True,
           adapt_metric=False, target_accept=None, chain_method="vectorized"):
    """ Draw post-warmup samples using a JAX transition kernel.

        Parameters
        ----------
        kernel : object
            Sampler with `init(position, key=key)` and `step(key, state)`.
            Give the sampler a `Target` to use a structured log density.
        key : jax.Array
            JAX random key for initialization, warmup, and sampling.
        initial_position : jax.Array or PyTree
            Reference position. Shared by all chains unless explicit chain
            positions are supplied.
        num_draws : int
            Number of production draws per chain.
        num_chains : int, optional
            Number of independently seeded chains.
        chain_positions : sequence, optional
            One position per chain, each matching `initial_position`.
        num_warmup : int, optional
            Number of discarded transitions before production.
        adapt_step_size : bool, optional
            Tune the step size when the kernel supports warmup tuning.
        adapt_metric : bool, optional
            Also estimate a diagonal metric during sufficiently long warmup.
        target_accept : float, optional
            Acceptance target, with the kernel's default used when omitted.
        chain_method : {"vectorized", "sequential"}, optional
            Batch chains or run each chain through the compiled loop in turn.

        Returns
        -------
        SamplingResult
            Post-warmup draws and transition diagnostics.
    """
    num_draws, num_chains = index(num_draws), index(num_chains)
    num_warmup = index(num_warmup)
    if num_draws < 1 or num_chains < 1 or num_warmup < 0:
        raise ValueError("Use positive draws/chains and nonnegative warmup.")

    if chain_method not in ("vectorized", "sequential"):
        raise ValueError("Use 'vectorized' or 'sequential' chains.")

    if target_accept is None:
        target_accept = getattr(kernel, "warmup_acceptance",
                                getattr(kernel, "target_accept", 0.8))

    if not 0 < target_accept < 1:
        raise ValueError("Target acceptance must be between zero and one.")

    target = getattr(kernel, "target", None)
    codec = (target.codec if isinstance(target, Target)
             else PositionCodec(initial_position))
    initial = codec.pack(initial_position)

    if chain_positions is None:
        positions = jnp.broadcast_to(initial, (num_chains, initial.size))
    else:
        if len(chain_positions) != num_chains:
            raise ValueError("Supply an initial position for every chain.")

        positions = jnp.stack([codec.pack(x) for x in chain_positions])

    initialize, warmup, production = jax.random.split(key, 3)
    states = _initialize(kernel, jax.random.split(initialize, num_chains),
                         positions)

    if num_warmup:
        tunable = (hasattr(kernel, "with_parameters")
                   and getattr(kernel, "preserves_target", True)
                   and getattr(kernel, "supports_warmup", True))
        if adapt_step_size and tunable:
            kernel, states = _warmup(kernel, warmup, states, num_warmup,
                                     target_accept, adapt_metric, chain_method)
        else:
            keys = jax.random.split(warmup, num_chains)
            states, _ = _simulate(kernel, keys, states, num_warmup,
                                  chain_method)

    keys = jax.random.split(production, num_chains)
    states, (positions, info) = _simulate(kernel, keys, states, num_draws,
                                          chain_method)
    return SamplingResult(codec.unpack_draws(positions), info, states, kernel)
