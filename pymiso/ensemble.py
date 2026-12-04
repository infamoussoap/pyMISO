"""Memoryless two-system MALA and MAKLA with cross-fitted metrics."""

from collections import namedtuple
import math
import operator

import jax
import jax.numpy as jnp

from .core import Target
from .kernels.standard import MAKLA, MALA


TwoSystemResult = namedtuple(
    "TwoSystemResult",
    "draws final_positions accepted acceptance_probability "
    "gradient_evaluations preconditioners",
)


def two_system_sample(key, target, initial_positions, num_draws, *,
                      method="mala", step_size=0.1, friction=1.0,
                      regularization=1e-3, warmup=0):
    """ Sample with two alternating, conditionally adapted groups.

        Each group uses a diagonal sample covariance computed from the
        other group. Holding that covariance fixed while updating a group
        preserves its conditional target. With MAKLA, stored momenta are
        standardized so each group's physical momenta have the current
        conditional Gaussian covariance after a metric change.

        Parameters
        ----------
        key : jax.Array
            JAX random key.
        target : Target or callable
            Unnormalized log density on the input position structure.
        initial_positions : sequence of sequence of PyTree
            Exactly two equally sized groups of at least two positions.
        num_draws, warmup : int
            Recorded iterations and initial unrecorded iterations.
        method : {'mala', 'makla'}
            Target-invariant local transition applied to each particle.
        step_size, friction, regularization : float
            Fixed local step, MAKLA friction, and positive ridge added to
            each cross-fitted diagonal covariance.

        Returns
        -------
        TwoSystemResult
            Draw leaves have shape (draw, 2, particle, *parameter_shape).
            Acceptance and gradient counts have shape (draw, 2, particle).
            Metrics are in packed coordinates. For between-run diagnostics,
            use independently seeded two-system runs.

        References
        ----------
        Chok et al., Divide, Interact, Sample: The Two-System Paradigm.
        https://arxiv.org/abs/2509.09162
    """
    groups = tuple(map(tuple, initial_positions))
    if (len(groups) != 2 or len(groups[0]) != len(groups[1])
            or len(groups[0]) < 2):
        raise ValueError("Expected two equal-sized groups of at least two.")
    num_draws, warmup = map(operator.index, (num_draws, warmup))
    if num_draws < 1 or warmup < 0:
        raise ValueError("Expected positive draws and nonnegative warmup.")
    regularization = float(regularization)
    if not math.isfinite(regularization) or regularization <= 0:
        raise ValueError("Regularization must be finite and positive.")

    if not isinstance(target, Target):
        target = Target(target, groups[0][0])
    positions = jnp.stack([jnp.stack([target.codec.pack(x) for x in group])
                           for group in groups])
    kinetic = method == "makla"
    if kinetic:
        base_kernel = MAKLA(target, step_size, friction)
    elif method == "mala":
        base_kernel = MALA(target, step_size)
    else:
        raise ValueError("Expected method 'mala' or 'makla'.")

    key, init_key = jax.random.split(key)
    init_keys = jax.random.split(init_key, positions.shape[:2])
    states = jax.vmap(jax.vmap(base_kernel.init))(positions, init_keys)
    if not bool(jnp.all(jnp.isfinite(states.log_density))):
        raise ValueError("All starting positions must have finite density.")

    def update(group, reference, key):
        metric = jnp.var(reference.position, axis=0, ddof=1) + regularization
        kernel = base_kernel._with_diagonal(metric)
        keys = jax.random.split(key, group.position.shape[0])

        if kinetic:
            factor = jnp.sqrt(metric)
            group = group._replace(momentum=group.momentum / factor)

        group, info = jax.vmap(kernel.step)(keys, group)

        if kinetic:
            group = group._replace(momentum=group.momentum * factor)

        return group, info, metric

    def sweep(carry, _):
        left, right, key = carry
        key, left_key, right_key = jax.random.split(key, 3)
        left, left_info, left_metric = update(left, right, left_key)
        right, right_info, right_metric = update(right, left, right_key)

        stats = (jnp.stack((left.position, right.position)),
                 jnp.stack((left_info.accepted, right_info.accepted)),
                 jnp.stack((left_info.acceptance_probability,
                            right_info.acceptance_probability)),
                 jnp.stack((left_info.gradient_evaluations,
                            right_info.gradient_evaluations)),
                 jnp.stack((left_metric, right_metric)))
        return (left, right, key), stats

    @jax.jit
    def run(carry):
        carry = jax.lax.fori_loop(0, warmup, lambda _, t: sweep(t, None)[0],
                                  carry)
        return jax.lax.scan(sweep, carry, None, length=num_draws)

    left = jax.tree.map(lambda x: x[0], states)
    right = jax.tree.map(lambda x: x[1], states)
    final, (draws, accepted, probability, grad_cost, metrics) = run(
        (left, right, key))
    final_positions = jnp.stack((final[0].position, final[1].position))
    return TwoSystemResult(target.codec.unpack_draws(draws),
                           target.codec.unpack_draws(final_positions),
                           accepted, probability, grad_cost, metrics)
