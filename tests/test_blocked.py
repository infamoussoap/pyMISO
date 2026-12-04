"""Verify invariant composition through a centered parameter update."""

import jax
import jax.numpy as jnp
import numpy as np

from pyforge.core import KernelInfo, Target
from pyforge.kernels.blocked import BlockedKernel, ConditionalBlock
from pyforge.kernels.laplace_reference import (
    GaussianReference, LaplaceReferenceHMC,
)
from pyforge.kernels.standard import RandomWalkMetropolis
from pyforge.sampling import sample


def _normal(x):
    return -0.5 * jnp.vdot(x, x)


def _model(position):
    return _normal(position["innovation"]) + _normal(position["log_scale"])


def _physical(position):
    return position["innovation"] * jnp.exp(position["log_scale"])


def _centered_density(log_scale, physical):
    innovation = physical * jnp.exp(-log_scale)
    return _normal(innovation) + _normal(log_scale) - log_scale[0]


def _replace_scale(position, log_scale, physical):
    return {"innovation": physical * jnp.exp(-log_scale),
            "log_scale": log_scale}


def _centered_block(reference):
    def kernel_for(physical):
        return LaplaceReferenceHMC(
            lambda scale: _centered_density(scale, physical), reference,
            step_size=0.15, n_steps=4,
        )

    return ConditionalBlock(kernel_for, lambda p: p["log_scale"],
                            _replace_scale, condition=_physical)


def test_centered_block_preserves_physical_field():
    initial = {"innovation": jnp.array([0.7]), "log_scale": jnp.array([0.2])}
    target = Target(_model, initial)
    reference = GaussianReference(jnp.zeros(1), jnp.ones(1))
    kernel = BlockedKernel(target, [_centered_block(reference)])
    state = kernel.init(target.codec.pack(initial))
    keys = jax.random.split(jax.random.key(16), 24)

    advance = jax.jit(jax.vmap(kernel.step, in_axes=(0, None)))
    final, info = advance(keys, state)
    positions = target.codec.unpack_draws(final.position)

    assert jnp.any(info.blocks[0].accepted)
    assert jnp.any(positions["log_scale"] != initial["log_scale"])
    np.testing.assert_allclose(_physical(positions),
                               jnp.broadcast_to(_physical(initial), (24, 1)),
                               rtol=2e-6)


def test_blocked_lr_hmc_preserves_joint_gaussian_and_reports_block_info():
    initial = {"innovation": jnp.zeros(1), "log_scale": jnp.zeros(1)}
    target = Target(_model, initial)
    reference = GaussianReference(jnp.zeros(1), jnp.ones(1))
    field = ConditionalBlock(
        lambda _: LaplaceReferenceHMC(_normal, reference, n_steps=2),
        lambda p: p["innovation"],
        lambda p, value, _: {"innovation": value, "log_scale": p["log_scale"]},
    )
    kernel = BlockedKernel(target, [field, _centered_block(reference)])

    key, starts = jax.random.split(jax.random.key(8))
    positions = jax.random.normal(starts, (2048, 2))
    states = jax.vmap(kernel.init)(positions)
    keys = jax.random.split(key, len(positions))
    final, _ = jax.jit(jax.vmap(kernel.step))(keys, states)
    np.testing.assert_allclose(final.position.mean(axis=0), 0, atol=0.08)
    np.testing.assert_allclose(final.position.var(axis=0), 1, atol=0.12)

    result = sample(kernel, key, initial, 16, num_chains=2)
    assert result.draws["log_scale"].shape == (2, 16, 1)
    assert result.info.blocks[0].accepted.shape == (2, 16)
    assert result.info.blocks[1].accepted.shape == (2, 16)
    np.testing.assert_array_equal(result.info.gradient_evaluations, 8)
    np.testing.assert_array_equal(result.weights, 1)


def test_invalid_merge_keeps_previous_state_and_later_blocks_run():
    def log_density(position):
        return jnp.where(jnp.abs(position[0]) < 1, _normal(position), -jnp.inf)

    def invalid(key, position):
        return position.at[0].set(2), KernelInfo()

    valid = ConditionalBlock(lambda _: RandomWalkMetropolis(_normal, 0.1),
                             lambda p: p[1:],
                             lambda p, value, _: p.at[1:].set(value))
    kernel = BlockedKernel(log_density, [invalid, valid])
    state = kernel.init(jnp.array([0.5, 0.0]))
    keys = jax.random.split(jax.random.key(7), 16)

    advance = jax.jit(jax.vmap(kernel.step, in_axes=(0, None)))
    final, info = advance(keys, state)

    np.testing.assert_array_equal(final.position[:, 0], 0.5)
    np.testing.assert_array_equal(info.blocks[0].accepted, False)
    np.testing.assert_array_equal(info.blocks[0].divergent, True)
    np.testing.assert_array_equal(info.blocks[0].outside, True)
    assert jnp.any(info.blocks[1].accepted)
