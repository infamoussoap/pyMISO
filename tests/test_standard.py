"""Checks for reference transitions and delayed rejection."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import random

from pyforge.kernels.delayed import DelayedRejectionGHMC, DelayedRejectionHMC
from pyforge.kernels.standard import (
    HMC, MAKLA, MALA, NUTS, ULA, ProximalMALA, RandomWalkMetropolis,
    UnadjustedHMC, UnadjustedKineticLangevin,
)
from pyforge.sampling import sample


def normal_log_density(x):
    return -0.5 * (x @ x)


@pytest.mark.parametrize("kernel_type,settings", [
    (HMC, {"step_size": 0.4, "n_steps": 4}),
    (MALA, {"step_size": 0.8, "preconditioner": [[1.0, 0.4], [0.4, 2.0]]}),
    (MAKLA, {"step_size": 1.5}),
    (NUTS, {"step_size": 0.45, "inverse_mass": [[1.0, 0.4], [0.4, 2.0]]}),
    (DelayedRejectionHMC, {"step_size": 2.5, "n_steps": 2}),
    (DelayedRejectionGHMC, {"step_size": 2.5}),
])
def test_adjusted_transition_preserves_normal_moments(kernel_type, settings):
    kernel = kernel_type(normal_log_density, **settings)
    init_key, momentum_key, transition_key = random.split(random.key(124), 3)
    positions = random.normal(init_key, (4096, 2))
    states = jax.vmap(kernel.init)(positions, random.split(momentum_key, 4096))
    next_states, info = jax.jit(jax.vmap(kernel.step))(
        random.split(transition_key, 4096), states)

    draws = np.asarray(next_states.position)
    np.testing.assert_allclose(draws.mean(axis=0), np.zeros(2), atol=0.09)
    covariance = np.cov(draws, rowvar=False)
    np.testing.assert_allclose(covariance, np.eye(2), atol=0.1)
    assert np.asarray(info.accepted).mean() > 0.1
    assert np.mean(np.any(draws != np.asarray(positions), axis=1)) > 0.1


def test_delayed_rejection_counts_reverse_trajectories():
    kernel = DelayedRejectionGHMC(normal_log_density, step_size=2.5)
    state = kernel.init(jnp.array([0.0, 1.0]))
    keys = random.split(random.key(23), 128)
    _, info = jax.jit(jax.vmap(kernel.step, in_axes=(0, None)))(keys, state)

    fallback = np.asarray(info.stage) == 2
    assert np.any(fallback)
    np.testing.assert_equal(np.asarray(info.gradient_evaluations)[fallback], 3)


def test_ula_one_step_matches_the_gaussian_transition_law():
    h = 0.3
    kernel = ULA(normal_log_density, step_size=h)
    keys = random.split(random.key(45), 4096)
    state = kernel.init(jnp.array([1.0]))
    step = jax.jit(jax.vmap(kernel.step, in_axes=(0, None)))
    proposals, _ = step(keys, state)

    draws = np.asarray(proposals.position).ravel()
    assert draws.mean() == pytest.approx(1 - h, abs=0.04)
    assert draws.var() == pytest.approx(2 * h, abs=0.04)


@pytest.mark.parametrize("kernel_type", [
    RandomWalkMetropolis, UnadjustedHMC, UnadjustedKineticLangevin,
])
def test_reference_kernel_handles_aligned_dense_metric(kernel_type):
    metric = [[2.0, 0.5], [0.5, 2.0]]
    argument = ("preconditioner" if kernel_type is RandomWalkMetropolis
                else "inverse_mass")
    kernel = kernel_type(normal_log_density, **{argument: metric})
    state = kernel.init(jnp.array([0.5, 0.2]))
    next_state, info = jax.jit(kernel.step)(random.key(31), state)

    assert np.isfinite(next_state.log_density)
    assert next_state.position.shape == (2,)
    assert int(info.n_steps) >= 1


def test_proximal_mala_needs_no_gradient():
    def prox(x, h):
        return jnp.sign(x) * jnp.maximum(0, jnp.abs(x) - h)

    kernel = ProximalMALA(lambda x: -jnp.abs(x).sum(), prox)
    state = kernel.init(jnp.array([1.0]))
    next_state, info = jax.jit(kernel.step)(random.key(23), state)

    assert next_state.gradient is None
    assert int(info.gradient_evaluations) == 0
    assert np.isfinite(next_state.log_density)


def test_public_sample_compiles_nuts_with_diagonal_warmup():
    kernel = NUTS(normal_log_density, step_size=0.3, max_depth=4)
    result = sample(kernel, random.key(32), jnp.zeros(2), 12, num_chains=2,
                    num_warmup=30, adapt_metric=True)

    assert result.draws.shape == (2, 12, 2)
    assert np.isfinite(result.draws).all()
    assert result.kernel.inverse_mass.shape == (2,)
    assert np.all(np.asarray(result.info.n_steps) <= 15)
