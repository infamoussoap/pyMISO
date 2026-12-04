import jax
import jax.numpy as jnp
import numpy as np
import pytest

from pyforge.core import KernelInfo, KernelState
from pyforge.ensemble import two_system_sample
from pyforge.geometry import Box
from pyforge.kernels.standard import RandomWalkMetropolis, ULA
from pyforge.optimization import (
    geometric_schedule, interacting_dikin_annealing, simulated_annealing,
)
from pyforge.tempering import (
    annealed_smc, energy_targets, likelihood_targets, parallel_tempering,
    soft_constraint_targets,
)


class IdentityKernel:
    preserves_target = True

    def __init__(self, target):
        self.target = target

    def init(self, position, key=None):
        return KernelState(position, self.target(position))

    def step(self, key, state):
        return state, KernelInfo()


def test_parallel_tempering_alternates_and_counts_round_trips():
    def density(position):
        return -jnp.sum(position['a'] ** 2) / 2

    start = tuple({'a': jnp.array([0.0]), 'label': jnp.asarray(float(i))}
                  for i in range(3))
    result = parallel_tempering(jax.random.key(9), (density,) * 3,
                               IdentityKernel, start, 6)

    np.testing.assert_array_equal(result.swap_attempts,
                                  [[True, False], [False, True]] * 3)
    np.testing.assert_array_equal(result.swap_accepts, result.swap_attempts)
    np.testing.assert_array_equal(result.replica_draws['label'],
                                  result.replica_ids)
    assert result.cold_draws['a'].shape == (6, 1)
    assert result.round_trips[0] == 1


def test_parallel_tempering_can_choose_random_parity():
    density = lambda x: -jnp.sum(x ** 2) / 2
    starts = (jnp.array([0.0]), jnp.array([1.0]), jnp.array([2.0]))
    result = parallel_tempering(
        jax.random.key(31), (density,) * 3, IdentityKernel, starts, 32,
        swap_schedule="random")

    attempts = np.asarray(result.swap_attempts)
    np.testing.assert_array_equal(result.swap_accepts, attempts)
    assert np.all(attempts.sum(axis=1) == 1)
    assert np.all(attempts.any(axis=0))
    assert np.any(attempts[:-1, 0] == attempts[1:, 0])


def test_soft_replicas_explore_outside_while_cold_stays_feasible():
    density = lambda x: -jnp.sum(x ** 2) / 2
    violation = lambda x: jnp.maximum(x[0], 0.0)
    path = soft_constraint_targets(density, violation, (2.0, 0.0))
    start = (jnp.array([-1.0]), jnp.array([1.0]), jnp.array([2.0]))
    result = parallel_tempering(jax.random.key(3), path, RandomWalkMetropolis,
                               start, 1600, steps_per_swap=2)

    cold = np.asarray(result.cold_draws[200:, 0])
    assert np.all(cold <= 0.0)
    assert jnp.any(result.replica_draws[:, -1, 0] > 0)
    np.testing.assert_allclose(cold.mean(), -np.sqrt(2 / np.pi), atol=0.13)
    with pytest.raises(ValueError, match='target-invariant'):
        parallel_tempering(jax.random.key(0), path, ULA, start, 2)


def test_tempering_paths_handle_hard_support_and_endpoints():
    prior = lambda x: -jnp.sum(x ** 2) / 2
    like = lambda x: jnp.where(x[0] >= 0, -1.0, -jnp.inf)
    point = jnp.array([-2.0])
    cold, middle, hot = likelihood_targets(prior, like, (1, 0.5, 0))
    assert cold(point) == -jnp.inf
    assert middle(point) == -jnp.inf
    assert hot(point) == prior(point)
    cold, hot = energy_targets(prior, (1.0, 0.25))
    assert hot(point) == cold(point) / 4
    with pytest.raises(ValueError, match='inverse-temperature'):
        energy_targets(prior, (1.0, 0.0))


def test_annealed_smc_estimates_a_gaussian_normalizer_ratio():
    density = lambda x: -jnp.sum(x ** 2) / 2
    path = energy_targets(density, (1.0, 0.7, 0.4, 0.25))[::-1]
    initial = 2 * jax.random.normal(jax.random.key(15), (2048, 1))
    result = annealed_smc(jax.random.key(23), path, RandomWalkMetropolis,
                         initial, mutation_steps=2)

    np.testing.assert_allclose(result.log_normalizer_ratio, np.log(0.5),
                              atol=0.06)
    np.testing.assert_allclose(np.var(result.particles), 1.0, atol=0.14)
    assert result.effective_sample_sizes.shape == (3,)
    assert jnp.all(result.effective_sample_sizes <= len(initial))


def test_annealed_smc_reports_total_weight_collapse():
    base = lambda x: -jnp.sum(x ** 2) / 2
    final = lambda x: jnp.where(x[0] < 0, base(x), -jnp.inf)
    with pytest.raises(ValueError, match='finite particle weight sum'):
        annealed_smc(jax.random.key(17), (base, final), RandomWalkMetropolis,
                     jnp.array([[0.5], [1.0]]))


def test_flat_and_tree_annealing_tracks_best_feasible_point():
    result = simulated_annealing(
        jax.random.key(7), lambda x: (x['a'] - 0.6) ** 2,
        {'a': jnp.array(0.0)}, geometric_schedule(1.0, 0.001, 150),
        step_size=0.2, feasible=lambda x: jnp.abs(x['a']) <= 1.0)

    assert jnp.abs(result.best_position['a']) <= 1.0
    assert result.best_value < 1e-3
    assert jnp.all(jnp.diff(result.best_values) <= 0.0)
    assert result.final_positions['a'].shape == (1,)

    result = simulated_annealing(
        jax.random.key(7), lambda x: jnp.sum(x ** 2), jnp.array([0.5]),
        jnp.zeros(100), step_size=0.15)
    assert result.best_value < 1e-3


def test_interacting_dikin_supports_zero_temperatures():
    domain = Box(-1.0, 1.0)
    result = interacting_dikin_annealing(
        jax.random.key(8), lambda x: jnp.sum(x ** 2), jnp.array([0.6]),
        domain, jnp.zeros(100), step_size=0.2, num_chains=4, resample_every=5)

    assert bool(domain.interior(result.best_position))
    assert jnp.all(jax.vmap(domain.interior)(result.final_positions))
    assert result.best_value < 1e-5
    assert result.best_values.shape == (101,)
    assert jnp.all(jnp.diff(result.best_values) <= 0.0)


@pytest.mark.parametrize('method', ['mala', 'makla'])
def test_two_system_uses_opposite_group_and_preserves_gaussian(method):
    initial = jax.random.normal(jax.random.key(13), (2, 24, 1))
    groups = [[{'x': xp} for xp in group] for group in initial]
    result = two_system_sample(
        jax.random.key(29), lambda x: -jnp.sum(x['x'] ** 2) / 2,
        groups, 500, method=method, step_size=0.25, regularization=0.2)

    draws = np.asarray(result.draws['x'])
    assert draws.shape == (500, 2, 24, 1)
    assert result.accepted.shape == (500, 2, 24)
    np.testing.assert_allclose(result.preconditioners[0, 0],
                              np.var(initial[1], axis=0, ddof=1) + 0.2,
                              rtol=1e-6)
    np.testing.assert_allclose(result.preconditioners[0, 1],
                              np.var(draws[0, 0], axis=0, ddof=1) + 0.2,
                              rtol=1e-6)
    np.testing.assert_allclose(np.mean(draws), 0.0, atol=0.09)
    np.testing.assert_allclose(np.var(draws), 1.0, atol=0.13)
