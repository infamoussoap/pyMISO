"""Check affine reflections and local Gaussian Dikin proposals."""

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import cho_solve, solve_triangular

from pyforge.core import Target
from pyforge.geometry import (
    Box, Polytope, feasible_trace, penalized_log_density, simplex_transform,
)
from pyforge.kernels.constrained import (
    DikinLangevin, ReflectiveHMC, UnadjustedDikinLangevin,
)


def test_reflection_preserves_energy_and_reverses_with_dense_mass():
    domain = Box([-1.0, -1.0], [1.0, 1.0])
    inverse_mass = jnp.array([[1.7, 0.4], [0.4, 0.8]])
    position = jnp.array([0.3, -0.2])
    momentum = jnp.array([1.1, 0.7])
    advance = jax.jit(domain.advance)

    x, p, hits, valid = advance(position, momentum, 1.7, inverse_mass)
    recovered_x, recovered_p, reverse_hits, reverse_valid = (
        advance(x, -p, 1.7, inverse_mass))

    assert valid and reverse_valid
    assert hits > 1 and reverse_hits == hits
    np.testing.assert_allclose(recovered_x, position, atol=3e-6)
    np.testing.assert_allclose(recovered_p, -momentum, atol=3e-6)
    np.testing.assert_allclose(p @ inverse_mass @ p,
                               momentum @ inverse_mass @ momentum, rtol=3e-6)


def test_reflected_hmc_targets_wall_bounded_uniform_density():
    domain = Box(-1.0, 1.0)
    kernel = ReflectiveHMC(lambda x: 0.0 * jnp.sum(x), domain,
                           step_size=2.0, n_steps=2)
    initial = kernel.init(jnp.array([0.0]))
    keys = jax.random.split(jax.random.key(8), 16)
    states, info = jax.jit(jax.vmap(kernel.step, in_axes=(0, None)))(
        keys, initial
    )

    assert jnp.all(jax.vmap(domain.contains)(states.position))
    assert jnp.any(info.reflections > 0)
    assert jnp.all(info.accepted & ~info.divergent)
    np.testing.assert_allclose(info.acceptance_probability, 1, atol=1e-6)


def test_ambiguous_corner_and_reflection_cap_fail_the_drift():
    domain = Box([-1.0, -1.0], [1.0, 1.0])
    position = jnp.zeros(2)

    _, _, _, corner_valid = domain.advance(position, jnp.ones(2), 2.0)
    _, _, _, cap_valid = domain.advance(position, jnp.array([1.0, 0.0]),
                                        4.0, max_reflections=1)

    assert not corner_valid
    assert not cap_valid


def test_dikin_analytic_divergence_matches_autodiff():
    domain = Polytope([[1.0, 0.0], [0.0, -1.0], [-1.0, 1.0]],
                      [1.2, 0.9, 1.5])
    position = jnp.array([0.3, -0.1])

    def inverse_metric(x):
        scaled = domain.A / domain.slacks(x)[:, None]
        precision = scaled.T @ scaled + 1e-6 * jnp.eye(2)
        return jnp.linalg.inv(precision)

    factor, divergence = domain.dikin_terms(position)
    expected_divergence = jnp.einsum("ijj->i",
                                     jax.jacfwd(inverse_metric)(position))
    np.testing.assert_allclose(divergence, expected_divergence, rtol=1e-5)
    np.testing.assert_allclose(cho_solve((factor, True), jnp.eye(2)),
                               inverse_metric(position), rtol=1e-5)


def test_dikin_hastings_ratio_uses_both_metrics():
    domain = Box(0.0, 1.0)
    step_size = 0.025
    kernel = DikinLangevin(lambda x: -x @ x, domain, step_size)
    start = kernel.init(jnp.array([0.64]))
    key = jax.random.key(8)
    noise_key = jax.random.split(key)[1]
    x = start.position

    def moments(x):
        factor, divergence = domain.dikin_terms(x)
        variance = (2 * step_size) / factor[0, 0] ** 2
        mean = x + step_size * (divergence - 2 * x / factor[0, 0] ** 2)
        return mean, variance, factor

    f_mean, f_var, factor = moments(x)
    normal = jax.random.normal(noise_key, x.shape, dtype=x.dtype)
    y = f_mean + jnp.sqrt(2 * step_size) * solve_triangular(factor.T, normal)
    assert domain.interior(y)

    def log_proposal(z, mean, variance):
        return -jnp.sum(jnp.log(variance) + (z - mean) ** 2 / variance) / 2

    r_mean, r_var, _ = moments(y)
    ratio = (x @ x - y @ y + log_proposal(x, r_mean, r_var)
             - log_proposal(y, f_mean, f_var))
    state, info = jax.jit(kernel.step)(key, start)

    assert domain.interior(state.position)
    np.testing.assert_allclose(info.acceptance_probability,
                               jnp.exp(jnp.minimum(ratio, 0)), atol=2e-6)


def test_unadjusted_dikin_stays_put_when_proposal_crosses_boundary():
    domain = Box(0.0, 1.0)
    kernel = UnadjustedDikinLangevin(lambda x: 0.0 * jnp.sum(x), domain,
                                     step_size=1e3)
    initial = kernel.init(jnp.array([0.2]))
    state, info = jax.jit(kernel.step)(jax.random.key(8), initial)

    assert info.outside and not info.accepted
    assert not kernel.preserves_target
    np.testing.assert_array_equal(state.position, initial.position)


def test_simplex_log_jacobian_matches_differentiation():
    point = jnp.array([0.2, -0.6])
    simplex, log_det = simplex_transform(point)
    jacobian = jax.jacfwd(lambda x: simplex_transform(x)[0][:-1])(point)

    np.testing.assert_allclose(simplex.sum(), 1.0)
    np.testing.assert_allclose(log_det, jnp.linalg.slogdet(jacobian)[1],
                               rtol=1e-6)


def test_penalty_and_trace_preserve_pytree_structure_and_repeated_draws():
    domain = Box(-1.0, 1.0)

    def log_density(x):
        return -(x["position"] ** 2)

    target = Target(log_density, {"position": jnp.array(0.0)})
    penalized = penalized_log_density(log_density, domain, 4.0, target)
    inside = {"position": jnp.array(0.5)}
    outside = {"position": jnp.array(2.0)}

    np.testing.assert_allclose(jax.jit(penalized)(inside), log_density(inside))
    np.testing.assert_allclose(jax.jit(penalized)(outside), -6.0)

    draws = {"position": jnp.array([[0.5, 2.0, 0.5], [3.0, 0.0, 4.0]])}
    trace = feasible_trace(draws, domain, target)
    np.testing.assert_array_equal(trace.draws[0]["position"], [0.5, 0.5])
    np.testing.assert_array_equal(trace.draws[1]["position"], [0.0])
    np.testing.assert_array_equal(trace.counts, [2, 1])
    np.testing.assert_allclose(trace.occupancy, [2 / 3, 1 / 3])
