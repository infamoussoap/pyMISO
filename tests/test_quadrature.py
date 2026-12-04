"""Tests for adaptive Gauss–Hermite quadrature and weighted moments."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import quad

from pymiso.approximations import quadrature
from pymiso.approximations.quadrature import (
    AGHQResult, adaptive_gauss_hermite,
)
from pymiso.core import PositionCodec, Target


def test_aghq_integrates_correlated_gaussian():
    center = jnp.array([-1.5, 0.75])
    precision = jnp.array([[2.0, 0.8], [0.8, 1.5]])

    def log_density(position):
        dx = position - center
        return 3.2 - 0.5 * dx @ precision @ dx

    result = adaptive_gauss_hermite(log_density, jnp.zeros(2), order=5)
    log_normalizer = 3.2 + math.log(2 * math.pi)
    log_normalizer -= 0.5 * np.linalg.slogdet(precision)[1]

    assert result.flat_nodes.shape == (25, 2)
    np.testing.assert_allclose(result.log_normalizer, log_normalizer,
                               rtol=1e-6)
    np.testing.assert_allclose(result.mean, center, rtol=1e-6)
    np.testing.assert_allclose(result.covariance, np.linalg.inv(precision),
                               rtol=1e-6)
    np.testing.assert_allclose(result.weights.sum(), 1, rtol=1e-6)


def test_aghq_nongaussian_integral_matches_reference():
    def potential(x):
        return 0.5 * x ** 2 + 0.05 * x ** 4 - 0.2 * x

    def log_density(position):
        return -potential(position[0])

    normalizer, _ = quad(lambda x: math.exp(-potential(x)), -np.inf, np.inf)
    numerator, _ = quad(lambda x: x * math.exp(-potential(x)), -np.inf, np.inf)
    result = adaptive_gauss_hermite(log_density, jnp.zeros(1), order=25)

    np.testing.assert_allclose(result.log_normalizer, math.log(normalizer),
                               rtol=2e-6)
    np.testing.assert_allclose(result.mean, [numerator / normalizer],
                               rtol=3e-6)


def test_aghq_adapts_bound_target_and_integrates_pytree_observables():
    def log_density(position):
        return (-0.5 * (position["scalar"] - 2) ** 2
                - 0.5 * jnp.sum(position["vector"] ** 2))

    initial = {"scalar": jnp.array(2.0), "vector": jnp.zeros(2)}
    result = adaptive_gauss_hermite(Target(log_density, initial), mode=initial,
                                   order=3)

    assert result.nodes["scalar"].shape == (27,)
    assert result.nodes["vector"].shape == (27, 2)
    assert result.approximation.diagnostics.iterations == 0
    np.testing.assert_allclose(result.mean["scalar"], 2, rtol=1e-6)

    def observable(position):
        return {"norm": jnp.sum(position["vector"] ** 2),
                "scalar": position["scalar"]}

    expectations = jax.jit(lambda: result.expectation(observable))()
    np.testing.assert_allclose(expectations["norm"], 2, rtol=1e-6)
    np.testing.assert_allclose(expectations["scalar"], 2, rtol=1e-6)


def test_aghq_skips_observables_outside_hard_support():
    def log_density(position):
        x = position[0]
        return jnp.where(jnp.abs(x) < 1, -0.5 * x ** 2, -jnp.inf)

    def observable(position):
        return jnp.log(1 - position[0] ** 2)

    result = adaptive_gauss_hermite(log_density, jnp.zeros(1), order=15)
    outside = jnp.abs(result.flat_nodes[:, 0]) >= 1
    assert bool(outside.any())
    assert bool((result.weights[outside] == 0).all())
    assert bool(jnp.isfinite(result.expectation(observable)))


def test_aghq_checks_budget_before_fitting(monkeypatch):
    def unexpected_fit(*args, **kwargs):
        pytest.fail("Mode fitting should follow the node budget check.")

    monkeypatch.setattr(quadrature, "fit_laplace", unexpected_fit)
    with pytest.raises(ValueError, match=r"exceeding max_nodes=100"):
        adaptive_gauss_hermite(lambda x: 0, jnp.zeros(3), order=5,
                               max_nodes=100)

    with pytest.raises(ValueError, match="positive quadrature order"):
        adaptive_gauss_hermite(lambda x: 0, jnp.zeros(1), order=0)


@pytest.mark.parametrize("invalid", [jnp.nan, jnp.inf, -jnp.inf])
def test_aghq_reports_invalid_and_all_rejected_rules(invalid):
    def log_density(position):
        x = position[0]
        return jnp.where(jnp.abs(x) < 0.01, -0.5 * x ** 2, invalid)

    match = "zero target mass" if invalid == -jnp.inf else r"NaN or \+inf"
    with pytest.raises(ValueError, match=match):
        adaptive_gauss_hermite(log_density, jnp.zeros(1), order=4)


def test_aghq_normalizes_weights_before_restoring_a_large_offset():
    codec = PositionCodec(jnp.zeros(1))
    nodes = jnp.array([[0.0], [2.0]])
    result = AGHQResult(codec, nodes, jnp.full((2,), 1e20), None)

    np.testing.assert_allclose(result.weights, [0.5, 0.5])
    np.testing.assert_allclose(result.mean, [1.0])


def test_aghq_distinguishes_underflowed_hermite_weights(monkeypatch):
    monkeypatch.setattr(quadrature, "roots_hermite", lambda n: ([0.0], [0.0]))
    with pytest.raises(ValueError, match="weights lost precision"):
        adaptive_gauss_hermite(lambda x: -0.5 * x[0] ** 2, jnp.zeros(1),
                               order=1)
