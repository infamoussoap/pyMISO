"""Tests against exact Gaussian integrals and a bounded target."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from pymiso.approximations.laplace import fit_laplace
from pymiso.core import Target


def test_correlated_gaussian_laplace_matches_exact_integral():
    mean = jnp.array([1.5, -0.25])
    precision = jnp.array([[3.0, 0.75], [0.75, 2.0]])
    offset = 2.7

    def log_density(position):
        delta = position - mean
        return offset - 0.5 * delta @ precision @ delta

    approximation = fit_laplace(log_density, jnp.zeros(2))
    log_integral = offset + np.log(2 * np.pi)
    log_integral -= 0.5 * np.linalg.slogdet(precision)[1]

    assert approximation.diagnostics.converged
    assert approximation.diagnostics.iterations > 0
    assert not approximation.regularized
    np.testing.assert_allclose(approximation.mean, mean, rtol=1e-6)
    np.testing.assert_allclose(approximation.precision, precision, rtol=1e-6)
    np.testing.assert_allclose(approximation.covariance,
                               np.linalg.inv(precision), rtol=1e-6)
    np.testing.assert_allclose(approximation.log_normalizer, log_integral,
                               rtol=1e-6)

    points = jnp.stack((mean, mean + 0.5))
    expected = jax.vmap(log_density)(points) - log_integral
    np.testing.assert_allclose(jax.jit(approximation.log_prob)(points),
                               expected, rtol=1e-6)

    samples = jax.jit(lambda key: approximation.sample(key, 10_000))(
        jax.random.key(12)
    )
    np.testing.assert_allclose(samples.mean(axis=0), mean, atol=0.04)
    np.testing.assert_allclose(np.cov(samples.T), approximation.covariance,
                               atol=0.04)
    np.testing.assert_allclose(approximation.as_reference().center, mean)


def test_fit_preserves_pytree_and_uses_exact_density():
    def log_density(position):
        return (-(position["mean"] - 0.75) ** 2
                - 0.5 * jnp.sum((position["scale"] - 2) ** 2))

    def wrong_value_and_grad(position):
        return 0.0, jax.tree.map(jnp.zeros_like, position)

    initial = {"mean": jnp.array(1.0), "scale": jnp.ones(2)}
    target = Target(log_density, initial, wrong_value_and_grad)
    approximation = fit_laplace(target)
    output = approximation.sample(jax.random.key(3), (4, 3))

    np.testing.assert_allclose(approximation.mode["mean"], 0.75)
    np.testing.assert_allclose(approximation.mode["scale"], [2, 2])
    assert output["mean"].shape == (4, 3)
    assert output["scale"].shape == (4, 3, 2)
    assert approximation.log_prob(output).shape == (4, 3)


def test_mode_finding_backtracks_inside_bounded_support():
    def log_density(position):
        x = position[0]
        inside = (x > 0) & (x < 1)
        return jnp.where(inside, jnp.log(jnp.where(inside, x, 1)) - 4 * x,
                         -jnp.inf)

    approximation = fit_laplace(log_density, jnp.array([0.9]))
    np.testing.assert_allclose(approximation.mode, [0.25], rtol=1e-5)
    np.testing.assert_allclose(approximation.precision, [[16]], rtol=1e-5)

    with pytest.raises(ValueError, match="initial log density"):
        fit_laplace(log_density, jnp.array([-0.1]))


def test_curvature_floor_requires_opt_in_and_marks_result():
    def log_density(position):
        return -(position[0] ** 4)

    mode = jnp.zeros(1)
    with pytest.raises(ValueError, match="positive definite"):
        fit_laplace(log_density, mode=mode)

    fitted = fit_laplace(log_density, mode=mode, eigenvalue_floor=0.25)
    assert fitted.regularized
    assert fitted.diagnostics.iterations == 0
    assert fitted.log_normalizer is None
    np.testing.assert_allclose(fitted.covariance, [[4.0]])

    with pytest.raises(ValueError, match="not stationary"):
        fit_laplace(log_density, mode=jnp.array([0.3]))
