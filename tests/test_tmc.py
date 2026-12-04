import jax
import jax.numpy as jnp
import numpy as np
import pytest

from pymiso.approximations.corrections import apply_tmc, third_order_mean_shift
from pymiso.approximations.laplace import fit_laplace


def test_gaussian_mean_shift_vanishes():
    precision = jnp.array([[3.0, 0.4], [0.4, 1.0]])
    mode = jnp.array([0.5, 1.5])

    def log_density(x):
        error = x - mode
        return -0.5 * error @ precision @ error

    fit = fit_laplace(log_density, mode=mode)
    corrected = apply_tmc(fit)

    shift = third_order_mean_shift(fit)
    np.testing.assert_allclose(shift, jnp.zeros_like(mode))
    np.testing.assert_array_equal(corrected.mean, mode)
    np.testing.assert_array_equal(corrected.covariance, fit.covariance)


def test_skew_correction_improves_mean_against_quadrature():
    def log_density(x):
        z = x[0]
        return -16 * (0.5 * z ** 2 + 0.2 * z ** 3 + 0.1 * z ** 4)

    fit = fit_laplace(log_density, mode=jnp.zeros(1))
    corrected = apply_tmc(fit)
    repeated = apply_tmc(corrected)

    nodes, weights = np.polynomial.legendre.leggauss(128)
    z = 4 * nodes
    density = np.exp(-16 * (0.5 * z ** 2 + 0.2 * z ** 3 + 0.1 * z ** 4))
    exact_mean = np.average(z, weights=weights * density)

    np.testing.assert_allclose(corrected.mean, [-0.0375], rtol=1e-5)
    assert abs(corrected.mean[0] - exact_mean) < 0.2 * abs(exact_mean)
    np.testing.assert_array_equal(repeated.mean, corrected.mean)
    np.testing.assert_array_equal(corrected.mode, fit.mode)
    np.testing.assert_array_equal(corrected.covariance, fit.covariance)
    np.testing.assert_array_equal(corrected.log_normalizer, fit.log_normalizer)


def test_third_derivative_contraction_includes_cross_terms():
    precision = jnp.array([[2.5, 0.6], [0.6, 1.3]])
    coefficient = 0.19
    mode = {"first": jnp.array(0.0), "second": jnp.zeros(1)}

    def log_density(q):
        x, y = q["first"], q["second"][0]
        z = jnp.array([x, y])
        return -(0.5 * z @ precision @ z + coefficient * x ** 2 * y
                 + 0.1 * (z @ z) ** 2)

    fit = fit_laplace(log_density, mode=mode)
    covariance = jnp.linalg.inv(precision)
    contraction = coefficient * jnp.array([4 * covariance[0, 1],
                                           2 * covariance[0, 0]])
    expected = -0.5 * covariance @ contraction

    shift = third_order_mean_shift(fit)
    from_array = third_order_mean_shift(fit, contraction=contraction)
    from_tree = third_order_mean_shift(fit, contraction={
        "first": contraction[0], "second": contraction[1:],
    })

    for value in (shift, from_array, from_tree):
        np.testing.assert_allclose(fit.codec.pack(value), expected, rtol=1e-5)


def test_tmc_requires_a_valid_contraction_and_unregularized_curvature():
    valid = fit_laplace(lambda x: -0.5 * (x @ x), mode=jnp.zeros(1))
    regularized = fit_laplace(lambda x: -x[0] ** 4, mode=jnp.zeros(1),
                             eigenvalue_floor=1e-3)

    with pytest.raises(ValueError, match="finite"):
        third_order_mean_shift(valid, contraction=jnp.array([jnp.nan]))

    with pytest.raises(ValueError, match="latent mode"):
        third_order_mean_shift(valid, contraction=jnp.zeros(2))

    with pytest.raises(ValueError, match="unregularized"):
        apply_tmc(regularized)


def test_packed_contraction_with_an_array_shaped_mode():
    fit = fit_laplace(lambda x: -0.5 * jnp.sum(x ** 2), mode=jnp.zeros((2, 1)))
    shift = third_order_mean_shift(fit, contraction=jnp.array([1.0, 2.0]))

    np.testing.assert_allclose(shift, [[-0.5], [-1.0]])


def test_joint_correction_preserves_hyperparameter_law_and_covariance():
    from pymiso.approximations.latent_gaussian import fit_lmq

    def log_joint(latent, hyper):
        z = latent[0] - 0.5 * hyper[0]
        return -0.5 * hyper[0] ** 2 - 16 * (
            0.5 * z ** 2 + 0.2 * z ** 3 + 0.1 * z ** 4
        )

    fit = fit_lmq(log_joint, jnp.zeros(1), jnp.zeros(1))
    corrected = apply_tmc(fit)

    np.testing.assert_allclose(corrected.latent.mean, [-0.0375], rtol=1e-5)
    np.testing.assert_array_equal(corrected.latent.mode, fit.latent.mode)
    np.testing.assert_array_equal(corrected.covariance, fit.covariance)
    np.testing.assert_array_equal(corrected.sensitivity, fit.sensitivity)

    key = jax.random.key(8)
    original_draws = fit.sample(key, (12,))
    corrected_draws = corrected.sample(key, (12,))
    np.testing.assert_allclose(corrected_draws.latent - original_draws.latent,
                               -0.0375, atol=4e-7)
    np.testing.assert_array_equal(corrected_draws.hyper, original_draws.hyper)
