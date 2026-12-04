from math import log, pi

import jax
import jax.numpy as jnp
import numpy as np

from pymiso.approximations.latent_gaussian import (
    fit_laplace_marginal, fit_lmq, linearized_joint_laplace,
)


def test_correlated_gaussian_joint_reconstruction():
    intercept = jnp.array([0.4, -0.5])
    hyper_mode = jnp.array([-0.7, 0.2])
    sensitivity = jnp.array([[1.0, 0.25], [-0.75, 0.5]])
    latent_covariance = jnp.array([[1.2, 0.2], [0.2, 0.8]])
    hyper_covariance = jnp.array([[0.5, -0.1], [-0.1, 0.7]])

    def log_joint(latent, hyper):
        offset = hyper - hyper_mode
        residual = latent - intercept - sensitivity @ offset
        latent_energy = residual @ jnp.linalg.solve(latent_covariance,
                                                    residual)
        hyper_energy = offset @ jnp.linalg.solve(hyper_covariance, offset)
        return -0.5 * (latent_energy + hyper_energy)

    result = fit_lmq(log_joint, jnp.zeros(2), jnp.ones(2))
    cross = sensitivity @ hyper_covariance
    expected = jnp.block([
        [latent_covariance + cross @ sensitivity.T, cross],
        [cross.T, hyper_covariance],
    ])

    np.testing.assert_allclose(result.latent.mode, intercept, atol=2e-6)
    np.testing.assert_allclose(result.hyper.mode, hyper_mode, atol=2e-6)
    np.testing.assert_allclose(result.sensitivity, sensitivity, atol=2e-6)
    np.testing.assert_allclose(result.covariance, expected, atol=2e-6)

    latent_volume = jnp.linalg.slogdet(latent_covariance)[1]
    hyper_volume = jnp.linalg.slogdet(hyper_covariance)[1]
    normalizer = 2 * log(2 * pi) + 0.5 * (latent_volume + hyper_volume)
    np.testing.assert_allclose(result.hyper.log_normalizer, normalizer,
                               atol=2e-6)

    draw_joint = jax.jit(lambda key: result.sample(key, (2, 3)))
    draws = draw_joint(jax.random.key(314))
    assert draws.latent.shape == draws.hyper.shape == (2, 3, 2)


def test_conditional_determinant_and_mode_dependence_cancel():
    hyper_mode = 0.4
    scale_slope = 0.3
    mean_slope = 1.2

    def log_joint(latent, hyper):
        theta = hyper["theta"]
        log_scale = scale_slope * theta
        shifted = (latent["field"] - mean_slope * theta) * jnp.exp(-log_scale)
        return 1 + shifted - jnp.exp(shifted) - log_scale - (theta - 0.4)**2

    initial_latent = {"field": jnp.array(0.0)}
    initial_hyper = {"theta": jnp.array(-0.2)}
    marginal = fit_laplace_marginal(log_joint, initial_latent, initial_hyper)
    result = linearized_joint_laplace(marginal)

    np.testing.assert_allclose(result.hyper.mode["theta"], hyper_mode,
                               atol=2e-5)
    np.testing.assert_allclose(result.hyper.covariance, [[0.5]], atol=2e-5)
    np.testing.assert_allclose(result.latent.mode["field"],
                               mean_slope * hyper_mode, atol=2e-5)
    np.testing.assert_allclose(result.sensitivity, [[mean_slope]], atol=2e-5)
    latent_variance = np.exp(2 * scale_slope * hyper_mode)
    np.testing.assert_allclose(result.latent.covariance, [[latent_variance]],
                               atol=2e-5)

    probe = 0.8
    probe_hyper = {"theta": jnp.array(probe)}
    relative_log_density = marginal.log_density(probe_hyper)
    np.testing.assert_allclose(relative_log_density,
                               0.5 * log(2 * pi) - (probe - hyper_mode)**2,
                               atol=2e-5)
    draws = result.sample(jax.random.key(22), 5)
    assert draws.latent["field"].shape == draws.hyper["theta"].shape == (5,)
