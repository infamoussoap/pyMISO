"""Check approximation outputs through the public pyMISO interfaces."""

import jax
import jax.numpy as jnp
import numpy as np

from pymiso import (
    LaplaceReferenceHMC, Target, apply_tmc, fit_laplace, fit_lmq, sample,
)


def test_fitted_laplace_reference_initializes_split_hmc():
    initial = {"beta": jnp.array([0.0, 0.5]), "offset": jnp.array(0.0)}
    center = jnp.array([-0.3, 0.9])

    def log_density(p):
        beta = p["beta"] - center
        return -0.5 * jnp.vdot(beta, beta) - 2 * (p["offset"] - 0.1) ** 2

    target = Target(log_density, initial)
    fitted = fit_laplace(target, initial)
    kernel = LaplaceReferenceHMC(target, fitted.as_reference(), n_steps=3)
    result = sample(kernel, jax.random.key(18), fitted.mode, 20, num_chains=2)

    np.testing.assert_allclose(fitted.mode["beta"], center, atol=2e-5)
    assert result.draws["beta"].shape == (2, 20, 2)
    assert result.draws["offset"].shape == (2, 20)
    np.testing.assert_allclose(result.info.acceptance_probability, 1,
                               atol=2e-6)


def test_tmc_shifts_lmq_fields_and_retains_joint_covariance():
    def residual_density(x):
        return -2 * x ** 2 - 0.5 * x ** 3 - 0.2 * x ** 4

    def joint_density(latent, hyper):
        theta = hyper["theta"]
        residual = latent["field"] - 0.8 * theta
        return -0.5 * theta ** 2 + residual_density(residual)

    latent = {"field": jnp.array(0.4)}
    hyper = {"theta": jnp.array(-0.2)}
    joint = fit_lmq(joint_density, latent, hyper)
    corrected = apply_tmc(joint)

    grid = jnp.linspace(-5, 5, 20001)
    exact_mean = jnp.sum(jax.nn.softmax(residual_density(grid)) * grid)
    base_mean = joint.latent.mean["field"]
    corrected_mean = corrected.latent.mean["field"]
    assert abs(corrected_mean - exact_mean) < abs(base_mean - exact_mean)
    np.testing.assert_allclose(corrected.covariance, joint.covariance)
    np.testing.assert_allclose(corrected.hyper.mean["theta"], 0, atol=2e-5)
    np.testing.assert_allclose(corrected.sensitivity, [[0.8]], atol=2e-5)

    key = jax.random.key(43)
    before = joint.sample(key, (16,))
    after = corrected.sample(key, (16,))
    np.testing.assert_array_equal(before.hyper["theta"], after.hyper["theta"])
    np.testing.assert_allclose(after.latent["field"] - before.latent["field"],
                               corrected_mean - base_mean, atol=5e-7)
