from math import lgamma, log, pi

import jax.numpy as jnp
import numpy as np
from scipy.stats import multivariate_normal, norm

from pymiso.approximations.inla import LatentGaussianModel, fit_inla


def test_inla_matches_correlated_gaussian_regression():
    design = np.array([[1.0, 0.35], [-0.4, 0.9], [0.75, -1.25]])
    precision = np.array([[1.8, 0.37], [0.37, 1.25]])
    intercept = np.array([-0.35, 0.48])
    latent_slope = np.array([0.45, -0.32])
    hyper_mean, hyper_sd = -0.2, 0.85
    offset = np.array([0.1, -0.25, 0.4])
    observation_slope = np.array([0.2, -0.3, 0.4])
    observation_sd = np.array([0.7, 0.95, 0.65])
    data = np.array([0.6, -0.15, 1.1])
    log_2pi = log(2 * pi)

    def log_likelihood(predictor, hyper):
        residual = data - predictor - observation_slope * hyper[0]
        z = residual / observation_sd
        return -0.5 * (z ** 2 + log_2pi) - jnp.log(observation_sd)

    def log_hyperprior(hyper):
        z = (hyper[0] - hyper_mean) / hyper_sd
        return -0.5 * (z ** 2 + log_2pi) - log(hyper_sd)

    model = LatentGaussianModel(
        design, log_likelihood, log_hyperprior, precision, offset=offset,
        mean=lambda h: intercept + latent_slope * h[0],
    )
    result = fit_inla(model, jnp.zeros(2), jnp.zeros(1), order=9)

    hyper_var = hyper_sd ** 2
    latent_var = np.linalg.inv(precision)
    cross_cov = hyper_var * latent_slope[:, None]
    latent_cov = latent_var + cross_cov @ latent_slope[None, :]
    joint_cov = np.block([[latent_cov, cross_cov],
                          [cross_cov.T, np.array([[hyper_var]])]])
    joint_mean = np.r_[intercept + latent_slope * hyper_mean, hyper_mean]

    observation = np.c_[design, observation_slope]
    data_mean = offset + observation @ joint_mean
    data_cov = observation @ joint_cov @ observation.T
    data_cov += np.diag(observation_sd ** 2)
    gain = np.linalg.solve(data_cov, observation @ joint_cov).T
    posterior_mean = joint_mean + gain @ (data - data_mean)
    posterior_cov = joint_cov - gain @ observation @ joint_cov

    np.testing.assert_allclose(result.latent_mean, posterior_mean[:2],
                               atol=2e-5)
    np.testing.assert_allclose(result.latent_variance,
                               np.diag(posterior_cov)[:2], atol=2e-5)
    np.testing.assert_allclose(result.hyper.mean, posterior_mean[2:],
                               atol=2e-5)
    np.testing.assert_allclose(result.hyper.covariance, posterior_cov[2:, 2:],
                               atol=2e-5)
    expected_log_z = multivariate_normal.logpdf(data, data_mean, data_cov)
    np.testing.assert_allclose(result.log_normalizer, expected_log_z,
                               atol=2e-5)

    for i in range(2):
        sd = np.sqrt(posterior_cov[i, i])
        probe = posterior_mean[i] + sd * np.array([-1.2, 0.0, 1.1])
        marginal = result.marginal(i)
        expected = norm(loc=posterior_mean[i], scale=sd)
        np.testing.assert_allclose(marginal.mean, posterior_mean[i], atol=2e-5)
        np.testing.assert_allclose(marginal.variance, sd ** 2, atol=2e-5)
        np.testing.assert_allclose(marginal.cdf(probe), expected.cdf(probe),
                                   atol=2e-5)
        np.testing.assert_allclose(marginal.log_prob(probe),
                                   expected.logpdf(probe), atol=2e-5)


def _quadrature_interval(lower, upper):
    nodes, weights = np.polynomial.legendre.leggauss(120)
    width = 0.5 * (upper - lower)
    return lower + width * (nodes + 1), width * weights


def test_inla_poisson_marginals_against_deterministic_integration():
    count, exposure = 18, 24
    intercept, slope = 0.12, 0.4
    hyper_mean, hyper_sd = 0.1, 0.35
    log_factorial = lgamma(count + 1)
    log_2pi = log(2 * pi)

    def log_likelihood(predictor, hyper):
        log_rate = log(exposure) + predictor[0] + slope * hyper[0]
        return count * log_rate - jnp.exp(log_rate) - log_factorial

    def log_hyperprior(hyper):
        z = (hyper[0] - hyper_mean) / hyper_sd
        return -0.5 * (z ** 2 + log_2pi) - log(hyper_sd)

    def mean(hyper):
        return -0.15 + 0.2 * hyper

    def precision(hyper):
        return 11 * jnp.exp(0.8 * hyper)

    model = LatentGaussianModel(
        jnp.ones((1, 1)), log_likelihood, log_hyperprior, precision, mean=mean,
        offset=intercept,
    )
    result = fit_inla(model, jnp.zeros(1), jnp.zeros(1), order=11)

    def joint_density(latent, hyper):
        log_rate = log(exposure) + latent + intercept + slope * hyper
        log_data = count * log_rate - np.exp(log_rate) - log_factorial
        log_hyper = norm.logpdf(hyper, hyper_mean, hyper_sd)
        log_precision = log(11) + 0.8 * hyper
        centered = latent - (-0.15 + 0.2 * hyper)
        log_prior = 0.5 * (log_precision - log_2pi
                           - np.exp(log_precision) * centered ** 2)
        return np.exp(log_data + log_hyper + log_prior)

    latent, latent_weights = _quadrature_interval(-3.0, 3.0)
    hyper, hyper_weights = _quadrature_interval(-2.8, 2.8)

    def mass(field, weights):
        density = joint_density(field[:, None], hyper)
        return density * weights[:, None] * hyper_weights

    joint_mass = mass(latent, latent_weights)
    normalizer = joint_mass.sum()
    probability = joint_mass / normalizer
    latent_mean = np.sum(probability * latent[:, None])
    latent_var = np.sum(probability * (latent[:, None] - latent_mean) ** 2)
    mean_h = np.sum(probability * hyper)
    var_h = np.sum(probability * (hyper - mean_h) ** 2)

    probe = -0.3
    tail, tail_weights = _quadrature_interval(-3.0, probe)
    expected_cdf = mass(tail, tail_weights).sum() / normalizer
    expected_log_z = np.log(normalizer)
    probe_density = (joint_density(probe, hyper) @ hyper_weights) / normalizer

    # Conditional Gaussians have a small skew-related error on this model.
    marginal = result.marginal(0)
    np.testing.assert_allclose(result.latent_mean, [latent_mean], atol=0.015)
    np.testing.assert_allclose(result.latent_variance, [latent_var],
                               atol=0.002)
    np.testing.assert_allclose(result.hyper.mean, [mean_h], atol=0.001)
    np.testing.assert_allclose(result.hyper.covariance, [[var_h]], atol=0.001)
    np.testing.assert_allclose(result.log_normalizer, expected_log_z,
                               atol=0.001)
    np.testing.assert_allclose(marginal.cdf(probe), expected_cdf, atol=0.02)
    np.testing.assert_allclose(marginal.log_prob(probe), np.log(probe_density),
                               atol=0.006)
