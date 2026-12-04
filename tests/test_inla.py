from math import log, pi

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from pymiso.approximations.inla import LatentGaussianModel, fit_inla


def test_inla_skips_nodes_outside_the_hyperprior_support():
    def log_hyperprior(hyper):
        theta = hyper["theta"]
        return jnp.where(jnp.abs(theta) < 1.5, -0.5 * theta**2, -jnp.inf)

    model = LatentGaussianModel(jnp.ones((1, 1)), lambda eta, _: -0.5 * eta**2,
                                log_hyperprior, jnp.ones(1))
    fit = fit_inla(model, jnp.zeros(1), {"theta": jnp.array(0.0)}, order=5)

    assert 0 < fit.hyper.weights.size < 5
    assert jnp.all(jnp.abs(fit.hyper.nodes["theta"]) < 1.5)
    np.testing.assert_allclose(fit.hyper.weights.sum(), 1.0, atol=1e-6)
    np.testing.assert_allclose(fit.latent_mean, [0.0], atol=1e-6)
    np.testing.assert_allclose(fit.latent_variance, [0.5], atol=1e-6)
    np.testing.assert_allclose(fit.marginal(0).cdf(0), 0.5, atol=1e-6)

    with pytest.raises(IndexError, match="coordinate"):
        fit.marginal(1)


def test_inla_reports_failed_conditionals_at_supported_nodes():
    def precision(hyper):
        value = jnp.where(jnp.abs(hyper[0]) < 1.5, 1.0, -1.0)
        return jnp.array([value])

    model = LatentGaussianModel(jnp.ones((1, 1)), lambda eta, _: -0.5 * eta**2,
                                lambda hyper: -0.5 * hyper[0]**2, precision)
    with pytest.raises(RuntimeError, match="Conditional Laplace fit failed"):
        fit_inla(model, jnp.zeros(1), jnp.zeros(1), order=5)


def test_diagonal_prior_includes_its_hyperparameter_normalizer():
    mean = jnp.array([1.0, -2.0])
    model = LatentGaussianModel(jnp.eye(2), lambda _, __: 0.0,
                                lambda _: 0.0, lambda hyper: jnp.exp(hyper),
                                mean=mean)
    hyper = jnp.log(jnp.array([3.0, 8.0]))
    expected = 0.5 * log(24.0) - log(2 * pi)
    np.testing.assert_allclose(jax.jit(model.log_joint)(mean, hyper), expected,
                               atol=1e-6)

    with pytest.raises(ValueError, match="positive definite"):
        LatentGaussianModel(jnp.eye(2), lambda _, __: 0.0, lambda _: 0.0,
                            jnp.array([1.0, 0.0]))

    with pytest.raises(ValueError, match="symmetric"):
        LatentGaussianModel(jnp.eye(2), lambda _, __: 0.0, lambda _: 0.0,
                            jnp.array([[2.0, 1.0], [0.0, 2.0]]))


def test_inla_checks_node_budget_before_fitting():
    def likelihood(predictor, hyper):
        pytest.fail("A grid exceeding the budget must fail before fitting.")

    model = LatentGaussianModel(jnp.eye(1), likelihood, lambda _: 0.0,
                                jnp.ones(1))
    with pytest.raises(ValueError, match="exceeding max_nodes"):
        fit_inla(model, jnp.zeros(1), jnp.zeros(3), order=5, max_nodes=100)
