"""Conditional Laplace marginalization and joint L-MQ reconstruction."""

from collections import namedtuple
from math import isfinite, log, pi
from operator import index

import jax
import jax.numpy as jnp
from jax.scipy.linalg import cho_solve

from ..core import PositionCodec
from .laplace import (
    LaplaceApproximation, LaplaceFitDiagnostics, _factor_precision, _find_mode,
)


JointLaplaceDraws = namedtuple("JointLaplaceDraws", "latent hyper")


class _MarginalProfile:
    def __init__(self, joint, initial_latent, initial_hyper, tolerance,
                 max_iterations):
        self.latent_codec = PositionCodec(initial_latent)
        self.hyper_codec = PositionCodec(initial_hyper)
        self.tolerance = tolerance
        self.max_iterations = max_iterations

        self._cached = None

        def log_joint(latent, hyper):
            return joint(self.latent_codec.unpack(latent),
                         self.hyper_codec.unpack(hyper))

        def potential(latent, hyper):
            return -log_joint(latent, hyper)

        field_score = jax.grad(potential, argnums=0)
        curvature = jax.jacfwd(field_score, argnums=0)
        cross_curvature = jax.jacfwd(field_score, argnums=1)

        def factor(latent, hyper):
            hessian = curvature(latent, hyper)
            return jnp.linalg.cholesky(0.5 * (hessian + hessian.T))

        def sensitivity(latent, hyper):
            cross = cross_curvature(latent, hyper)
            return -cho_solve((factor(latent, hyper), True), cross)

        def log_integral(latent, hyper):
            log_root_det = jnp.log(jnp.diag(factor(latent, hyper))).sum()
            constant = 0.5 * self.latent_codec.size * log(2 * pi)
            return log_joint(latent, hyper) + constant - log_root_det

        partial_score = jax.grad(log_integral, argnums=(0, 1))

        def score(latent, hyper):
            latent_score, hyper_score = partial_score(latent, hyper)
            return hyper_score + sensitivity(latent, hyper).T @ latent_score

        def marginal_curvature(latent, hyper):
            # Differentiate the score along the conditional mode surface.
            directions = sensitivity(latent, hyper)
            basis = jnp.eye(hyper.size, dtype=hyper.dtype)

            def column(v, w):
                return jax.jvp(score, (latent, hyper), (v, w))[1]

            columns = jax.vmap(column, in_axes=1, out_axes=1)
            hessian = columns(directions, basis)
            return -0.5 * (hessian + hessian.T)

        self.log_joint = jax.jit(log_joint)
        self.latent_value_and_grad = jax.jit(jax.value_and_grad(log_joint))
        self.latent_curvature = jax.jit(curvature)
        self.sensitivity = jax.jit(sensitivity)
        self.score = jax.jit(score)
        self.marginal_curvature = jax.jit(marginal_curvature)

    def conditional(self, hyper):
        cached = self._cached
        if cached is not None and bool(jnp.array_equal(hyper, cached[0])):
            return cached[1]

        def log_density(latent):
            return self.log_joint(latent, hyper)

        def value_and_grad(latent):
            return self.latent_value_and_grad(latent, hyper)

        def curvature(latent):
            return self.latent_curvature(latent, hyper)

        latent, value, iterations, gradient_norm = _find_mode(
            value_and_grad, curvature, self.latent_codec.initial,
            self.tolerance, self.max_iterations,
        )
        factor, _ = _factor_precision(curvature(latent), None)
        diagnostics = LaplaceFitDiagnostics(True, iterations, gradient_norm,
                                            False)
        fit = LaplaceApproximation(self.latent_codec, latent, factor, value,
                                    diagnostics, log_density)
        self._cached = (hyper, fit)
        return fit

    def value_and_grad(self, hyper):
        try:
            fit = self.conditional(hyper)
        except (ValueError, RuntimeError):
            # The outer line search can backtrack from an invalid trial.
            return -jnp.inf, jnp.full_like(hyper, jnp.nan)

        return fit.log_normalizer, self.score(fit.flat_mode, hyper)

    def curvature(self, hyper):
        fit = self.conditional(hyper)
        return self.marginal_curvature(fit.flat_mode, hyper)


class LaplaceMarginal:
    """Gaussian fit of the Laplace-marginalized hyperparameters.

        `hyper` is the Gaussian marginal fit, `latent` is the conditional
        Gaussian fit at its mode, and `sensitivity` is the derivative of the
        latent mode with respect to the hyperparameters in packed coordinates.
    """

    def __init__(self, latent, hyper, sensitivity, profile):
        self.latent = latent
        self.hyper = hyper
        self.sensitivity = sensitivity
        self._profile = profile

    def conditional(self, hyper):
        """Fit the latent Gaussian at a supplied hyperparameter position.

            This performs mode optimization and runs outside JIT.
        """
        return self._profile.conditional(self.hyper.codec.pack(hyper))

    def log_density(self, hyper):
        """Evaluate the unnormalized marginal via a host-side mode fit."""
        return self.conditional(hyper).log_normalizer


class LinearizedJointLaplace:
    """Joint Gaussian with a linearly varying conditional latent mean.

        The hyperparameter Gaussian is independent of the residual latent
        Gaussian. The conditional mode sensitivity propagates hyperparameter
        variation to the conditional mean. Joint covariance uses packed
        latent coordinates first, then packed hyperparameters.
    """

    def __init__(self, latent, hyper, sensitivity):
        self.latent = latent
        self.hyper = hyper
        self.sensitivity = sensitivity

    @property
    def covariance(self):
        hyper_cov = self.hyper.covariance
        cross = self.sensitivity @ hyper_cov
        latent_cov = self.latent.covariance + cross @ self.sensitivity.T
        return jnp.block([[latent_cov, cross], [cross.T, hyper_cov]])

    def sample(self, key, sample_shape=()):
        """Draw jointly from the linearized Gaussian approximation.

            Parameters
            ----------
            key : jax.Array
                JAX random key.
            sample_shape : int or tuple of int
                Leading dimensions of the draws.

            Returns
            -------
            JointLaplaceDraws
                Latent and hyperparameter draws in their input structures.
        """
        latent_key, hyper_key = jax.random.split(key)
        latent = self.latent.sample_flat(latent_key, sample_shape)
        hyper = self.hyper.sample_flat(hyper_key, sample_shape)
        latent += (hyper - self.hyper.flat_mode) @ self.sensitivity.T
        return JointLaplaceDraws(self.latent.codec.unpack_draws(latent),
                                 self.hyper.codec.unpack_draws(hyper))

    def with_mean_shift(self, packed_shift):
        """Shift the latent mean relative to its mode, holding covariance."""
        shifted = self.latent.with_mean_shift(packed_shift)
        return type(self)(shifted, self.hyper, self.sensitivity)


def fit_laplace_marginal(joint_log_density, initial_latent, initial_hyper, *,
                         tolerance=1e-6, max_iterations=100):
    """Fit a hyperparameter Gaussian after conditional Laplace integration.

        Parameters
        ----------
        joint_log_density : callable
            Smooth unnormalized joint log density with arguments `(latent,
            hyper)`. The curvature calculation uses JAX derivatives through
            fourth order along the relevant directions.
        initial_latent, initial_hyper : jax.Array or PyTree
            Initial positions for the two blocks. Conditional optimizations
            start from the supplied latent position. Supply one in the
            interior of the explored conditional supports.
        tolerance : float
            Absolute score tolerance for conditional and marginal modes.
        max_iterations : int
            Iteration limit for each mode optimization.

        Returns
        -------
        LaplaceMarginal
            Gaussian hyperparameter fit, conditional latent fit at its mode,
            and the latent mode sensitivity.

        References
        ----------
        Chok, Bayesian Inference for Spatial Extremes, Section 3.2 and
        Appendix C.3. https://arxiv.org/abs/2611.40183
    """
    tolerance = float(tolerance)
    max_iterations = index(max_iterations)
    if not isfinite(tolerance) or tolerance <= 0 or max_iterations < 1:
        raise ValueError("Use a positive tolerance and iteration limit.")

    profile = _MarginalProfile(joint_log_density, initial_latent,
                               initial_hyper, tolerance, max_iterations)
    initial = profile.hyper_codec.initial
    profile.conditional(initial)
    hyper, value, iterations, gradient_norm = _find_mode(
        profile.value_and_grad, profile.curvature, initial, tolerance,
        max_iterations,
    )

    latent = profile.conditional(hyper)
    factor, _ = _factor_precision(profile.curvature(hyper), None)
    diagnostics = LaplaceFitDiagnostics(True, iterations, gradient_norm, False)
    marginal = LaplaceApproximation(profile.hyper_codec, hyper, factor, value,
                                     diagnostics)
    sensitivity = profile.sensitivity(latent.flat_mode, hyper)
    return LaplaceMarginal(latent, marginal, sensitivity, profile)


def linearized_joint_laplace(marginal):
    """Reconstruct the linearized joint Gaussian from a fitted marginal."""
    return LinearizedJointLaplace(marginal.latent, marginal.hyper,
                                 marginal.sensitivity)


def fit_lmq(joint_log_density, initial_latent, initial_hyper, *,
             tolerance=1e-6, max_iterations=100):
    """Fit the marginal and return its linearized joint approximation."""
    marginal = fit_laplace_marginal(
        joint_log_density, initial_latent, initial_hyper,
        tolerance=tolerance, max_iterations=max_iterations,
    )
    return linearized_joint_laplace(marginal)
