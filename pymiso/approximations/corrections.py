"""Leading local mean correction for Laplace approximations."""

import jax
import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular

from .laplace import LaplaceApproximation


def _contract_third_derivative(fit):
    log_density = fit.flat_log_density
    if log_density is None:
        raise ValueError("Supply a contraction for a fit without a density.")

    factor = fit.precision_cholesky
    if factor.ndim == 1:
        root = jnp.diag(1 / factor)
    else:
        identity = jnp.eye(factor.shape[0], dtype=factor.dtype)
        root = solve_triangular(factor.T, identity, lower=False)

    negative_score = jax.grad(lambda position: -log_density(position))

    def trace(position):
        _, hessian_vector = jax.linearize(negative_score, position)
        products = jax.vmap(hessian_vector, in_axes=1, out_axes=1)(root)
        return jnp.vdot(root, products)

    # The columns of root hold the covariance fixed as position varies.
    return jax.grad(trace)(fit.flat_mode)


def _pack_contraction(fit, contraction):
    leaves, structure = jax.tree.flatten(contraction)
    if any(jnp.iscomplexobj(leaf) for leaf in leaves):
        raise ValueError("The contraction must be real.")

    if structure == fit.codec.structure:
        try:
            return fit.codec.pack(contraction)
        except (TypeError, ValueError):
            pass

    # A packed vector can differ in shape from a single array parameter.
    try:
        return jnp.asarray(contraction, dtype=fit.flat_mode.dtype)
    except (TypeError, ValueError) as error:
        message = "The contraction must match the latent mode."
        raise ValueError(message) from error


def _flat_mean_shift(approximation, contraction):
    fit = getattr(approximation, "latent", approximation)
    if not isinstance(fit, LaplaceApproximation):
        raise TypeError("Use a Laplace or linearized joint Laplace fit.")

    if fit.regularized:
        raise ValueError("TMC requires unregularized positive curvature.")

    if contraction is None:
        contraction = _contract_third_derivative(fit)
    else:
        contraction = _pack_contraction(fit, contraction)

    if contraction.shape != fit.flat_mode.shape:
        raise ValueError("The contraction must match the latent mode.")

    if not bool(jnp.all(jnp.isfinite(contraction))):
        raise ValueError("The contraction must contain finite values.")

    shift = -0.5 * fit.solve_precision(contraction)
    if not bool(jnp.all(jnp.isfinite(shift))):
        raise ValueError("The Laplace mean correction is nonfinite.")

    return fit, shift


def third_order_mean_shift(approximation, *, contraction=None):
    """ Compute the leading third-order shift of a Laplace mean.

        Parameters
        ----------
        approximation : LaplaceApproximation or LinearizedJointLaplace
            Fit at a smooth interior mode with positive-definite curvature.
            A joint fit uses the conditional latent mode at the fitted
            hyperparameter mode.
        contraction : (d,) jax.Array or PyTree, optional
            Precomputed contraction of the third derivative tensor of the
            negative log density with the conditional covariance. A PyTree
            must match the latent mode. By default, JAX computes the
            derivative of a Hessian trace at fixed covariance.

        Returns
        -------
        shift : jax.Array or PyTree
            Correction with the shape and structure of the latent mode.

        References
        ----------
        Chok, Bayesian Inference for Spatial Extremes, section 3.3.
        https://arxiv.org/abs/2611.40183
    """
    fit, shift = _flat_mean_shift(approximation, contraction)
    return fit.codec.unpack(shift)


def apply_tmc(approximation, *, contraction=None):
    """ Center a copy of the approximation at its third-order corrected mean.

        The shift is measured from the original mode. A joint approximation
        retains its fitted hyperparameter law and covariance.

        Parameters
        ----------
        approximation : LaplaceApproximation or LinearizedJointLaplace
            Fit to correct.
        contraction : (d,) jax.Array or PyTree, optional
            Precomputed contraction as described in third_order_mean_shift.

        Returns
        -------
        LaplaceApproximation or LinearizedJointLaplace
            Approximation centered on the corrected latent mean.
    """
    _, shift = _flat_mean_shift(approximation, contraction)
    return approximation.with_mean_shift(shift)
