"""Dense INLA with Gaussian conditional latent marginals."""

from math import log, pi
from operator import index

import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular
from jax.scipy.special import logsumexp, ndtr

from ..core import PositionCodec
from .latent_gaussian import fit_laplace_marginal
from .quadrature import AGHQResult, _adaptive_rule, _grid_size


def _real_array(value, name):
    array = jnp.asarray(value)
    dtype = jnp.result_type(array, 0.0)
    if not jnp.issubdtype(dtype, jnp.floating):
        raise ValueError(f"{name} must be real.")

    return array.astype(dtype)


def _vector(value, size, name):
    array = _real_array(value, name)
    if array.shape not in ((), (size,)):
        raise ValueError(f"{name} must be scalar or have length {size}.")

    return array


def _precision_factor(precision, size):
    matrix = _real_array(precision, "Prior precision")
    if matrix.shape == (size,):
        valid = jnp.all(jnp.isfinite(matrix) & (matrix > 0))
        return jnp.sqrt(matrix), valid

    if matrix.shape != (size, size):
        raise ValueError("Prior precision must be diagonal or square, with "
                         "size equal to the number of design columns.")

    factor = jnp.linalg.cholesky(matrix)
    valid = jnp.allclose(matrix, matrix.T) & jnp.all(jnp.isfinite(factor))
    return factor, valid


class LatentGaussianModel:
    """Latent Gaussian model with a linear observation predictor.

    Parameters
    ----------
    design : (n, d) jax.Array
        Linear predictor matrix for n observations and d latent coordinates.
    log_likelihood : callable
        Takes `(predictor, hyper)` and returns an (n,) vector of independent
        log likelihood contributions or their scalar sum.
    log_hyperprior : callable
        Scalar log density on the hyperparameter PyTree.
    precision : (d,) or (d, d) jax.Array or callable
        Positive diagonal or symmetric positive-definite latent prior
        precision. A callable takes the hyperparameter PyTree.
    mean : float or (d,) jax.Array or callable, optional
        Conditional latent prior mean. A callable takes the hyperparameters.
    offset : float or (n,) jax.Array, optional
        Fixed offset added to the linear predictor.
    """

    def __init__(self, design, log_likelihood, log_hyperprior, precision, *,
                 mean=None, offset=None):
        self.design = _real_array(design, "Design")
        if self.design.ndim != 2 or not all(self.design.shape):
            raise ValueError("Design must be a nonempty matrix.")

        if not bool(jnp.all(jnp.isfinite(self.design))):
            raise ValueError("Design must be finite.")

        if not callable(log_likelihood) or not callable(log_hyperprior):
            raise TypeError("The likelihood and hyperprior must be callable.")

        n, d = self.design.shape
        self.log_likelihood = log_likelihood
        self.log_hyperprior = log_hyperprior
        self.precision = precision
        self._fixed_factor = None
        if not callable(precision):
            factor, valid = _precision_factor(precision, d)
            if not bool(valid):
                raise ValueError("Prior precision must be finite, symmetric, "
                                 "and positive definite.")

            self._fixed_factor = factor

        self.mean = 0.0 if mean is None else mean
        if not callable(self.mean):
            self.mean = _vector(self.mean, d, "Prior mean")
            if not bool(jnp.all(jnp.isfinite(self.mean))):
                raise ValueError("Prior mean must be finite.")

        self.offset = _vector(0.0 if offset is None else offset, n, "Offset")
        if not bool(jnp.all(jnp.isfinite(self.offset))):
            raise ValueError("Offset must be finite.")

    def log_joint(self, latent, hyper):
        """Evaluate the joint log density with a normalized latent prior."""
        n, d = self.design.shape
        latent = _real_array(latent, "Latent position")
        if latent.shape != (d,):
            raise ValueError("Latent position must match the design columns.")

        log_hyperprior = _real_array(self.log_hyperprior(hyper), "Hyperprior")
        if log_hyperprior.shape != ():
            raise ValueError("The hyperprior log density must be scalar.")

        factor = self._fixed_factor
        valid = True
        if factor is None:
            factor, valid = _precision_factor(self.precision(hyper), d)

        mean = self.mean
        if callable(mean):
            mean = _vector(mean(hyper), d, "Prior mean")

        residual = latent - mean
        if factor.ndim == 1:
            whitened, diagonal = factor * residual, factor
        else:
            whitened, diagonal = factor.T @ residual, jnp.diag(factor)

        log_prior = (jnp.sum(jnp.log(diagonal)) - 0.5 * d * log(2 * pi)
                     - 0.5 * jnp.vdot(whitened, whitened))
        predictor = self.design @ latent + self.offset
        log_likelihood = _real_array(self.log_likelihood(predictor, hyper),
                                     "Log likelihood")
        if log_likelihood.shape not in ((), (n,)):
            raise ValueError("Log likelihood must be scalar or have one "
                             "entry per design row.")

        total = log_hyperprior + log_prior + jnp.sum(log_likelihood)
        valid = valid & ~jnp.isneginf(log_hyperprior)
        return jnp.where(valid, total, -jnp.inf)


def _mixture_moments(weights, means, variances):
    mean = weights @ means
    variance = weights @ (variances + (means - mean) ** 2)
    return mean, variance


class GaussianMarginal:
    """One latent coordinate's mixture of conditional Gaussian marginals."""

    def __init__(self, log_weights, means, variances):
        self._log_weights = log_weights
        self._means = means
        self._variances = variances
        self.mean, self.variance = _mixture_moments(jnp.exp(log_weights),
                                                   means, variances)

    def _standardize(self, value):
        return (jnp.asarray(value)[..., None] - self._means) / jnp.sqrt(
            self._variances)

    def cdf(self, value):
        """Return the marginal cumulative probability at each input value."""
        return ndtr(self._standardize(value)) @ jnp.exp(self._log_weights)

    def log_prob(self, value):
        """Return the normalized marginal log density at each input value."""
        scaled = self._standardize(value)
        log_scale = log(2 * pi) + jnp.log(self._variances)
        return logsumexp(self._log_weights - 0.5 * (scaled**2 + log_scale),
                         axis=-1)


class INLAResult:
    """Hyperparameter quadrature and Gaussian-conditional latent marginals.

    `hyper` contains the supported quadrature nodes and normalized weights.
    `latent_mean` and `latent_variance` contain one entry per design column.
    """

    def __init__(self, hyper, means, variances):
        self.hyper = hyper
        self._means = means
        self._variances = variances
        self.latent_mean, self.latent_variance = _mixture_moments(
            hyper.weights, means, variances)

    @property
    def log_normalizer(self):
        return self.hyper.log_normalizer

    def marginal(self, coordinate):
        """Return the univariate marginal for a zero-based latent index."""
        coordinate = index(coordinate)
        if not 0 <= coordinate < self.latent_mean.size:
            raise IndexError("Latent coordinate is out of range.")

        return GaussianMarginal(self.hyper.log_weights,
                                self._means[:, coordinate],
                                self._variances[:, coordinate])


def _conditional_variance(fit):
    factor = fit.precision_cholesky
    identity = jnp.eye(factor.shape[0], dtype=factor.dtype)
    root = solve_triangular(factor, identity, lower=True)
    return jnp.sum(root**2, axis=0)


def fit_inla(model, initial_latent, initial_hyper, *, order=7,
             max_nodes=100_000, tolerance=None, max_iterations=100):
    """Integrate Gaussian-conditional marginals over hyperparameter nodes.

    Parameters
    ----------
    model : LatentGaussianModel
        Model with proper conditional latent Gaussian priors.
    initial_latent : (d,) jax.Array
        Initial latent position with one entry per design column.
    initial_hyper : jax.Array or PyTree
        Initial point for the Laplace-marginalized hyperparameter density.
    order : int
        Adaptive Gauss–Hermite order along each hyperparameter coordinate.
    max_nodes : int
        Maximum number of tensor-product nodes before checking support.
    tolerance : float or None
        Score tolerance for conditional and marginal mode fits. The default
        is 1e-6 with float64 coordinates and 1e-4 at lower precision.
    max_iterations : int
        Maximum mode-fitting iterations per conditional or marginal fit.

    Returns
    -------
    INLAResult
        Normalized hyperparameter quadrature and weighted latent marginals.
        Nodes with zero hyperprior density are omitted.

    References
    ----------
    Rue, Martino, and Chopin, JRSS B, 2009.
    https://doi.org/10.1111/j.1467-9868.2008.00700.x
    """
    if not isinstance(model, LatentGaussianModel):
        raise TypeError("fit_inla requires a LatentGaussianModel.")

    initial_latent = _real_array(initial_latent, "Initial latent position")
    if initial_latent.shape != (model.design.shape[1],):
        raise ValueError("Initial latent position must match the design "
                         "columns.")

    hyper_codec = PositionCodec(initial_hyper)
    _grid_size(hyper_codec.size, order, max_nodes)
    if tolerance is None:
        bits = min(jnp.finfo(initial_latent.dtype).bits,
                   jnp.finfo(hyper_codec.dtype).bits)
        tolerance = 1e-6 if bits >= 64 else 1e-4

    marginal = fit_laplace_marginal(
        model.log_joint, initial_latent, initial_hyper, tolerance=tolerance,
        max_iterations=max_iterations,
    )
    hyper_fit = marginal.hyper
    flat_nodes, log_measure = _adaptive_rule(hyper_fit, order, max_nodes)

    nodes, log_masses, means, variances = [], [], [], []
    for i, (node, log_weight) in enumerate(zip(flat_nodes, log_measure)):
        hyper = hyper_fit.codec.unpack(node)
        prior = jnp.asarray(model.log_hyperprior(hyper))
        if bool(jnp.isneginf(prior)):
            continue

        if not bool(jnp.isfinite(prior)):
            raise ValueError(f"Nonfinite hyperprior at INLA node {i}.")

        try:
            if bool(jnp.array_equal(node, hyper_fit.flat_mode)):
                fit = marginal.latent
            else:
                fit = marginal.conditional(hyper)
        except (ValueError, RuntimeError) as error:
            raise RuntimeError(f"Conditional Laplace fit failed at INLA "
                               f"node {i}: {error}") from error

        variance = _conditional_variance(fit)
        log_mass = log_weight + fit.log_normalizer
        if not bool(jnp.isfinite(log_mass) & jnp.all(jnp.isfinite(variance))
                    & jnp.all(variance > 0)):
            raise ValueError(f"Nonfinite mass or invalid variance at INLA "
                             f"node {i}.")

        nodes.append(node)
        log_masses.append(log_mass)
        means.append(fit.flat_mean)
        variances.append(variance)

    if not nodes:
        raise ValueError("No INLA quadrature nodes lie in the hyperprior "
                         "support.")

    integrated = AGHQResult(hyper_fit.codec, jnp.stack(nodes),
                            jnp.stack(log_masses), hyper_fit)
    return INLAResult(integrated, jnp.stack(means), jnp.stack(variances))
