"""Mode fitting and Gaussian Laplace approximations."""

from collections import namedtuple
from math import isfinite
from operator import index

import jax
import jax.numpy as jnp
from jax.scipy.linalg import cho_solve, solve_triangular

from ..core import PositionCodec, Target
from ..kernels.laplace_reference import GaussianReference


LaplaceFitDiagnostics = namedtuple(
    "LaplaceFitDiagnostics", "converged iterations gradient_norm regularized"
)


class LaplaceApproximation:
    """Gaussian approximation with separate modal and distribution centers.

    The precision is stored as a lower-triangular Cholesky factor. Public
    positions retain their input PyTree structure, and precision operations
    use the coordinates defined by ``codec``.
    """

    def __init__(self, codec, flat_mode, precision_cholesky,
                 log_density_at_mode, diagnostics, flat_log_density=None, *,
                 flat_mean=None):
        self.codec = codec
        self.flat_mode = flat_mode
        self.flat_mean = flat_mode if flat_mean is None else flat_mean
        self.precision_cholesky = precision_cholesky
        self.log_density_at_mode = log_density_at_mode
        self.diagnostics = diagnostics
        self.flat_log_density = flat_log_density
        self._log_gaussian_normalizer = (
            0.5 * flat_mode.size * jnp.log(2 * jnp.pi)
            - jnp.log(jnp.diag(precision_cholesky)).sum()
        )

    @property
    def mode(self):
        return self.codec.unpack(self.flat_mode)

    @property
    def mean(self):
        return self.codec.unpack(self.flat_mean)

    @property
    def precision(self):
        factor = self.precision_cholesky
        return factor @ factor.T

    @property
    def covariance(self):
        identity = jnp.eye(self.flat_mode.size, dtype=self.flat_mode.dtype)
        return self.solve_precision(identity)

    @property
    def regularized(self):
        return self.diagnostics.regularized

    @property
    def log_normalizer(self):
        """Approximate log integral of the density, or None after flooring."""
        if self.regularized:
            return None

        return self.log_density_at_mode + self._log_gaussian_normalizer

    def solve_precision(self, rhs):
        """Solve against the precision for a packed vector or matrix."""
        return cho_solve((self.precision_cholesky, True), rhs)

    def as_reference(self):
        """Return a Gaussian proposal reference centered at the fitted mode."""
        return GaussianReference(self.flat_mode, self.precision_cholesky)

    def with_mean_shift(self, shift):
        """Return an approximation centered at the mode plus a packed shift."""
        shift = jnp.asarray(shift, dtype=self.flat_mode.dtype)
        if shift.shape != self.flat_mode.shape:
            raise ValueError("The mean shift must match the packed mode.")

        return type(self)(
            self.codec, self.flat_mode, self.precision_cholesky,
            self.log_density_at_mode, self.diagnostics, self.flat_log_density,
            flat_mean=self.flat_mode + shift,
        )

    def sample_flat(self, key, sample_shape=()):
        """Draw Gaussian samples with one final packed coordinate axis."""
        try:
            shape = (index(sample_shape),)
        except TypeError:
            shape = tuple(sample_shape)

        size = self.flat_mode.size
        noise = jax.random.normal(key, shape + (size,), self.flat_mode.dtype)
        factor = self.precision_cholesky
        values = solve_triangular(factor.T, noise.reshape(-1, size).T)
        return self.flat_mean + values.T.reshape(noise.shape)

    def sample(self, key, sample_shape=()):
        """Draw Gaussian samples in the original parameter structure."""
        return self.codec.unpack_draws(self.sample_flat(key, sample_shape))

    def log_prob(self, position):
        """Evaluate the Gaussian log density for one or more positions."""
        leaves, structure = jax.tree.flatten(position)
        if structure != self.codec.structure:
            raise ValueError("Position structure must match the fitted mode.")

        packed = []
        batch_shape = None
        for leaf, (_, coordinates, shape) in zip(leaves,
                                                self.codec.coordinates):
            values = jnp.asarray(leaf, dtype=self.flat_mode.dtype)
            start = values.ndim - len(shape)
            if start < 0 or values.shape[start:] != shape:
                raise ValueError("Position leaf shapes must match the mode.")

            leading = values.shape[:start]
            if batch_shape is not None and leading != batch_shape:
                raise ValueError("Leaves must share the same batch shape.")

            batch_shape = leading
            size = coordinates.stop - coordinates.start
            packed.append(values.reshape(leading + (size,)))

        delta = jnp.concatenate(packed, axis=-1) - self.flat_mean
        whitened = delta @ self.precision_cholesky
        quadratic = jnp.sum(whitened ** 2, axis=-1)
        return -0.5 * quadratic - self._log_gaussian_normalizer


def _finite_density(value, gradient):
    return bool(jnp.isfinite(value) & jnp.all(jnp.isfinite(gradient)))


def _factor_precision(curvature, eigenvalue_floor=None):
    curvature = jnp.asarray(curvature)
    if not bool(jnp.all(jnp.isfinite(curvature))):
        raise ValueError("The negative log-density Hessian must be finite.")

    precision = 0.5 * (curvature + curvature.T)
    if eigenvalue_floor is not None:
        floor = float(eigenvalue_floor)
        if not isfinite(floor) or floor <= 0:
            raise ValueError("Use a finite, positive eigenvalue floor.")

        values, vectors = jnp.linalg.eigh(precision)
        if bool(jnp.any(values < floor)):
            # Triangularize a square root without forming the normal matrix.
            root = jnp.sqrt(jnp.maximum(values, floor))[:, None] * vectors.T
            upper = jnp.linalg.qr(root, mode="r")
            signs = jnp.where(jnp.diag(upper) < 0, -1, 1)
            factor = (signs[:, None] * upper).T

            valid = jnp.isfinite(factor).all() & (jnp.diag(factor) > 0).all()
            if bool(valid):
                return factor, True

            raise ValueError("The floored Hessian could not be factored.")

    factor = jnp.linalg.cholesky(precision)
    if not bool(jnp.all(jnp.isfinite(factor)) & (jnp.diag(factor) > 0).all()):
        raise ValueError("The negative log-density Hessian must be positive "
                         "definite for a Laplace approximation.")

    return factor, False


def _gradient_norm(gradient):
    return float(jnp.max(jnp.abs(gradient)))


def _search_direction(precision, gradient):
    factor = jnp.linalg.cholesky(0.5 * (precision + precision.T))
    if bool(jnp.all(jnp.isfinite(factor))):
        direction = cho_solve((factor, True), gradient)
        if bool(jnp.all(jnp.isfinite(direction)) & (gradient @ direction > 0)):
            return direction

    return gradient / max(1.0, _gradient_norm(gradient))


def _line_search(value_and_grad, position, value, gradient, direction):
    slope = float(gradient @ direction)
    old_norm = _gradient_norm(gradient)
    roundoff = float(jnp.finfo(position.dtype).eps * max(1, abs(float(value))))
    cancellation_allowance = 16 * roundoff
    step = 1.0

    for _ in range(40):
        candidate = position + step * direction
        candidate_value, candidate_gradient = value_and_grad(candidate)
        if _finite_density(candidate_value, candidate_gradient):
            change = float(candidate_value - value)
            gain = step * slope
            minimum = 1e-4 * gain
            if change >= minimum:
                return candidate, candidate_value, candidate_gradient

            rounding = minimum <= roundoff and change >= -roundoff
            # Cancellation may lose several ulps of the final objective.
            cancellation = (gain <= cancellation_allowance
                            and change >= -cancellation_allowance)
            if rounding or cancellation:
                norm = _gradient_norm(candidate_gradient)
                if ((rounding and norm < old_norm)
                        or (cancellation and norm <= 0.5 * old_norm)):
                    return candidate, candidate_value, candidate_gradient

        step *= 0.5

    return None


def _find_mode(value_and_grad, curvature, position, tolerance, max_iterations):
    value, gradient = value_and_grad(position)
    if not _finite_density(value, gradient):
        raise ValueError("Use an initial log density and gradient that are "
                         "finite.")

    for iteration in range(max_iterations + 1):
        norm = _gradient_norm(gradient)
        if norm <= tolerance:
            return position, value, iteration, norm

        if iteration == max_iterations:
            break

        precision = curvature(position)
        direction = _search_direction(precision, gradient)
        trial = _line_search(value_and_grad, position, value, gradient,
                             direction)
        if trial is None:
            direction = gradient / max(1.0, norm)
            trial = _line_search(value_and_grad, position, value, gradient,
                                 direction)

        if trial is None:
            raise RuntimeError(f"Mode fitting stalled (gradient norm "
                               f"{norm:g}).")

        position, value, gradient = trial

    raise RuntimeError(f"Mode fitting did not converge in {max_iterations} "
                       f"iterations (gradient norm {norm:g}).")


def fit_laplace(target, initial_position=None, *, mode=None, tolerance=1e-5,
                max_iterations=100, eigenvalue_floor=None):
    """Fit a Gaussian Laplace approximation to an exact log density.

    Parameters
    ----------
    target : Target or callable
        Unnormalized scalar log density on a flat vector or parameter PyTree.
    initial_position : jax.Array or PyTree, optional
        Starting point with finite log density and gradient. A bound Target
        supplies its initial position when omitted.
    mode : jax.Array or PyTree, optional
        A supplied stationary mode. This bypasses optimization and is checked
        against the exact log density and the gradient tolerance.
    tolerance : float, optional
        Absolute infinity-norm tolerance for the modal gradient.
    max_iterations : int, optional
        Maximum number of mode-finding iterations.
    eigenvalue_floor : float, optional
        Explicit lower bound for the precision eigenvalues. The default
        requires a positive-definite Hessian without repair.

    Returns
    -------
    LaplaceApproximation
        Fitted Gaussian and mode diagnostics. ``log_normalizer`` is None if
        the precision required eigenvalue flooring.
    """
    tolerance = float(tolerance)
    max_iterations = index(max_iterations)
    if not isfinite(tolerance) or tolerance <= 0 or max_iterations < 0:
        raise ValueError("Use a positive tolerance and a nonnegative "
                         "iteration limit.")

    if isinstance(target, Target):
        codec = target.codec
        log_density = target.flat_log_density
    else:
        example = initial_position if initial_position is not None else mode
        if example is None:
            raise ValueError("Supply an initial position or a mode.")

        codec = PositionCodec(example)

        def log_density(position):
            return target(codec.unpack(position))

    value_and_grad = jax.jit(jax.value_and_grad(log_density))
    hessian = jax.hessian(log_density)

    @jax.jit
    def curvature(position):
        return -hessian(position)

    if mode is None:
        if initial_position is None:
            start = codec.initial
        else:
            start = codec.pack(initial_position)

        center, value, iterations, norm = _find_mode(
            value_and_grad, curvature, start, tolerance, max_iterations
        )
    else:
        center = codec.pack(mode)
        value, gradient = value_and_grad(center)
        if not _finite_density(value, gradient):
            raise ValueError("The supplied mode needs a finite log density "
                             "and gradient.")

        iterations = 0
        norm = _gradient_norm(gradient)
        if norm > tolerance:
            raise ValueError(f"The supplied mode is not stationary (gradient "
                             f"norm {norm:g}).")

    precision = curvature(center)
    factor, regularized = _factor_precision(precision, eigenvalue_floor)
    diagnostics = LaplaceFitDiagnostics(True, iterations, norm, regularized)
    return LaplaceApproximation(codec, center, factor, value, diagnostics,
                                log_density)
