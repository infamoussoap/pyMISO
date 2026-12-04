"""Adaptive Gauss–Hermite quadrature in modal coordinates."""

from math import isfinite, log
from operator import index

import jax
import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular
from jax.scipy.special import logsumexp
from scipy.special import roots_hermite

from ..core import PositionCodec, Target
from .laplace import fit_laplace


class AGHQResult:
    """A quadrature rule with normalized target weights.

    ``nodes`` and ``mean`` retain the target PyTree structure. ``flat_nodes``
    and ``covariance`` use the coordinates specified by ``codec``.
    ``log_masses`` are unnormalized, and ``log_normalizer`` estimates the
    log integral of the supplied target density.
    """

    def __init__(self, codec, flat_nodes, log_masses, approximation):
        flat_nodes = jnp.asarray(flat_nodes)
        log_masses = jnp.asarray(log_masses)
        if (flat_nodes.ndim != 2 or flat_nodes.shape[1] != codec.size
                or log_masses.shape != flat_nodes.shape[:1]):
            raise ValueError("Use one scalar log mass per packed node.")

        dtype = jnp.result_type(log_masses, 0.0)
        if not jnp.issubdtype(dtype, jnp.floating):
            raise ValueError("Quadrature log masses must be real.")

        log_masses = log_masses.astype(dtype)
        if not bool(jnp.isfinite(flat_nodes).all()):
            raise ValueError("Quadrature nodes must be finite.")

        if bool((jnp.isnan(log_masses) | jnp.isposinf(log_masses)).any()):
            raise ValueError("Quadrature log masses contain NaN or +inf.")

        if not bool(jnp.isfinite(log_masses).any()):
            raise ValueError("All quadrature nodes have zero target mass.")

        offset = jnp.max(log_masses)
        centered = log_masses - offset
        log_total = logsumexp(centered)
        log_normalizer = offset + log_total
        if not bool(jnp.isfinite(log_normalizer)):
            raise ValueError("The quadrature log normalizer is nonfinite.")

        self.codec = codec
        self.flat_nodes = flat_nodes
        self.log_masses = log_masses
        self.approximation = approximation
        self.log_normalizer = log_normalizer
        self.log_weights = centered - log_total
        self.weights = jnp.exp(self.log_weights)

        active = self.weights > 0
        if bool(active.all()):
            self._active_nodes = self.flat_nodes
            self._active_weights = self.weights
        else:
            indices = jnp.flatnonzero(active)
            self._active_nodes = self.flat_nodes[indices]
            self._active_weights = self.weights[indices]

    @property
    def nodes(self):
        """Return the nodes with a leading node axis on each PyTree leaf."""
        return self.codec.unpack_draws(self.flat_nodes)

    def _packed_mean(self):
        return self._active_weights @ self._active_nodes

    @property
    def mean(self):
        """Return the quadrature mean in the target's parameter structure."""
        return self.codec.unpack(self._packed_mean())

    @property
    def covariance(self):
        """Return the quadrature covariance in packed coordinates."""
        centered = self._active_nodes - self._packed_mean()
        return centered.T @ (self._active_weights[:, None] * centered)

    def expectation(self, observable):
        """Integrate a JAX callable on nodes with positive normalized weight.

        Parameters
        ----------
        observable : callable
            A function from one parameter PyTree to an array or PyTree of
            values. It is evaluated only where the normalized weight is
            positive.

        Returns
        -------
        jax.Array or PyTree
            Quadrature expectation in the structure of the observable.
        """
        nodes = self.codec.unpack_draws(self._active_nodes)
        values = jax.vmap(observable)(nodes)
        weights = self._active_weights
        return jax.tree.map(lambda x: jnp.tensordot(weights, x, axes=1),
                            values)


def _grid_size(dimension, order, max_nodes):
    order, max_nodes = index(order), index(max_nodes)
    if order < 1 or max_nodes < 1:
        raise ValueError("Use a positive quadrature order and node budget.")

    size = 1
    for _ in range(dimension):
        if size > max_nodes // order:
            raise ValueError(f"Quadrature requires {order}^{dimension} nodes, "
                             f"exceeding max_nodes={max_nodes}.")

        size *= order

    index_dtype = jnp.int64 if jax.config.x64_enabled else jnp.int32
    if size > jnp.iinfo(index_dtype).max:
        raise ValueError("The quadrature grid exceeds the JAX index range.")

    return size


def _hermite_rule(order, dtype):
    nodes, weights = roots_hermite(order)
    if not all(isfinite(z) and isfinite(w) and w > 0
               for z, w in zip(nodes, weights)):
        raise ValueError(f"Hermite nodes or weights lost precision at order "
                         f"{order}. Use a smaller order.")

    # Work in log space before transferring tiny tail weights to JAX.
    measure = [log(w) + z * z for z, w in zip(nodes, weights)]
    return jnp.asarray(nodes, dtype=dtype), jnp.asarray(measure, dtype=dtype)


def _adaptive_rule(approximation, order, max_nodes):
    center = approximation.flat_mode
    dimension = center.size
    order = index(order)
    size = _grid_size(dimension, order, max_nodes)
    nodes, measure = _hermite_rule(order, center.dtype)
    strides = [order ** i for i in reversed(range(dimension))]
    indices = (jnp.arange(size)[:, None] // jnp.asarray(strides)) % order
    abscissas = nodes[indices]

    factor = approximation.precision_cholesky
    offsets = solve_triangular(factor.T, abscissas.T, lower=False).T
    flat_nodes = center + jnp.sqrt(2) * offsets

    log_jacobian = 0.5 * dimension * jnp.log(2)
    log_jacobian -= jnp.log(jnp.diag(factor)).sum()
    return flat_nodes, measure[indices].sum(axis=1) + log_jacobian


def adaptive_gauss_hermite(target, initial_position=None, *, order=7,
                           max_nodes=100_000, mode=None, tolerance=1e-5,
                           max_iterations=100):
    """Integrate a low-dimensional target with adaptive Gauss–Hermite rules.

    Parameters
    ----------
    target : Target or callable
        Unnormalized log density on a flat vector or parameter PyTree.
    initial_position : jax.Array or PyTree, optional
        Starting point for the mode search. A bound Target supplies its
        initial position if omitted.
    order : int, optional
        Number of Gauss–Hermite nodes per coordinate.
    max_nodes : int, optional
        Budget for the full tensor grid, checked before the fit or allocation.
    mode : jax.Array or PyTree, optional
        Verified stationary position to use in place of mode search.
    tolerance : float, optional
        Absolute infinity-norm tolerance for the modal gradient.
    max_iterations : int, optional
        Maximum number of mode-finding iterations.

    Returns
    -------
    AGHQResult
        Adapted nodes, normalized weights, moments, and log normalizer.

    References
    ----------
    Bilodeau, Stringer, and Tang, Stochastic Convergence Rates and
    Applications of Adaptive Quadrature in Bayesian Inference, JASA, 2024.
    https://doi.org/10.1080/01621459.2022.2141635
    """
    if isinstance(target, Target):
        codec = target.codec
    else:
        example = initial_position if initial_position is not None else mode
        if example is None:
            raise ValueError("Supply an initial position or a mode.")

        codec = PositionCodec(example)

    _grid_size(codec.size, order, max_nodes)
    approximation = fit_laplace(target, initial_position, mode=mode,
                                tolerance=tolerance,
                                max_iterations=max_iterations)
    nodes, log_measure = _adaptive_rule(approximation, order, max_nodes)
    log_density = jax.vmap(approximation.flat_log_density)(nodes)
    return AGHQResult(approximation.codec, nodes, log_density + log_measure,
                      approximation)
