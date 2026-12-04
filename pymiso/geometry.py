"""Affine domains and smooth coordinate transforms."""

import math
from collections import namedtuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.scipy.linalg import cho_solve

from .integrators import velocity


FeasibleTrace = namedtuple("FeasibleTrace", "draws counts occupancy")


class Polytope:
    """ Represent the full-dimensional domain `A @ x <= b`.

        Rows of A are outward normals. A has shape (m, d) and b has
        shape (m,), with m inequalities in d coordinates.
    """

    def __init__(self, A, b):
        A, b = jnp.asarray(A), jnp.asarray(b)
        if A.ndim != 2 or not all(A.shape) or b.shape != (A.shape[0],):
            raise ValueError("Expected A with shape (m, d) and b with (m,).")
        if not bool(jnp.all(jnp.isfinite(A)) & jnp.all(jnp.isfinite(b))):
            raise ValueError("Polytope coefficients must be finite.")

        dtype = jnp.result_type(A, b, 0.0)
        self.A, self.b = A.astype(dtype), b.astype(dtype)
        self.dimension = A.shape[1]

        norms = jnp.linalg.norm(self.A, axis=1)
        if bool(jnp.any(norms == 0)):
            raise ValueError("Constraint normals must have nonzero length.")

        self.unit_normals = self.A / norms[:, None]

    def slacks(self, position):
        A, b = self.A.astype(position.dtype), self.b.astype(position.dtype)
        return b - A @ position

    def contains(self, position):
        return jnp.all(self.slacks(position) >= 0)

    def interior(self, position):
        return jnp.all(self.slacks(position) > 0)

    def advance(self, position, momentum, duration, inverse_mass=1.0,
                max_reflections=32):
        """ Drift with specular reflections in the given kinetic metric.

            Parameters
            ----------
            position, momentum : (d,) jax.Array
                Initial position and canonical momentum.
            duration : float
                Nonnegative integration time.
            inverse_mass : float or jax.Array
                Scalar, diagonal entries, or the full inverse mass matrix.
            max_reflections : int
                Maximum number of wall hits during one drift.

            Returns
            -------
            position, momentum : (d,) jax.Array
                State after the drift.
            reflections : jax.Array
                Number of accepted reflections.
            valid : jax.Array
                Whether the drift completed without an ambiguous collision.
        """
        A, b = self.A.astype(position.dtype), self.b.astype(position.dtype)
        normals = self.unit_normals.astype(position.dtype)
        duration = jnp.asarray(duration, dtype=position.dtype)
        tolerance = 16 * jnp.finfo(position.dtype).eps
        start = (position, momentum, duration, jnp.int32(0),
                 self.contains(position) & (duration >= 0))

        def running(state):
            return (state[2] > 0) & state[4]

        def drift(state):
            x, p, remaining, count, _ = state
            v = velocity(p, inverse_mass)
            slacks = jnp.maximum(b - A @ x, 0)
            rates = A @ v
            positive = rates > 0
            times = slacks / jnp.where(positive, rates, 1)
            times = jnp.where(positive, times, jnp.inf)
            wall = jnp.argmin(times)
            time = times[wall]

            def reflect(_):
                normal = normals[wall]
                closely_aligned = jnp.all(
                    jnp.abs(normals - normal) <= tolerance, axis=1)
                simultaneous = jnp.abs(times - time) <= tolerance * duration
                ambiguous = jnp.any(simultaneous & ~closely_aligned)
                valid = (~ambiguous) & (count < max_reflections)

                normal_velocity = velocity(normal, inverse_mass)
                impulse = 2 * (normal @ v) / (normal @ normal_velocity)
                return (x + time * v, p - impulse * normal,
                        remaining - time, count + valid.astype(count.dtype),
                        valid)

            def finish(_):
                return (x + remaining * v, p, jnp.zeros_like(remaining),
                        count, jnp.bool_(True))

            return lax.cond(time <= remaining, reflect, finish, operand=None)

        x, p, _, count, valid = lax.while_loop(running, drift, start)
        return x, p, count, valid & self.contains(x) & jnp.all(jnp.isfinite(p))

    def dikin_terms(self, position, regularization=1e-6):
        """ Return the precision factor and inverse-metric divergence.

            Parameters
            ----------
            position : (d,) jax.Array
                Point in the strict interior.
            regularization : float
                Ridge added to the log-barrier Hessian.

            Returns
            -------
            precision_factor : (d, d) jax.Array
                Lower Cholesky factor of the regularized barrier Hessian.
            divergence : (d,) jax.Array
                Divergence of the inverse regularized Hessian.
        """
        A = self.A.astype(position.dtype)
        slacks = self.slacks(position)
        scaled_normals = A / slacks[:, None]
        precision = scaled_normals.T @ scaled_normals
        precision += regularization * jnp.eye(self.dimension, dtype=A.dtype)
        factor = jnp.linalg.cholesky(precision)

        C_normals = cho_solve((factor, True), scaled_normals.T)
        inner = jnp.sum(scaled_normals * C_normals.T, axis=1)
        divergence = -2 * C_normals @ inner
        return factor, divergence


class Box(Polytope):
    """ Represent finite scalar or vector bounds in flat coordinates. """

    def __init__(self, lower, upper):
        lower, upper = jnp.broadcast_arrays(jnp.asarray(lower),
                                           jnp.asarray(upper))
        self.lower, self.upper = jnp.atleast_1d(lower), jnp.atleast_1d(upper)
        if self.lower.ndim != 1 or not bool(jnp.all(self.lower < self.upper)):
            raise ValueError("Box bounds must be vectors with lower < upper.")

        dtype = jnp.result_type(lower, upper, 0.0)
        eye = jnp.eye(self.lower.size, dtype=dtype)
        super().__init__(jnp.concatenate((eye, -eye)),
                         jnp.concatenate((self.upper, -self.lower)))


def positive_transform(position):
    """ Map a real vector to positive coordinates with its log Jacobian. """
    return jnp.exp(position), jnp.sum(position)


def interval_transform(position, lower, upper):
    """ Map a real vector into open intervals and return its log Jacobian. """
    lower, upper = jnp.asarray(lower), jnp.asarray(upper)
    span = upper - lower
    constrained = lower + span * jax.nn.sigmoid(position)
    log_jacobian = jnp.log(span) - jax.nn.softplus(position)
    log_jacobian -= jax.nn.softplus(-position)
    return constrained, jnp.sum(log_jacobian)


def simplex_transform(position):
    """ Map d real coordinates to a (d + 1)-component simplex.

        Return the log Jacobian for the chart of the first d components.
    """
    zeros = jnp.zeros((1,), dtype=position.dtype)
    log_prob = jax.nn.log_softmax(jnp.concatenate((position, zeros)))
    return jnp.exp(log_prob), jnp.sum(log_prob)


def transformed_log_density(log_density, transform):
    """ Add a coordinate transform and its log Jacobian to a log density. """

    def evaluate(position):
        constrained, log_jacobian = transform(position)
        return log_density(constrained) + log_jacobian

    return evaluate


def penalized_log_density(log_density, domain, strength=1.0, target=None):
    """ Build a soft extension by penalizing squared wall violations.

        Parameters
        ----------
        log_density : callable
            Base log density defined inside and outside the domain.
        domain : Polytope
            Feasible set in flat coordinates.
        strength : float
            Nonnegative penalty for crossing walls. The caller supplies
            a base density and penalty with a finite normalizing constant.
        target : Target, optional
            Target providing the coordinate order for PyTree positions.

        Returns
        -------
        log_density : callable
            Unnormalized log density that agrees with the input on the domain.
    """
    if not math.isfinite(strength) or strength < 0:
        raise ValueError("Penalty strength must be finite and nonnegative.")

    norms = jnp.linalg.norm(domain.A, axis=1)

    def evaluate(position):
        flat = jnp.asarray(position) if target is None else (
            target.codec.pack(position))
        violations = jax.nn.relu(-domain.slacks(flat))
        violations /= norms.astype(violations.dtype)
        penalty = (strength / 2) * (violations @ violations)
        return log_density(position) - penalty

    return evaluate


def feasible_trace(draws, domain, target=None):
    """ Extract each chain's in-domain iterations from a larger target.

        If the extension agrees with the hard target up to a constant
        factor on the domain, the trace has the desired conditional
        stationary law under the usual recurrence assumptions. Retain
        repeated states, including repetitions on rejection. This
        postprocessing runs outside JIT because lengths can differ.

        Parameters
        ----------
        draws : (chain, draw, d) jax.Array or PyTree
            Equally weighted draws from a kernel preserving the extension.
            Each PyTree leaf has leading chain and draw dimensions.
        domain : Polytope
            Feasible set in flat coordinates.
        target : Target, optional
            Target providing the coordinate order for PyTree draws.

        Returns
        -------
        trace : FeasibleTrace
            Tuple of retained draws by chain, number of retained draws per
            chain, and their fractions of all iterations.
    """
    if target is None:
        draws = flat = jnp.asarray(draws)
    else:
        draws = jax.tree.map(jnp.asarray, draws)
        flat = jax.vmap(jax.vmap(target.codec.pack))(draws)

    if flat.ndim != 3 or flat.shape[-1] != domain.dimension:
        raise ValueError("Draws must have shape (chain, draw, dimension).")
    if not all(flat.shape[:2]):
        raise ValueError("At least one chain and one draw are required.")

    inside = jax.vmap(jax.vmap(domain.contains))(flat)
    counts = jnp.sum(inside, axis=1)
    retained = []
    for chain, mask in enumerate(inside):
        indices = jnp.nonzero(mask)[0]
        retained.append(jax.tree.map(lambda x: x[chain, indices], draws))

    return FeasibleTrace(tuple(retained), counts, counts / flat.shape[1])
