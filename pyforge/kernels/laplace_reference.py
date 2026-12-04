"""Gaussian-reference split Hamiltonian Monte Carlo."""

import jax
import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular

from ..core import (
    KernelInfo, KernelState, Target, metropolis, target_functions,
)
from .standard import _positive, _positive_int


class GaussianReference:
    """ Gaussian reference with precision factored as ``L @ L.T``.

        Parameters
        ----------
        center : (d,) jax.Array
            Position at the reference mean in packed parameter coordinates.
        precision_cholesky : (d,) or (d, d) jax.Array
            Positive diagonal or lower-triangular Cholesky factor of the
            precision matrix.
    """

    def __init__(self, center, precision_cholesky):
        center, factor = jnp.asarray(center), jnp.asarray(precision_cholesky)
        dtype = jnp.result_type(center, factor, 0.0)
        if not jnp.issubdtype(dtype, jnp.floating):
            raise ValueError("Gaussian reference parameters must be real.")

        if center.ndim != 1 or center.size == 0:
            raise ValueError("The reference center must be a nonempty vector.")

        d = center.size
        if factor.shape not in ((d,), (d, d)):
            raise ValueError("The precision factor must match the center.")

        diagonal = factor if factor.ndim == 1 else jnp.diag(factor)
        valid = (jnp.all(jnp.isfinite(center)) & jnp.all(jnp.isfinite(factor))
                 & jnp.all(diagonal > 0))
        if factor.ndim == 2:
            valid &= jnp.all(factor == jnp.tril(factor))

        if not bool(valid):
            raise ValueError("Use a finite, lower-triangular precision factor "
                             "with a positive diagonal.")

        self.center = center.astype(dtype)
        self.precision_cholesky = factor.astype(dtype)

    @classmethod
    def from_target(cls, target, center, eigenvalue_floor=1e-8):
        """Build a reference from the negative log Hessian at a given center.

            Parameters
            ----------
            target : Target or callable
                Exact log density on a bound PyTree or a flat JAX vector.
            center : (d,) jax.Array or PyTree
                A mode or other representative point with finite density.
            eigenvalue_floor : float
                Minimum eigenvalue of the reference precision.

            Returns
            -------
            GaussianReference
                Reference with a lower-triangular precision factor.
        """
        floor = _positive(eigenvalue_floor, "eigenvalue_floor")
        log_density, _ = target_functions(target)
        if isinstance(target, Target):
            center = target.codec.pack(center)
        else:
            center = jnp.asarray(center)
            center = center.astype(jnp.result_type(center, 0.0))

        if center.ndim != 1 or center.size == 0:
            raise ValueError("The reference center must be a nonempty vector.")

        if not jnp.issubdtype(center.dtype, jnp.floating):
            raise ValueError("The reference center must be real.")

        if not bool(jnp.isfinite(log_density(center))):
            raise ValueError("The reference center must have finite density.")

        hessian = -jax.hessian(log_density)(center)
        if not bool(jnp.all(jnp.isfinite(hessian))):
            raise ValueError("The reference Hessian must be finite.")

        values, vectors = jnp.linalg.eigh(0.5 * (hessian + hessian.T))
        root = jnp.sqrt(jnp.maximum(values, floor))[:, None] * vectors.T

        # QR preserves the Gram matrix without squaring the condition number.
        upper = jnp.linalg.qr(root, mode="r")
        signs = jnp.where(jnp.diag(upper) < 0, -1, 1)
        return cls(center, (signs[:, None] * upper).T)

    def whiten(self, position):
        """Convert physical position ``q`` to ``L.T @ (q - center)``."""
        position = jnp.asarray(position)
        position = position.astype(jnp.result_type(position, 0.0))
        factor = self.precision_cholesky.astype(position.dtype)
        centered = position - self.center.astype(position.dtype)
        if factor.ndim == 1:
            return factor * centered

        return factor.T @ centered

    def unwhiten(self, position):
        """Convert a whitened position back to packed model coordinates."""
        position = jnp.asarray(position)
        position = position.astype(jnp.result_type(position, 0.0))
        factor = self.precision_cholesky.astype(position.dtype)
        if factor.ndim == 1:
            centered = position / factor
        else:
            centered = solve_triangular(factor.T, position, lower=False)

        return self.center.astype(position.dtype) + centered

    def _pullback(self, score):
        factor = self.precision_cholesky.astype(score.dtype)
        if factor.ndim == 1:
            return score / factor

        return solve_triangular(factor, score, lower=True)


class LaplaceReferenceHMC:
    """ Hamiltonian Monte Carlo with exact Gaussian rotations.

        The reference fixes the split between the harmonic and residual
        dynamics. A separate proposal force can extend the trajectory beyond
        the target support. Metropolis acceptance uses the exact density.

        Parameters
        ----------
        target : Target or callable
            Exact unnormalized log density. A callable takes one flat
            position of shape (d,). A Target can bind a PyTree model.
        reference : GaussianReference
            Fixed reference in packed parameter coordinates.
        step_size : float, optional
            Gaussian rotation angle in radians per integration step.
        n_steps : int, optional
            Number of residual-kick and Gaussian-rotation steps.
        angle_jitter : float, optional
            Independent uniform fractional jitter in [0, 1) applied to the
            trajectory step size.
        proposal_force : callable, optional
            Deterministic log-density score in model coordinates with the
            same structure as the input. Defaults to the target's gradient.
        divergence_threshold : float, optional
            Energy increase above which the proposal is marked divergent.

        References
        ----------
        Chok, Bayesian Inference for Spatial Extremes, §3.1 and Appendix B.
        https://arxiv.org/abs/2611.40183
    """

    preserves_target = True
    target_accept = 0.8

    def __init__(self, target, reference, step_size=0.1, n_steps=8,
                 angle_jitter=0.0, proposal_force=None,
                 divergence_threshold=1000.0):
        if not isinstance(reference, GaussianReference):
            raise TypeError("reference must be a GaussianReference.")

        self.target = target
        self.reference = reference
        self.step_size = _positive(step_size, "step_size")
        self.n_steps = _positive_int(n_steps, "n_steps")
        self.angle_jitter = float(angle_jitter)
        self.divergence_threshold = _positive(divergence_threshold,
                                              "divergence_threshold")

        if not 0 <= self.angle_jitter < 1:
            raise ValueError("angle_jitter must be in [0, 1).")

        if proposal_force is not None and not callable(proposal_force):
            raise TypeError("proposal_force must be callable.")

        self.proposal_force = proposal_force
        self.log_density, self.value_and_grad = target_functions(target)

    def with_parameters(self, step_size, metric=None):
        """Change the rotation step size using the supplied reference."""
        return type(self)(self.target, self.reference, step_size, self.n_steps,
                          self.angle_jitter, self.proposal_force,
                          self.divergence_threshold)

    def init(self, position, key=None):
        """Initialize a chain at a flat position of shape ``(d,)``."""
        position = jnp.asarray(position)
        position = position.astype(jnp.result_type(position, 0.0))
        if position.shape != self.reference.center.shape:
            raise ValueError("The position must match the reference center.")

        if not jnp.issubdtype(position.dtype, jnp.floating):
            raise ValueError("The position must be real.")

        density = jnp.asarray(self.log_density(position), dtype=position.dtype)
        return KernelState(position, density)

    def _residual_force(self, position):
        model_position = self.reference.unwhiten(position)
        if self.proposal_force is None:
            _, score = self.value_and_grad(model_position)
        elif isinstance(self.target, Target):
            codec = self.target.codec
            force = self.proposal_force(codec.unpack(model_position))
            score = codec.pack(force)
        else:
            score = self.proposal_force(model_position)

        score = jnp.asarray(score, dtype=position.dtype)
        if score.shape != position.shape:
            raise ValueError("The proposal force must match the position.")

        # Subtracting the Gaussian log density adds w to its residual score.
        return self.reference._pullback(score) + position

    def _integrate(self, position, momentum, step_size):
        cosine, sine = jnp.cos(step_size), jnp.sin(step_size)
        momentum = momentum + 0.5 * step_size * self._residual_force(position)

        def advance(i, pair):
            w, p = pair
            next_w = cosine * w + sine * p
            next_p = cosine * p - sine * w
            kick = jnp.where(i == self.n_steps - 1, 0.5 * step_size, step_size)
            return next_w, next_p + kick * self._residual_force(next_w)

        return jax.lax.fori_loop(0, self.n_steps, advance,
                                 (position, momentum))

    def step(self, key, state):
        """Generate one split trajectory and apply exact-target acceptance.

            Parameters
            ----------
            key : jax.Array
                JAX random key for momentum, angle jitter, and acceptance.
            state : KernelState
                Chain state with flat position and cached exact log density.

            Returns
            -------
            state : KernelState
                Accepted state or the original state after rejection.
            info : KernelInfo
                Acceptance, force evaluations, and endpoint diagnostics.
        """
        momentum_key, angle_key, accept_key = jax.random.split(key, 3)
        dtype = state.position.dtype
        momentum = jax.random.normal(momentum_key, state.position.shape,
                                     dtype=dtype)
        jitter = jax.random.uniform(angle_key, minval=-1, maxval=1,
                                    dtype=dtype)
        step_size = jnp.asarray(self.step_size, dtype=dtype)
        step_size *= 1 + self.angle_jitter * jitter

        position = self.reference.whiten(state.position)
        proposed, next_momentum = self._integrate(position, momentum,
                                                  step_size)
        candidate = self.reference.unwhiten(proposed)
        density = jnp.asarray(self.log_density(candidate), dtype=dtype)
        kinetic_change = (next_momentum @ next_momentum - momentum @ momentum)
        ratio = density - state.log_density - 0.5 * kinetic_change

        valid = (jnp.isfinite(ratio) & jnp.all(jnp.isfinite(candidate))
                 & jnp.all(jnp.isfinite(next_momentum)))
        accepted, probability = metropolis(accept_key,
                                           jnp.where(valid, ratio, -jnp.inf))
        next_position = jnp.where(accepted, candidate, state.position)
        next_density = jnp.where(accepted, density, state.log_density)
        divergent = ~valid | (-ratio > self.divergence_threshold)
        info = KernelInfo(accepted, probability, self.n_steps + 1, divergent,
                          n_steps=self.n_steps, outside=jnp.isneginf(density),
                          step_size=step_size)
        return KernelState(next_position, next_density), info
