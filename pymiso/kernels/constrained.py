"""Metropolis-adjusted and unadjusted samplers for affine domains."""

import math
import operator

import jax
import jax.numpy as jnp
from jax import lax
from jax.scipy.linalg import cho_solve, solve_triangular

from ..core import KernelInfo, KernelState, metropolis, target_functions
from ..integrators import velocity


def _initial_state(position, domain, predicate, value_and_grad):
    position = jnp.asarray(position)
    if position.shape != (domain.dimension,):
        raise ValueError("Position dimension must match the domain.")

    position = position.astype(jnp.result_type(position, 0.0))
    value, gradient = lax.cond(
        predicate(position),
        lambda x: _evaluate(value_and_grad, x),
        lambda x: (jnp.full((), -jnp.inf, dtype=x.dtype), jnp.zeros_like(x)),
        position,
    )
    return KernelState(position, value, gradient)


def _evaluate(value_and_grad, position):
    value, gradient = value_and_grad(position)
    return (jnp.asarray(value, dtype=position.dtype),
            jnp.asarray(gradient, dtype=position.dtype))


def _finite_state(state):
    return (jnp.isfinite(state.log_density)
            & jnp.all(jnp.isfinite(state.gradient)))


def _mass_factor(inverse_mass, dimension):
    inverse_mass = jnp.asarray(1.0 if inverse_mass is None else inverse_mass)
    inverse_mass = inverse_mass.astype(jnp.result_type(inverse_mass, 0.0))
    if inverse_mass.shape not in [(), (dimension,), (dimension, dimension)]:
        raise ValueError("Inverse mass must be a scalar, diagonal, or matrix.")

    if inverse_mass.ndim == 2:
        if not bool(jnp.allclose(inverse_mass, inverse_mass.T)):
            raise ValueError("Inverse mass must be symmetric.")

        inverse_mass = (inverse_mass + inverse_mass.T) / 2
        factor = jnp.linalg.cholesky(inverse_mass)
    else:
        factor = jnp.sqrt(inverse_mass)

    if not bool(jnp.all(jnp.isfinite(factor))) or (
        factor.ndim < 2 and not bool(jnp.all(factor > 0))
    ):
        raise ValueError("Inverse mass must be positive definite.")

    return inverse_mass, factor


class ReflectiveHMC:
    """ Sample densities constrained by affine walls with reflected leapfrog.

        Positions are flat vectors. The inverse mass may be scalar,
        diagonal, or dense. Each leapfrog drift resolves impacts in
        increasing hit-time order.

        References
        ----------
        Afshar and Domke, Reflection, Refraction, and Hamiltonian Monte Carlo,
        NeurIPS, 2015.
    """

    preserves_target = True

    def __init__(self, target, domain, step_size=0.1, n_steps=10,
                 inverse_mass=None, max_reflections=32):
        self.n_steps = operator.index(n_steps)
        self.max_reflections = operator.index(max_reflections)
        if self.n_steps < 1 or self.max_reflections < 0:
            raise ValueError("Need at least one step and a nonnegative cap.")
        if not math.isfinite(step_size) or step_size <= 0:
            raise ValueError("Step size must be finite and positive.")

        self.target, self.domain = target, domain
        self.step_size = step_size
        self.inverse_mass, self.mass_factor = _mass_factor(inverse_mass,
                                                         domain.dimension)
        _, self.value_and_grad = target_functions(target)

    def with_parameters(self, step_size, metric=None):
        inverse_mass = self.inverse_mass if metric is None else metric
        return type(self)(self.target, self.domain, step_size, self.n_steps,
                          inverse_mass, self.max_reflections)

    def init(self, position, key=None):
        return _initial_state(position, self.domain, self.domain.contains,
                              self.value_and_grad)

    def step(self, key, state):
        momentum_key, accept_key = jax.random.split(key)
        normal = jax.random.normal(momentum_key, state.position.shape,
                                   dtype=state.position.dtype)
        inverse_mass = self.inverse_mass.astype(normal.dtype)
        mass_factor = self.mass_factor.astype(normal.dtype)
        if inverse_mass.ndim == 2:
            momentum = solve_triangular(mass_factor.T, normal)
        else:
            momentum = normal / mass_factor

        step_size = jnp.asarray(self.step_size, dtype=normal.dtype)
        initial = (state, momentum, jnp.int32(0), jnp.int32(0),
                   _finite_state(state) & self.domain.contains(state.position))

        def integrate(_, carry):
            def advance(carry):
                current, p, reflections, evaluations, _ = carry
                p += (step_size / 2) * current.gradient
                x, p, hits, valid = self.domain.advance(
                    current.position, p, step_size, inverse_mass,
                    self.max_reflections)

                def finish(_):
                    value, grad = _evaluate(self.value_and_grad, x)
                    proposal = KernelState(x, value, grad)
                    p_next = p + (step_size / 2) * grad
                    finite = (_finite_state(proposal)
                              & jnp.all(jnp.isfinite(p_next)))
                    return (proposal, p_next, reflections + hits,
                            evaluations + 1, finite)

                def reject(_):
                    return (current, p, reflections + hits, evaluations,
                            jnp.bool_(False))

                return lax.cond(valid, finish, reject, operand=None)

            return lax.cond(carry[-1], advance, lambda x: x, carry)

        proposal, final_momentum, reflections, evaluations, valid = (
            lax.fori_loop(0, self.n_steps, integrate, initial))
        start_kinetic = momentum @ velocity(momentum, inverse_mass) / 2
        final_velocity = velocity(final_momentum, inverse_mass)
        end_kinetic = final_momentum @ final_velocity / 2
        ratio = (proposal.log_density - state.log_density
                 + start_kinetic - end_kinetic)

        valid &= jnp.isfinite(ratio)
        accepted, probability = metropolis(
            accept_key, jnp.where(valid, ratio, -jnp.inf))
        next_state = lax.cond(accepted, lambda: proposal, lambda: state)
        info = KernelInfo(accepted=accepted,
                          acceptance_probability=probability,
                          gradient_evaluations=evaluations,
                          divergent=(~valid) | (jnp.abs(ratio) > 1000),
                          n_steps=evaluations, reflections=reflections,
                          step_size=step_size)
        return next_state, info


class DikinLangevin:
    """ Sample a polytope target with Metropolis-adjusted barrier dynamics.

        The Euler proposal uses the inverse barrier Hessian C for its
        covariance, and the drift C grad(log_density) + div(C). The
        Metropolis decision uses both position-dependent proposal densities.

        References
        ----------
        Chok and Petzinna, Constrained Dikin–Langevin diffusion for
        polyhedra, IMA Journal of Applied Mathematics, 2026.
        https://arxiv.org/abs/2510.04582
    """

    preserves_target = True

    def __init__(self, target, domain, step_size=0.1, regularization=1e-6):
        if not math.isfinite(step_size) or step_size <= 0:
            raise ValueError("Step size must be finite and positive.")
        if not math.isfinite(regularization) or regularization < 0:
            raise ValueError("Regularization must be finite and nonnegative.")

        self.target, self.domain = target, domain
        self.step_size, self.regularization = step_size, regularization
        _, self.value_and_grad = target_functions(target)

    def with_parameters(self, step_size, metric=None):
        return type(self)(self.target, self.domain, step_size,
                          self.regularization)

    def init(self, position, key=None):
        return _initial_state(position, self.domain, self.domain.interior,
                              self.value_and_grad)

    def _proposal_terms(self, state, step_size):
        factor, divergence = self.domain.dikin_terms(state.position,
                                                    self.regularization)
        drift = cho_solve((factor, True), state.gradient) + divergence
        return state.position + step_size * drift, factor

    def _log_proposal(self, position, mean, factor, step_size):
        displacement = factor.T @ (position - mean)
        return (jnp.sum(jnp.log(jnp.diag(factor)))
                - (displacement @ displacement) / (4 * step_size))

    def _decide(self, key, current, proposal, mean, factor, step_size):
        reverse_mean, reverse_factor = self._proposal_terms(proposal,
                                                           step_size)
        forward = self._log_proposal(proposal.position, mean, factor,
                                     step_size)
        reverse = self._log_proposal(current.position, reverse_mean,
                                     reverse_factor, step_size)
        ratio = proposal.log_density - current.log_density + reverse - forward
        valid = _finite_state(proposal) & jnp.isfinite(ratio)
        accepted, probability = metropolis(key,
                                           jnp.where(valid, ratio, -jnp.inf))
        return accepted, probability, ~valid

    def step(self, key, state):
        key, noise_key = jax.random.split(key)
        step_size = jnp.asarray(self.step_size, dtype=state.position.dtype)
        valid = _finite_state(state) & self.domain.interior(state.position)
        zero = jnp.zeros_like(step_size)

        def propose(_):
            mean, factor = self._proposal_terms(state, step_size)
            normal = jax.random.normal(noise_key, state.position.shape,
                                       dtype=state.position.dtype)
            noise = solve_triangular(factor.T, normal)
            x = mean + jnp.sqrt(2 * step_size) * noise
            finite = jnp.all(jnp.isfinite(x))
            inside = self.domain.interior(x) & finite

            def decide(_):
                value, grad = _evaluate(self.value_and_grad, x)
                proposal = KernelState(x, value, grad)
                accepted, probability, divergent = self._decide(
                    key, state, proposal, mean, factor, step_size)
                selected = lax.cond(accepted, lambda: proposal, lambda: state)
                return (selected, accepted, probability, jnp.int32(1),
                        divergent)

            def reject(_):
                return state, jnp.bool_(False), zero, jnp.int32(0), ~finite

            return lax.cond(inside, decide, reject, operand=None) + (~inside,)

        def reject_invalid(_):
            outside = ~self.domain.interior(state.position)
            return (state, jnp.bool_(False), zero, jnp.int32(0),
                    jnp.bool_(True), outside)

        next_state, accepted, probability, n_grad, divergent, outside = (
            lax.cond(valid, propose, reject_invalid, operand=None))
        info = KernelInfo(accepted=accepted,
                          acceptance_probability=probability,
                          gradient_evaluations=n_grad, divergent=divergent,
                          n_steps=1, outside=outside, step_size=step_size)
        return next_state, info


class UnadjustedDikinLangevin(DikinLangevin):
    """ Follow a Dikin Euler step with a stay-put rule at the boundary.

        The finite-step invariant law can differ from the target density.
    """

    preserves_target = False

    def _decide(self, key, current, proposal, mean, factor, step_size):
        valid = _finite_state(proposal)
        return valid, valid.astype(step_size.dtype), ~valid
