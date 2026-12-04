"""Gradient-based reference kernels on flat JAX arrays."""

from collections import namedtuple
from copy import copy

import jax.numpy as jnp
import numpy as np
from jax import lax, random
from jax.scipy.linalg import solve_triangular

from pyforge.core import KernelInfo, KernelState, metropolis, target_functions
from pyforge.integrators import baoab, leapfrog, velocity


def _position_array(position):
    position = jnp.asarray(position)
    if position.ndim != 1 or position.size == 0:
        raise ValueError("position must be a nonempty one-dimensional array")
    if jnp.issubdtype(position.dtype, jnp.complexfloating):
        raise ValueError("position must contain real values")
    if not jnp.issubdtype(position.dtype, jnp.floating):
        position = position.astype(jnp.result_type(float))
    return position


def _positive(value, name):
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return value


def _positive_int(value, name):
    count = int(value)
    if count < 1 or count != value:
        raise ValueError(f"{name} must be a positive integer")
    return count


def _metric_factor(metric):
    metric = np.asarray(1.0 if metric is None else metric)
    if np.iscomplexobj(metric):
        raise ValueError("the metric must be real")
    metric = metric.astype(float)
    if not np.all(np.isfinite(metric)):
        raise ValueError("the metric must be finite")

    if metric.ndim <= 1:
        if metric.size == 0 or np.any(metric <= 0):
            raise ValueError("the metric must be positive definite")
        factor = np.sqrt(metric)
    else:
        if (metric.ndim != 2 or metric.shape[0] != metric.shape[1]
                or not np.allclose(metric, metric.T)):
            raise ValueError("the metric must be a symmetric square matrix")
        metric = (metric + metric.T) / 2
        try:
            factor = np.linalg.cholesky(metric)
        except np.linalg.LinAlgError as error:
            raise ValueError("the metric must be positive definite") from error

    return jnp.asarray(metric), jnp.asarray(factor)


def _select(accepted, proposal, current):
    return lax.cond(accepted, lambda: proposal, lambda: current)


def _valid(state):
    valid = jnp.isfinite(state.log_density)
    valid &= jnp.isfinite(state.position).all()
    if state.gradient is not None:
        valid &= jnp.isfinite(state.gradient).all()
    if state.momentum is not None:
        valid &= jnp.isfinite(state.momentum).all()
    return valid


class _Kernel:
    preserves_target = True

    def __init__(self, target, step_size, metric):
        self.target = target
        self.log_density, self.value_and_grad = target_functions(self.target)
        self.step_size = _positive(step_size, "step_size")
        self.metric, self._factor = _metric_factor(metric)

    def with_parameters(self, step_size, metric=None):
        """ Return a kernel with a new step size and optional metric."""
        kernel = copy(self)
        kernel.step_size = _positive(step_size, "step_size")
        if metric is not None:
            kernel.metric, kernel._factor = _metric_factor(metric)
        return kernel

    def _with_diagonal(self, metric):
        """ Apply a positive diagonal metric computed inside a JAX trace."""
        kernel = copy(self)
        kernel.metric = metric
        kernel._factor = jnp.sqrt(metric)
        return kernel

    def _position(self, position):
        position = _position_array(position)
        if self.metric.ndim and self.metric.shape[0] != position.size:
            raise ValueError("position and metric dimensions must match")
        return position

    def init(self, position, key=None):
        """ Initialize a chain at a position of shape (d,)."""
        position = self._position(position)
        log_density, gradient = self.value_and_grad(position)
        return KernelState(position, log_density, gradient)

    def _normal(self, key, position):
        return random.normal(key, position.shape, dtype=position.dtype)

    def _scaled_normal(self, key, position):
        noise = self._normal(key, position)
        return velocity(noise, self._factor.astype(position.dtype))

    def _whiten(self, value):
        factor = self._factor.astype(value.dtype)
        if factor.ndim == 2:
            return solve_triangular(factor, value, lower=True)
        return value / factor


class MALA(_Kernel):
    """ Metropolis-adjusted overdamped Langevin sampling.

        The proposal has mean x + h C grad(log density)(x) and covariance
        2 h C. The preconditioner C can be a positive scalar, an array of
        diagonal entries with shape (d,), or an SPD array of shape (d, d).
    """

    target_accept = 0.574

    def __init__(self, target, step_size=0.1, preconditioner=None):
        super().__init__(target, step_size, preconditioner)

    @property
    def preconditioner(self):
        return self.metric

    def _mean(self, state):
        metric = self.metric.astype(state.position.dtype)
        return (state.position
                + self.step_size * velocity(state.gradient, metric))

    def _propose(self, key, state):
        noise = self._scaled_normal(key, state.position)
        position = self._mean(state) + jnp.sqrt(2 * self.step_size) * noise
        log_density, gradient = self.value_and_grad(position)
        return KernelState(position, log_density, gradient)

    def step(self, key, state):
        """ Advance the chain by one Metropolis-adjusted Langevin step."""
        proposal_key, acceptance_key = random.split(key)
        proposal = self._propose(proposal_key, state)

        forward = self._whiten(proposal.position - self._mean(state))
        backward = self._whiten(state.position - self._mean(proposal))
        correction = (forward @ forward - backward @ backward)
        correction /= 4 * self.step_size
        log_ratio = proposal.log_density - state.log_density + correction

        valid = _valid(proposal)
        accepted, probability = metropolis(
            acceptance_key, jnp.where(valid, log_ratio, -jnp.inf))
        info = KernelInfo(accepted, probability, 1, divergent=~valid,
                          n_steps=1, step_size=self.step_size)
        return _select(accepted, proposal, state), info


class ULA(MALA):
    """ Fixed-step unadjusted overdamped Langevin dynamics."""

    preserves_target = False
    supports_warmup = False

    def step(self, key, state):
        proposal = self._propose(key, state)
        valid = _valid(proposal)
        info = KernelInfo(valid, gradient_evaluations=1, divergent=~valid,
                          n_steps=1, step_size=self.step_size)
        return proposal, info


class RandomWalkMetropolis(_Kernel):
    """ Gaussian random-walk Metropolis with optional preconditioning."""

    target_accept = 0.234

    def __init__(self, target, step_size=1.0, preconditioner=None):
        super().__init__(target, step_size, preconditioner)

    @property
    def preconditioner(self):
        return self.metric

    def init(self, position, key=None):
        position = self._position(position)
        return KernelState(position, self.log_density(position))

    def step(self, key, state):
        proposal_key, acceptance_key = random.split(key)
        noise = self._scaled_normal(proposal_key, state.position)
        position = state.position + self.step_size * noise
        proposal = KernelState(position, self.log_density(position))

        valid = _valid(proposal)
        log_ratio = proposal.log_density - state.log_density
        accepted, probability = metropolis(
            acceptance_key, jnp.where(valid, log_ratio, -jnp.inf))
        info = KernelInfo(accepted, probability, n_steps=1,
                          step_size=self.step_size)
        return _select(accepted, proposal, state), info


class ProximalMALA(RandomWalkMetropolis):
    """ Proximal Metropolis-adjusted Langevin sampling.

        Supply prox(x, h) for the proximal map of h times the negative log
        density at x. The proposal is Gaussian with mean prox(x, h) and
        covariance 2 h I. The correction uses the original target density.

        References
        ----------
        Pereyra, Proximal Markov chain Monte Carlo algorithms, 2016.
        https://doi.org/10.1007/s11222-015-9567-4
    """

    target_accept = 0.574

    def __init__(self, target, prox, step_size=0.1):
        super().__init__(target, step_size)
        self.prox = prox

    def with_parameters(self, step_size, metric=None):
        return super().with_parameters(step_size)

    def step(self, key, state):
        proposal_key, acceptance_key = random.split(key)
        h = self.step_size
        center = self.prox(state.position, h)
        position = center + jnp.sqrt(2 * h) * self._normal(
            proposal_key, state.position)
        proposal = KernelState(position, self.log_density(position))

        forward = position - center
        backward = state.position - self.prox(position, h)
        correction = (forward @ forward - backward @ backward) / (4 * h)
        log_ratio = proposal.log_density - state.log_density + correction
        accepted, probability = metropolis(
            acceptance_key, jnp.where(_valid(proposal), log_ratio, -jnp.inf))
        info = KernelInfo(accepted, probability, n_steps=1, step_size=h)
        return _select(accepted, proposal, state), info


class _HamiltonianKernel(_Kernel):
    @property
    def inverse_mass(self):
        return self.metric

    def _momentum(self, key, position):
        noise = self._normal(key, position)
        factor = self._factor.astype(position.dtype)
        if factor.ndim == 2:
            return solve_triangular(factor.T, noise, lower=False)
        return noise / factor

    def _joint(self, state):
        momentum = state.momentum
        metric = self.metric.astype(momentum.dtype)
        kinetic = 0.5 * (momentum @ velocity(momentum, metric))
        return state.log_density - kinetic

    def _leapfrog(self, state, step_size):
        metric = self.metric.astype(state.position.dtype)
        position, momentum, log_density, gradient = leapfrog(
            state.position, state.momentum, state.gradient, step_size, metric,
            self.value_and_grad)
        return KernelState(position, log_density, gradient, momentum)

    def _integrate(self, state, step_size, n_steps):
        return lax.fori_loop(0, n_steps,
                             lambda _, x: self._leapfrog(x, step_size), state)

    def _refresh(self, key, state, duration):
        decay = jnp.exp(-self.friction * duration)
        amplitude = jnp.sqrt(-jnp.expm1(-2 * self.friction * duration))
        noise = self._momentum(key, state.position)
        momentum = decay * state.momentum + amplitude * noise
        return state._replace(momentum=momentum)


class HMC(_HamiltonianKernel):
    """ Fixed-trajectory Hamiltonian Monte Carlo with leapfrog integration.

        The inverse mass can be a positive scalar, a diagonal vector of
        shape (d,), or a symmetric positive-definite matrix of shape (d, d).
        Each transition draws fresh momentum from the mass covariance.
    """

    target_accept = 0.8

    def __init__(self, target, step_size=0.1, n_steps=10, inverse_mass=None,
                 divergence_threshold=1000.0):
        super().__init__(target, step_size, inverse_mass)
        self.n_steps = _positive_int(n_steps, "n_steps")
        self.divergence_threshold = _positive(divergence_threshold,
                                              "divergence_threshold")

    def _proposal(self, key, state):
        start = state._replace(momentum=self._momentum(key, state.position))
        return start, self._integrate(start, self.step_size, self.n_steps)

    def step(self, key, state):
        """ Advance the chain by one fixed-length HMC trajectory."""
        momentum_key, acceptance_key = random.split(key)
        start, proposal = self._proposal(momentum_key, state)
        log_ratio = self._joint(proposal) - self._joint(start)

        valid = _valid(proposal) & jnp.isfinite(log_ratio)
        accepted, probability = metropolis(
            acceptance_key, jnp.where(valid, log_ratio, -jnp.inf))
        info = KernelInfo(accepted, probability, self.n_steps,
                          divergent=~valid | (-log_ratio >
                                              self.divergence_threshold),
                          n_steps=self.n_steps, step_size=self.step_size)
        return _select(accepted, proposal._replace(momentum=None), state), info


class UnadjustedHMC(HMC):
    """ Hamiltonian Monte Carlo with a fixed leapfrog trajectory."""

    preserves_target = False
    supports_warmup = False

    def step(self, key, state):
        start, proposal = self._proposal(key, state)
        log_ratio = self._joint(proposal) - self._joint(start)

        valid = _valid(proposal) & jnp.isfinite(log_ratio)
        info = KernelInfo(valid, gradient_evaluations=self.n_steps,
                          divergent=~valid | (-log_ratio >
                                              self.divergence_threshold),
                          n_steps=self.n_steps, step_size=self.step_size)
        return proposal._replace(momentum=None), info


class MAKLA(_HamiltonianKernel):
    """ Metropolis-adjusted kinetic Langevin with persistent momentum.

        The default BCSS-2 integrator places a two-stage palindromic
        Hamiltonian step between two Ornstein–Uhlenbeck half steps. Choose
        integrator="verlet" for an ordinary leapfrog Hamiltonian step.
        The correction uses the Hamiltonian change in the central step.

        References
        ----------
        Chok et al., Divide, Interact, Sample: The Two-System Paradigm.
        https://arxiv.org/abs/2509.09162
    """

    target_accept = 0.95

    def __init__(self, target, step_size=0.1, friction=1.0, inverse_mass=None,
                 integrator="bcss2"):
        super().__init__(target, step_size, inverse_mass)
        self.friction = _positive(friction, "friction")
        if integrator not in ("bcss2", "verlet"):
            raise ValueError("integrator must be 'bcss2' or 'verlet'")
        self.integrator = integrator

    def init(self, position, key=None):
        state = super().init(position)
        if key is None:
            return state._replace(momentum=jnp.zeros_like(state.position))
        return state._replace(momentum=self._momentum(key, state.position))

    def _bcss2(self, state):
        h = self.step_size
        b = (3 - np.sqrt(3)) / 6
        metric = self.metric.astype(state.position.dtype)

        momentum = state.momentum + b * h * state.gradient
        position = state.position + h / 2 * velocity(momentum, metric)
        _, gradient = self.value_and_grad(position)

        momentum = momentum + (1 - 2 * b) * h * gradient
        position = position + h / 2 * velocity(momentum, metric)
        log_density, gradient = self.value_and_grad(position)
        momentum = momentum + b * h * gradient
        return KernelState(position, log_density, gradient, momentum)

    def _central_step(self, state):
        if self.integrator == "verlet":
            return self._leapfrog(state, self.step_size), 1
        return self._bcss2(state), 2

    def step(self, key, state):
        """ Advance the persistent-momentum chain by one corrected step."""
        before_key, after_key, acceptance_key = random.split(key, 3)
        start = self._refresh(before_key, state, self.step_size / 2)
        central, evaluations = self._central_step(start)
        proposal = self._refresh(after_key, central, self.step_size / 2)
        log_ratio = self._joint(central) - self._joint(start)

        valid = _valid(proposal) & jnp.isfinite(log_ratio)
        accepted, probability = metropolis(
            acceptance_key, jnp.where(valid, log_ratio, -jnp.inf))
        rejected = state._replace(momentum=-state.momentum)
        info = KernelInfo(accepted, probability, evaluations, divergent=~valid,
                          n_steps=1, step_size=self.step_size)
        return _select(accepted, proposal, rejected), info


class UnadjustedKineticLangevin(MAKLA):
    """ Unadjusted underdamped Langevin using BAOAB or an OU sandwich."""

    preserves_target = False
    supports_warmup = False

    def __init__(self, target, step_size=0.1, friction=1.0, inverse_mass=None,
                 integrator="baoab"):
        setup_integrator = "verlet" if integrator == "baoab" else integrator
        super().__init__(target, step_size, friction, inverse_mass,
                         setup_integrator)
        self.integrator = integrator

    def step(self, key, state):
        if self.integrator == "baoab":
            metric = self.metric.astype(state.position.dtype)
            position, momentum, log_density, gradient = baoab(
                key, state.position, state.momentum, state.gradient,
                self.step_size, self.friction, metric, self.value_and_grad)
            proposal = KernelState(position, log_density, gradient, momentum)
            evaluations = 1
        else:
            before_key, after_key = random.split(key)
            start = self._refresh(before_key, state, self.step_size / 2)
            central, evaluations = self._central_step(start)
            proposal = self._refresh(after_key, central, self.step_size / 2)

        valid = _valid(proposal)
        info = KernelInfo(valid, gradient_evaluations=evaluations,
                          divergent=~valid, n_steps=1,
                          step_size=self.step_size)
        return proposal, info


_Subtree = namedtuple("_Subtree", "end candidate positions momenta "
                      "valid_count n_steps running divergent accept_sum")
_Trajectory = namedtuple("_Trajectory", "left right candidate valid_count "
                         "depth running divergent accept_sum n_steps")


class NUTS(_HamiltonianKernel):
    """ Slice-based No-U-Turn Sampler with binary trajectory doubling.

        A depth bound caps the number of leapfrog steps at 2**max_depth - 1
        per transition. The trajectory length is selected dynamically.

        References
        ----------
        Hoffman and Gelman, The No-U-Turn Sampler, JMLR, 2014.
        https://jmlr.org/papers/v15/hoffman14a.html
    """

    target_accept = 0.8

    def __init__(self, target, step_size=0.1, max_depth=8, inverse_mass=None,
                 divergence_threshold=1000.0):
        super().__init__(target, step_size, inverse_mass)
        self.max_depth = _positive_int(max_depth, "max_depth")
        if self.max_depth > 30:
            raise ValueError("max_depth must be at most 30")
        self.divergence_threshold = _positive(divergence_threshold,
                                              "divergence_threshold")

    def _is_turning(self, delta, left_momentum, right_momentum):
        metric = self.metric.astype(delta.dtype)
        left_velocity = velocity(left_momentum, metric)
        right_velocity = velocity(right_momentum, metric)
        return (delta @ left_velocity < 0) | (delta @ right_velocity < 0)

    def _merge_subtrees(self, tree, leaf, direction):
        # Binary carries identify each complete subtree ending at this leaf.
        def need_merge(carry):
            level, index, _, turning = carry
            return ((index & 1) == 1) & ~turning

        def merge(carry):
            level, index, _, _ = carry
            left = tree.positions[level]
            left_momentum = tree.momenta[level]
            delta = direction * (leaf.position - left)
            turning = self._is_turning(delta, left_momentum, leaf.momentum)
            return level + 1, index >> 1, level, turning

        position = leaf.position
        momentum = leaf.momentum
        level, _, previous, turning = lax.while_loop(
            need_merge, merge, (0, tree.n_steps, -1, False))
        position = jnp.where(previous < 0, position, tree.positions[previous])
        momentum = jnp.where(previous < 0, momentum, tree.momenta[previous])
        return (tree.positions.at[level].set(position),
                tree.momenta.at[level].set(momentum), turning)

    def _build_subtree(self, key, start, direction, depth, log_slice, joint):
        shape = (self.max_depth, start.position.size)
        positions = jnp.zeros(shape, dtype=start.position.dtype)
        momenta = jnp.zeros_like(positions)
        initial = _Subtree(start, start, positions, momenta, 0, 0, True,
                           False, jnp.zeros_like(joint))

        def running(tree):
            return tree.running & (tree.n_steps < (1 << depth))

        def extend(tree):
            leaf = self._leapfrog(tree.end, direction * self.step_size)
            leaf_joint = self._joint(leaf)
            finite = _valid(leaf) & jnp.isfinite(leaf_joint)
            divergent = ~finite | (leaf_joint + self.divergence_threshold
                                    <= log_slice)

            valid = finite & (log_slice <= leaf_joint)
            count = tree.valid_count + valid.astype(tree.valid_count.dtype)
            probability = valid / jnp.maximum(1, count)
            draw = random.uniform(random.fold_in(key, tree.n_steps))
            candidate = _select(draw < probability, leaf, tree.candidate)

            positions, momenta, turning = self._merge_subtrees(
                tree, leaf, direction)
            accept_prob = jnp.exp(jnp.minimum(0, leaf_joint - joint))
            accept_sum = tree.accept_sum + jnp.where(finite, accept_prob, 0)
            return _Subtree(leaf, candidate, positions, momenta, count,
                            tree.n_steps + 1, ~divergent & ~turning,
                            divergent, accept_sum)

        return lax.while_loop(running, extend, initial)

    def step(self, key, state):
        """ Draw a new state by symmetrically growing a leapfrog trajectory."""
        momentum_key, slice_key, tree_key = random.split(key, 3)
        start = state._replace(momentum=self._momentum(momentum_key,
                                                       state.position))
        joint = self._joint(start)
        log_slice = joint - random.exponential(slice_key, dtype=joint.dtype)
        initial = _Trajectory(start, start, start, 1, 0, True, False,
                              jnp.zeros_like(joint), 0)

        def running(tree):
            return tree.running & (tree.depth < self.max_depth)

        def extend(tree):
            keys = random.split(random.fold_in(tree_key, tree.depth), 3)
            forward = random.bernoulli(keys[0])
            endpoint = _select(forward, tree.right, tree.left)
            direction = jnp.where(forward, 1, -1)
            subtree = self._build_subtree(keys[1], endpoint, direction,
                                          tree.depth, log_slice, joint)

            ratio = subtree.valid_count / tree.valid_count
            probability = jnp.minimum(1, ratio)
            move = subtree.running & (random.uniform(keys[2]) < probability)
            candidate = _select(move, subtree.candidate, tree.candidate)
            left = _select(forward, tree.left, subtree.end)
            right = _select(forward, subtree.end, tree.right)
            turning = self._is_turning(right.position - left.position,
                                       left.momentum, right.momentum)
            return _Trajectory(
                left, right, candidate, tree.valid_count + subtree.valid_count,
                tree.depth + 1, subtree.running & ~turning,
                tree.divergent | subtree.divergent,
                tree.accept_sum + subtree.accept_sum,
                tree.n_steps + subtree.n_steps)

        trajectory = lax.while_loop(running, extend, initial)
        proposal = trajectory.candidate._replace(momentum=None)
        moved = jnp.any(proposal.position != state.position)
        probability = trajectory.accept_sum / trajectory.n_steps
        info = KernelInfo(moved, probability, trajectory.n_steps,
                          divergent=trajectory.divergent,
                          n_steps=trajectory.n_steps, step_size=self.step_size)
        return proposal, info
