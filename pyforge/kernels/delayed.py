"""Two-stage delayed rejection for Hamiltonian Monte Carlo."""

import jax.numpy as jnp
from jax import lax, random

from pyforge.core import KernelInfo, metropolis
from pyforge.kernels.standard import HMC, _positive, _positive_int, _valid


def _log_rejection(log_ratio):
    return jnp.log(-jnp.expm1(jnp.minimum(log_ratio, 0)))


def _flip(state):
    return state._replace(momentum=-state.momentum)


class DelayedRejectionHMC(HMC):
    """ Hamiltonian Monte Carlo with a finer fallback trajectory.

        When the first proposal is rejected, a second trajectory uses a
        smaller step size over the same integration time. The acceptance
        correction accounts for first-stage rejections in both directions.

        Parameters
        ----------
        target : callable or Target
            Target log density on a flat JAX vector of shape (d,).
        step_size : float
            First-stage leapfrog step size.
        n_steps : int
            Number of first-stage leapfrog steps.
        reduction_factor : int
            Ratio of the first-stage step size to the second-stage step size.
            The second stage takes this many times more leapfrog steps.
        max_stages : {1, 2}
            Maximum number of proposal attempts per transition.
        inverse_mass : float or jax.Array, optional
            Scalar, diagonal of shape (d,), or an SPD matrix of shape (d,d).
        divergence_threshold : float
            Maximum energy increase before marking a proposal divergent.

        References
        ----------
        Modi, Barnett, Carpenter, Delayed rejection HMC, Bayesian Analysis.
        https://doi.org/10.1214/23-BA1360
    """

    def __init__(self, target, step_size=0.2, n_steps=5, reduction_factor=2,
                 max_stages=2, inverse_mass=None, divergence_threshold=1000.):
        super().__init__(target, step_size, n_steps, inverse_mass,
                         divergence_threshold)
        self.reduction_factor = _positive_int(reduction_factor,
                                              "reduction_factor")
        if self.reduction_factor < 2 or max_stages not in (1, 2):
            raise ValueError("reduction_factor must be at least two and "
                             "max_stages must be one or two")
        self.max_stages = int(max_stages)
        self.fallback_steps = self.n_steps * self.reduction_factor

    def _map(self, state, step_size, n_steps):
        return _flip(self._integrate(state, step_size, n_steps))

    def _log_ratio(self, start, proposal):
        ratio = self._joint(proposal) - self._joint(start)
        valid = _valid(proposal) & jnp.isfinite(ratio)
        return jnp.where(valid, ratio, -jnp.inf)

    def _fallback(self, key, start, first_ratio, first_divergent):
        step_size = self.step_size / self.reduction_factor
        proposal = self._map(start, step_size, self.fallback_steps)
        ratio = self._log_ratio(start, proposal)

        def reverse_path():
            reverse = self._map(proposal, self.step_size, self.n_steps)
            reverse_ratio = self._log_ratio(proposal, reverse)
            correction = _log_rejection(reverse_ratio)
            correction -= _log_rejection(first_ratio)
            return ratio + correction, self.n_steps

        corrected, reverse_steps = lax.cond(
            jnp.isfinite(ratio), reverse_path, lambda: (ratio, 0))
        accepted, probability = metropolis(key, corrected)
        result = lax.cond(accepted, lambda: proposal, lambda: start)

        n_steps = self.n_steps + self.fallback_steps + reverse_steps
        divergent = first_divergent | (-ratio > self.divergence_threshold)
        info = KernelInfo(accepted, probability, n_steps, divergent,
                          stage=jnp.where(accepted, 2, 0), n_steps=n_steps,
                          step_size=step_size)
        return result, info

    def _attempt(self, key, start):
        primary_key, fallback_key = random.split(key)
        proposal = self._map(start, self.step_size, self.n_steps)
        ratio = self._log_ratio(start, proposal)
        accepted, probability = metropolis(primary_key, ratio)
        divergent = -ratio > self.divergence_threshold
        stage = jnp.where(accepted, 1, 0)
        info = KernelInfo(accepted, probability, self.n_steps, divergent,
                          stage=stage, n_steps=self.n_steps,
                          step_size=self.step_size)

        if self.max_stages == 1:
            result = lax.cond(accepted, lambda: proposal, lambda: start)
            return result, info

        return lax.cond(accepted, lambda: (proposal, info),
                        lambda: self._fallback(fallback_key, start, ratio,
                                               divergent))

    def step(self, key, state):
        """ Advance the chain by one delayed-rejection HMC transition."""
        momentum_key, decision_key = random.split(key)
        start = state._replace(momentum=self._momentum(momentum_key,
                                                       state.position))
        result, info = self._attempt(decision_key, start)
        return result._replace(momentum=None), info


class DelayedRejectionGHMC(DelayedRejectionHMC):
    """ Delayed-rejection generalized HMC with partial momentum refresh.

        Each stage uses one leapfrog step. The momentum is reversed after
        exhausting both proposals and otherwise retains its direction.

        References
        ----------
        Turok, Modi, Carpenter, Delayed Rejection Generalized HMC.
        https://arxiv.org/abs/2406.02741
    """

    def __init__(self, target, step_size=0.2, friction=1.0, reduction_factor=2,
                 max_stages=2, inverse_mass=None, divergence_threshold=1000.):
        super().__init__(target, step_size, 1, reduction_factor, max_stages,
                         inverse_mass, divergence_threshold)
        self.friction = _positive(friction, "friction")
        self.fallback_steps = 1

    def init(self, position, key=None):
        state = super().init(position)
        if key is None:
            return state._replace(momentum=jnp.zeros_like(state.position))
        return state._replace(momentum=self._momentum(key, state.position))

    def step(self, key, state):
        """ Advance the persistent-momentum chain by one transition."""
        refresh_key, decision_key = random.split(key)
        start = self._refresh(refresh_key, state, self.step_size)
        result, info = self._attempt(decision_key, start)
        return _flip(result), info
