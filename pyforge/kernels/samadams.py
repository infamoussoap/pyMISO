"""SamAdams time-rescaled kinetic Langevin sampling."""

from collections import namedtuple
from math import isfinite

import jax.numpy as jnp

from ..core import KernelInfo, target_functions
from ..integrators import baoab, sample_momentum


SamAdamsState = namedtuple("SamAdamsState",
                          "position log_density gradient momentum monitor")


class SamAdams:
    """ Sample with bounded adaptive timesteps using the ZBAOABZ splitting.

        The kernel returns the clock weight for each observation. The weighted
        estimator corrects the time change of the continuous process. Numerical
        integration introduces discretization error.

        References
        ----------
        Leimkuhler, Lohmann, and Whalley, A Langevin Sampling Algorithm
        Inspired by the Adam Optimizer. https://doi.org/10.1145/3806203
    """

    preserves_target = False
    weighted = True

    def __init__(self, target, step_size=0.01, friction=1.0, relaxation=1.0,
                 clock_bounds=(0.1, 10.0), inverse_mass=None):
        lower, upper = clock_bounds
        if not all(isfinite(x) and x > 0 for x in
                   (step_size, friction, relaxation, lower, upper)):
            raise ValueError("SamAdams scales must be finite and positive.")

        if lower > upper:
            raise ValueError("Clock bounds must be ordered.")

        self.target = target
        _, self.value_and_grad = target_functions(target)
        self.step_size = step_size
        self.friction = friction
        self.relaxation = relaxation
        self.clock_bounds = (lower, upper)
        self.inverse_mass = inverse_mass

    def init(self, position, key=None):
        position = jnp.asarray(position)
        density, gradient = self.value_and_grad(position)
        momentum = jnp.zeros_like(position) if key is None else (
            sample_momentum(key, position, self.inverse_mass)
        )
        monitor = jnp.vdot(gradient, gradient) / self.relaxation
        return SamAdamsState(position, density, gradient, momentum, monitor)

    def _clock(self, monitor):
        lower, upper = self.clock_bounds
        root = jnp.sqrt(monitor)
        return lower + lower * (upper - lower) / (root + lower)

    def _advance_monitor(self, monitor, gradient):
        decay = -jnp.expm1(-0.5 * self.relaxation * self.step_size)
        local = jnp.vdot(gradient, gradient) / self.relaxation
        return monitor + decay * (local - monitor)

    def step(self, key, state):
        monitor = self._advance_monitor(state.monitor, state.gradient)
        step_size = self.step_size * self._clock(monitor)
        position, momentum, density, gradient = baoab(
            key, state.position, state.momentum, state.gradient, step_size,
            self.friction, self.inverse_mass, self.value_and_grad,
        )

        monitor = self._advance_monitor(monitor, gradient)
        state = SamAdamsState(position, density, gradient, momentum, monitor)
        divergent = ~(jnp.isfinite(density) & jnp.all(jnp.isfinite(momentum)))
        info = KernelInfo(gradient_evaluations=1, divergent=divergent,
                          weight=self._clock(monitor), n_steps=1,
                          step_size=step_size)
        return state, info
