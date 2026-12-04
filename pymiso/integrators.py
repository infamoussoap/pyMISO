"""JAX integration steps shared by the sampling kernels."""

import jax
import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular


def velocity(momentum, inverse_mass):
    if inverse_mass is None:
        return momentum

    inverse_mass = jnp.asarray(inverse_mass)
    if inverse_mass.ndim == 2:
        return inverse_mass @ momentum

    return inverse_mass * momentum


def sample_momentum(key, position, inverse_mass):
    noise = jax.random.normal(key, position.shape, dtype=position.dtype)
    if inverse_mass is None:
        return noise

    inverse_mass = jnp.asarray(inverse_mass, dtype=position.dtype)
    if inverse_mass.ndim == 2:
        factor = jnp.linalg.cholesky(inverse_mass)
        return solve_triangular(factor.T, noise, lower=False)

    return noise / jnp.sqrt(inverse_mass)


def leapfrog(position, momentum, gradient, step_size, inverse_mass,
             value_and_grad):
    momentum = momentum + 0.5 * step_size * gradient
    position = position + step_size * velocity(momentum, inverse_mass)
    log_density, gradient = value_and_grad(position)
    momentum = momentum + 0.5 * step_size * gradient
    return position, momentum, log_density, gradient


def baoab(key, position, momentum, gradient, step_size, friction,
          inverse_mass, value_and_grad):
    half_step = 0.5 * step_size
    momentum = momentum + half_step * gradient
    position = position + half_step * velocity(momentum, inverse_mass)

    damping = friction * step_size
    noise = sample_momentum(key, position, inverse_mass)
    momentum = jnp.exp(-damping) * momentum + jnp.sqrt(
        -jnp.expm1(-2 * damping)
    ) * noise

    position = position + half_step * velocity(momentum, inverse_mass)
    log_density, gradient = value_and_grad(position)
    momentum = momentum + half_step * gradient
    return position, momentum, log_density, gradient
