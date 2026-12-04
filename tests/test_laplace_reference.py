"""Checks for the Gaussian-reference split and exact endpoint acceptance."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import random

from pyforge.core import Target
from pyforge.kernels.laplace_reference import (
    GaussianReference, LaplaceReferenceHMC,
)
from pyforge.sampling import sample


def test_matching_dense_gaussian_is_integrated_exactly():
    center = jnp.array([0.4, -0.3])
    factor = jnp.array([[2.0, 0.0], [-0.7, 1.2]])
    reference = GaussianReference(center, factor)

    def log_density(position):
        delta = position - center
        return -0.5 * delta @ (factor @ factor.T) @ delta

    step_size = np.pi / 10
    kernel = LaplaceReferenceHMC(log_density, reference, step_size=step_size,
                                 n_steps=5)
    position = jnp.array([0.15, 0.7])
    whitened = factor.T @ (position - center)
    momentum = jnp.array([0.9, -0.2])

    np.testing.assert_allclose(reference.whiten(position), whitened, atol=1e-6)
    np.testing.assert_allclose(reference.unwhiten(whitened), position,
                               atol=1e-6)
    new_w, new_p = jax.jit(kernel._integrate)(whitened, momentum, step_size)
    np.testing.assert_allclose(new_w, momentum, atol=1e-6)
    np.testing.assert_allclose(new_p, -whitened, atol=1e-6)

    state = kernel.init(position)
    keys = random.split(random.key(55), 32)
    transition = jax.jit(jax.vmap(kernel.step, in_axes=(0, None)))
    proposals, info = transition(keys, state)

    np.testing.assert_allclose(info.acceptance_probability, 1.0, atol=1e-5)
    assert np.asarray(info.accepted).all()
    np.testing.assert_array_equal(info.gradient_evaluations, 6)
    np.testing.assert_allclose(proposals.log_density,
                               jax.vmap(log_density)(proposals.position),
                               atol=1e-6)


def test_split_with_a_continuation_force_is_reversible():
    reference = GaussianReference(jnp.array([-0.2, 0.3]),
                                  jnp.array([1.2, 0.9]))

    def continuation(position):
        x, y = position
        return jnp.array([-0.2 * x ** 3 + 0.25 * y, -0.8 * y - 0.45 * x])

    kernel = LaplaceReferenceHMC(lambda x: -0.5 * x @ x, reference,
                                 step_size=0.25, n_steps=7,
                                 proposal_force=continuation)
    flow = jax.jit(kernel._integrate)
    position, momentum = jnp.array([0.6, -0.3]), jnp.array([0.1, 0.8])

    proposed = flow(position, momentum, kernel.step_size)
    recovered = flow(proposed[0], -proposed[1], kernel.step_size)

    np.testing.assert_allclose(recovered[0], position, atol=2e-6)
    np.testing.assert_allclose(recovered[1], -momentum, atol=2e-6)


@pytest.mark.parametrize("explicit_force", [True, False])
def test_hard_support_checks_the_exact_endpoint(explicit_force):
    reference = GaussianReference(jnp.zeros(1), jnp.ones(1))
    bound = 0.25

    def log_density(x):
        return jnp.where(jnp.abs(x[0]) <= bound, 0.0, -jnp.inf)

    initial = jnp.array([0.1])
    if explicit_force:
        target, force = log_density, lambda x: -x
    else:
        target = Target(log_density, initial, lambda x: (-0.5 * x @ x, -x))
        force = None

    step_size = np.pi / 8
    quarter = LaplaceReferenceHMC(target, reference, step_size=step_size,
                                  n_steps=4, proposal_force=force)
    half = LaplaceReferenceHMC(target, reference, step_size=step_size,
                               n_steps=8, proposal_force=force)
    state = quarter.init(initial)
    keys = random.split(random.key(49), 128)

    transition = jax.jit(jax.vmap(quarter.step, in_axes=(0, None)))
    next_states, info = transition(keys, state)
    outside = np.asarray(info.outside)

    assert outside.any()
    assert np.asarray(info.accepted).any()
    assert not np.asarray(info.accepted)[outside].any()
    np.testing.assert_array_equal(info.acceptance_probability[outside], 0)
    np.testing.assert_allclose(next_states.position[outside],
                               np.broadcast_to(initial, (outside.sum(), 1)))
    assert np.all(np.abs(next_states.position) <= bound)

    transition = jax.jit(jax.vmap(half.step, in_axes=(0, None)))
    next_states, info = transition(keys, state)

    assert np.asarray(info.accepted)[outside].all()
    np.testing.assert_allclose(next_states.position[outside],
                               np.broadcast_to(-initial, (outside.sum(), 1)),
                               atol=1e-6)


def test_laplace_reference_floors_curvature_at_the_supplied_center():
    center = jnp.array([0.4, -0.3])

    def log_density(position):
        x, y = position - center
        return -x ** 2 + 0.25 * y ** 2 - 0.5 * y ** 4

    reference = GaussianReference.from_target(log_density, center,
                                              eigenvalue_floor=0.2)
    transformed = jax.vmap(reference.whiten)(center + jnp.eye(2))

    np.testing.assert_allclose(transformed, np.diag(np.sqrt([2.0, 0.2])),
                               atol=1e-6)


def test_pytree_continuation_force_uses_the_target_structure():
    position = {"location": jnp.array([0.2, -0.1]), "shape": jnp.array(0.3)}

    def log_density(block):
        location, shape = block["location"], block["shape"]
        return -0.5 * (location @ location + shape ** 2)

    def proposal_force(block):
        return {"location": -block["location"], "shape": -block["shape"]}

    target = Target(log_density, position)
    reference = GaussianReference(jnp.zeros(3), jnp.ones(3))
    kernel = LaplaceReferenceHMC(target, reference,
                                 proposal_force=proposal_force)
    result = sample(kernel, random.key(51), position, 10, num_chains=2)

    assert result.draws["location"].shape == (2, 10, 2)
    assert result.draws["shape"].shape == (2, 10)
    np.testing.assert_allclose(result.info.acceptance_probability, 1.0,
                               atol=1e-5)
