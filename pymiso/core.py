"""Shared target, sampler state, and parameter coordinates."""

from collections import namedtuple

import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree


KernelState = namedtuple("KernelState",
                         "position log_density gradient momentum",
                         defaults=(None, None))
KernelInfo = namedtuple(
    "KernelInfo",
    "accepted acceptance_probability gradient_evaluations divergent stage "
    "weight n_steps reflections outside step_size",
    defaults=(True, 1.0, 0, False, 0, 1.0, 0, 0, False, 0.0),
)


class PositionCodec:
    """Pack a parameter PyTree into fixed Euclidean coordinates.

        `coordinates` gives `(path, slice, shape)` for each leaf. Use these
        slices to align polytope constraints and dense metrics with the model.
    """

    def __init__(self, example):
        example = jax.tree.map(jnp.asarray, example)
        entries, self.structure = jax.tree.flatten_with_path(example)

        if not entries or any(leaf.size == 0 for _, leaf in entries):
            raise ValueError("Positions must have nonempty parameter leaves.")

        dtype = jnp.result_type(*(leaf.dtype for _, leaf in entries), 0.0)
        if not jnp.issubdtype(dtype, jnp.floating):
            raise ValueError("Positions must contain real parameters.")

        example = jax.tree.map(lambda x: jnp.asarray(x, dtype=dtype), example)
        self.initial, self.unpack = ravel_pytree(example)
        self.dtype = self.initial.dtype

        coordinates = []
        offset = 0
        for path, leaf in entries:
            coordinates.append((jax.tree_util.keystr(path),
                                slice(offset, offset + leaf.size), leaf.shape))
            offset += leaf.size

        self.coordinates = tuple(coordinates)
        self.size = offset

    def pack(self, position):
        """Pack one position with the reference structure into a JAX vector."""
        leaves, structure = jax.tree.flatten(position)
        shapes = tuple(jnp.shape(x) for x in leaves)
        expected = tuple(shape for _, _, shape in self.coordinates)
        if structure != self.structure or shapes != expected:
            raise ValueError("Position structure and leaf shapes must match.")

        return jnp.concatenate([jnp.ravel(jnp.asarray(x, dtype=self.dtype))
                                for x in leaves])

    def unpack_draws(self, positions):
        """Restore parameter leaves after any leading batch dimensions."""
        positions = jnp.asarray(positions)
        if positions.ndim == 0 or positions.shape[-1] != self.size:
            raise ValueError("Positions have the wrong flat dimension.")

        batch_shape = positions.shape[:-1]
        leaves = jax.vmap(self.unpack)(positions.reshape(-1, self.size))
        return jax.tree.map(lambda x: x.reshape(batch_shape + x.shape[1:]),
                            leaves)


class Target:
    """An unnormalized JAX log density bound to a parameter structure.

        Parameters
        ----------
        log_density : callable
            Maps a parameter PyTree to a scalar log density.
        initial_position : PyTree
            Parameters with the shapes expected by `log_density`.
        value_and_grad : callable, optional
            Maps the same PyTree to a scalar and a matching gradient PyTree.
            JAX automatic differentiation supplies the gradient by default.
    """

    def __init__(self, log_density, initial_position, value_and_grad=None):
        self.log_density = log_density
        self.codec = PositionCodec(initial_position)
        self.value_and_grad = value_and_grad
        self._automatic_gradient = jax.value_and_grad(self.flat_log_density)

    def flat_log_density(self, position):
        return self.log_density(self.codec.unpack(position))

    def flat_value_and_grad(self, position):
        if self.value_and_grad is None:
            return self._automatic_gradient(position)

        value, gradient = self.value_and_grad(self.codec.unpack(position))
        return value, self.codec.pack(gradient)


def target_functions(target):
    if isinstance(target, Target):
        return target.flat_log_density, target.flat_value_and_grad

    return target, jax.value_and_grad(target)


def metropolis(key, log_ratio):
    """Draw a Metropolis decision and return its acceptance probability."""
    log_ratio = jnp.asarray(log_ratio, dtype=jnp.result_type(log_ratio, 0.0))
    log_ratio = jnp.minimum(log_ratio, 0)
    log_ratio = jnp.where(jnp.isnan(log_ratio), -jnp.inf, log_ratio)
    uniform = jax.random.uniform(key, dtype=log_ratio.dtype)
    return jnp.log(uniform) < log_ratio, jnp.exp(log_ratio)
