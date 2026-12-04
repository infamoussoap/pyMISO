"""Compose conditional transitions in a fixed order."""

from collections import namedtuple

import jax
import jax.numpy as jnp

from ..core import KernelInfo, KernelState, Target, target_functions


BlockedInfo = namedtuple("BlockedInfo", KernelInfo._fields + ("blocks",))


class ConditionalBlock:
    """Adapt a conditional sampler into a full-position block move.

        Parameters
        ----------
        kernel_for : callable
            Maps the fixed context to a kernel targeting the corresponding
            conditional distribution. Its `init` and `step` methods use the
            pyFORGE protocol.
        extract : callable
            Maps the full position to the current conditional position.
        replace : callable
            Maps `(full_position, new_block, context)` to the updated full
            position. Use this to convert between centered and noncentered
            coordinates while holding the conditioning variables fixed.
        condition : callable, optional
            Maps the full position to fixed context for the block move. The
            default passes `None` as the context.
    """

    def __init__(self, kernel_for, extract, replace, condition=None):
        self.kernel_for = kernel_for
        self.extract = extract
        self.replace = replace
        self.condition = condition

    def __call__(self, key, position):
        context = None if self.condition is None else self.condition(position)
        kernel = self.kernel_for(context)
        if not getattr(kernel, "preserves_target", True):
            raise ValueError("A conditional kernel must preserve its target.")

        start = self.extract(position)
        target = getattr(kernel, "target", None)
        codec = target.codec if isinstance(target, Target) else None
        flat = start if codec is None else codec.pack(start)

        initialize, transition = jax.random.split(key)
        state = kernel.init(flat, key=initialize)
        state, info = kernel.step(transition, state)
        proposed = state.position
        block = proposed if codec is None else codec.unpack(proposed)

        return self.replace(position, block, context), info


class BlockedKernel:
    """Apply conditional kernels in order with separate acceptance decisions.

        This composes invariant block moves on a shared target, including
        moves using different parameterizations. Every block sees the full
        position resulting from the preceding moves. A candidate with a
        nonfinite full log density or position is rejected.

        Parameters
        ----------
        target : callable or Target
            Scalar full log density. A `Target` passes the parameter PyTree
            to block callbacks. A plain callable uses flat vectors.
        blocks : sequence of callable
            Each block takes `(key, full_position)` and returns a proposed
            full position and a `KernelInfo` record. Each move must preserve
            the target conditional in its own coordinates. The `blocks`
            field of the result diagnostics contains each block's record.
    """

    preserves_target = True

    def __init__(self, target, blocks):
        self.target = target
        self.codec = target.codec if isinstance(target, Target) else None
        self.log_density, _ = target_functions(target)
        self.blocks = tuple(blocks)
        if not self.blocks or not all(map(callable, self.blocks)):
            raise ValueError("At least one callable block is required.")

    def init(self, position, key=None):
        """Evaluate the full target at a flat starting position."""
        position = jnp.asarray(position)
        if position.ndim != 1 or not position.size:
            raise ValueError("A packed position must be a nonempty vector.")

        position = position.astype(jnp.result_type(position, 0.0))
        density = jnp.asarray(self.log_density(position), dtype=position.dtype)
        return KernelState(position, density)

    def _update(self, key, state, block):
        position = state.position
        full = position if self.codec is None else self.codec.unpack(position)
        candidate, info = block(key, full)
        if self.codec is not None:
            candidate = self.codec.pack(candidate)

        candidate = jnp.asarray(candidate, dtype=position.dtype)
        if candidate.shape != position.shape:
            raise ValueError("Block moves must preserve the position size.")

        finite = jnp.all(jnp.isfinite(candidate))
        evaluate = info.accepted & finite
        density = jax.lax.cond(
            evaluate,
            lambda: jnp.asarray(self.log_density(candidate), position.dtype),
            lambda: state.log_density,
        )
        valid = ~jnp.asarray(info.accepted) | (finite & jnp.isfinite(density))
        accepted = info.accepted & valid
        outside = info.outside | (evaluate & jnp.isneginf(density))
        position = jnp.where(accepted, candidate, position)
        density = jnp.where(accepted, density, state.log_density)

        info = info._replace(
            accepted=accepted,
            acceptance_probability=jnp.where(
                valid, info.acceptance_probability, 0
            ),
            divergent=info.divergent | ~valid,
            outside=outside,
        )
        return KernelState(position, density), info

    def step(self, key, state):
        """Apply one sweep and report aggregate and per-block diagnostics."""
        records = []
        for block, block_key in zip(self.blocks,
                                    jax.random.split(key, len(self.blocks))):
            state, info = self._update(block_key, state, block)
            records.append(info)

        def summarize(field, reduction):
            return reduction(jnp.stack([getattr(info, field)
                                        for info in records]))

        aggregate = KernelInfo(
            accepted=summarize("accepted", jnp.any),
            acceptance_probability=summarize("acceptance_probability",
                                             jnp.mean),
            gradient_evaluations=summarize("gradient_evaluations", jnp.sum),
            divergent=summarize("divergent", jnp.any),
            n_steps=summarize("n_steps", jnp.sum),
            reflections=summarize("reflections", jnp.sum),
            outside=summarize("outside", jnp.any),
        )
        return state, BlockedInfo(*aggregate, tuple(records))
