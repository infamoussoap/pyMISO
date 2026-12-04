"""Rank-based convergence and effective sample size diagnostics."""

from math import prod

import jax
import jax.numpy as jnp
from jax.scipy.special import ndtri
from jax.scipy.stats import rankdata


def _split(x):
    half = x.shape[1] // 2
    return jnp.concatenate((x[:, :half], x[:, -half:]), axis=0)


def _rank_normalize(x):
    ranks = rankdata(x.ravel(), method="average").astype(x.dtype)
    return ndtri((ranks - 0.375) / (x.size + 0.25)).reshape(x.shape)


def _variance_ratio(x):
    n = x.shape[1]
    within = jnp.var(x, axis=1, ddof=1).mean()
    between = jnp.var(x.mean(axis=1), ddof=1)
    return jnp.sqrt((n - 1) / n + between / within)


def _rank_rhat(x):
    if x.shape[0] < 2 or x.shape[1] < 4:
        return jnp.asarray(jnp.nan, dtype=x.dtype)

    split = _split(x)
    folded = jnp.abs(split - jnp.median(split))
    bulk = _variance_ratio(_rank_normalize(split))
    tail = _variance_ratio(_rank_normalize(folded))
    score = jnp.where(jnp.isnan(tail), bulk, jnp.maximum(bulk, tail))
    return jnp.where(jnp.all(jnp.isfinite(x)), score, jnp.nan)


def _effective_size(x):
    n = x.shape[1]
    size = jnp.asarray(x.size, dtype=x.dtype)
    length = 1 << (2 * n - 1).bit_length()
    means = x.mean(axis=1, keepdims=True)
    spectrum = jnp.fft.rfft(x - means, n=length, axis=1)
    autocov = jnp.fft.irfft(jnp.abs(spectrum) ** 2, n=length, axis=1)
    autocov = autocov[:, :n].mean(axis=0) / n

    within = autocov[0] * n / (n - 1)
    variance = autocov[0] + jnp.var(means, ddof=1)
    rho = 1 - (within - autocov) / jnp.where(variance > 0, variance, 1)
    rho = rho.at[0].set(1)

    count = max(1, (n - 1) // 2)
    pairs = rho[:2 * count].reshape(count, 2).sum(axis=1)
    indices = jnp.arange(count)
    last = jnp.min(jnp.where(pairs <= 0, indices, count - 1))
    monotone = jax.lax.associative_scan(jnp.minimum, pairs)
    leading = jnp.where(indices < last, monotone, 0).sum()
    boundary = rho[2 * last]
    final = jnp.where(pairs[last] >= 0, boundary, jnp.maximum(boundary, 0))
    tau = -1 + 2 * leading + final
    estimate = size / jnp.maximum(tau, 1 / jnp.log10(size))
    return jnp.where(jnp.max(x) == jnp.min(x), size, estimate)


def _trace_ess(x, method):
    if x.shape[0] < 1 or x.shape[1] < 4:
        return jnp.asarray(jnp.nan, dtype=x.dtype)

    if method == "bulk":
        estimate = _effective_size(_rank_normalize(_split(x)))
    else:
        lower, upper = jnp.quantile(x, jnp.array([0.05, 0.95], dtype=x.dtype))
        low = _effective_size(_split((x <= lower).astype(x.dtype)))
        high = _effective_size(_split((x <= upper).astype(x.dtype)))
        estimate = jnp.minimum(low, high)

    return jnp.where(jnp.all(jnp.isfinite(x)), estimate, jnp.nan)


def _map_parameters(draws, statistic):
    def by_leaf(leaf):
        leaf = jnp.asarray(leaf, dtype=jnp.result_type(leaf, 0.0))
        if leaf.ndim < 2:
            raise ValueError("Draws need leading chain and draw dimensions.")

        traces = leaf.reshape(leaf.shape[:2] + (prod(leaf.shape[2:]),))
        return jax.vmap(statistic, in_axes=2)(traces).reshape(leaf.shape[2:])

    return jax.tree.map(by_leaf, draws)


def rhat(draws):
    """Compute rank-normalized split R-hat with folding.

        Parameters
        ----------
        draws : jax.Array or PyTree
            Equally weighted draws with shape `(chain, draw, *parameter)` at
            each leaf. Use at least two independent chains and four draws.

        Returns
        -------
        jax.Array or PyTree
            One diagnostic per scalar parameter, with matching leaf shapes.
            Undefined diagnostics return NaN.

        References
        ----------
        Vehtari et al., Bayesian Analysis, 2021. doi:10.1214/20-BA1221.
    """
    return _map_parameters(draws, _rank_rhat)


def ess(draws, method="bulk"):
    """Compute bulk or tail ESS for equally weighted draws.

        Parameters
        ----------
        draws : jax.Array or PyTree
            Draws with leaf shapes `(chain, draw, *parameter)`.
        method : {"bulk", "tail"}
            Tail ESS uses the lower of the 5% and 95% quantile ESS values.

        Returns
        -------
        jax.Array or PyTree
            One estimated effective sample size per scalar parameter.
    """
    if method not in ("bulk", "tail"):
        raise ValueError("ESS method must be 'bulk' or 'tail'.")

    return _map_parameters(draws, lambda x: _trace_ess(x, method))
