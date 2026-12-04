import jax
import jax.numpy as jnp
import numpy as np
import pytest

from pyforge import (
    MALA, ULA, PositionCodec, SamAdams, Target, ess, rhat, sample,
)


def test_pytree_codec_round_trip_and_coordinate_order():
    position = {"w": jnp.arange(4.0).reshape(2, 2), "b": (jnp.array(9.0),)}
    codec = PositionCodec(position)

    np.testing.assert_array_equal(codec.pack(position), [9, 0, 1, 2, 3])
    assert codec.coordinates == (("['b'][0]", slice(0, 1), ()),
                                 ("['w']", slice(1, 5), (2, 2)))
    recovered = codec.unpack_draws(jnp.broadcast_to(codec.initial, (2, 3, 5)))
    assert recovered["b"][0].shape == (2, 3)
    np.testing.assert_array_equal(recovered["w"][1, 2], position["w"])

    with pytest.raises(ValueError, match="leaf shapes"):
        codec.pack({"w": jnp.zeros(4), "b": (jnp.array(9.0),)})


def test_pytree_sampling_matches_flat_sampling():
    position = {"w": jnp.array([0.5, -0.1]), "b": jnp.array(-0.2)}
    target = Target(lambda q: -0.5 * (q["w"] @ q["w"] + q["b"] ** 2),
                    position)
    key = jax.random.key(91)
    structured = sample(MALA(target, step_size=0.4), key, position, 100,
                        num_chains=2)
    flat = sample(MALA(lambda x: -0.5 * x @ x, step_size=0.4), key,
                  target.codec.initial, 100, num_chains=2)

    np.testing.assert_allclose(structured.draws["b"], flat.draws[..., 0])
    np.testing.assert_allclose(structured.draws["w"], flat.draws[..., 1:])
    np.testing.assert_allclose(structured.rhat["w"], flat.rhat[1:])
    np.testing.assert_allclose(structured.ess["b"], flat.ess[0])
    np.testing.assert_allclose(structured.ess_tail["w"], flat.ess_tail[1:])


def test_custom_pytree_gradient_and_warmup():
    position = {"x": jnp.array([1.0, 2.0])}

    def value_and_grad(q):
        x = q["x"]
        return -0.5 * jnp.vdot(x, x), {"x": -x}

    target = Target(lambda q: value_and_grad(q)[0], position, value_and_grad)
    result = sample(MALA(target), jax.random.key(1), position, 8,
                    num_chains=2, num_warmup=24, adapt_metric=True,
                    chain_method="sequential")

    assert result.draws["x"].shape == (2, 8, 2)
    assert result.kernel.step_size > 0
    assert np.isfinite(result.draws["x"]).all()


def test_samadams_weighted_expectation_and_constant_clock():
    position = jnp.array([0.2, -0.5])
    key = jax.random.key(22)
    kernel = SamAdams(lambda q: -0.5 * jnp.vdot(q, q))
    result = sample(kernel, key, position, 40, num_chains=2)

    values = np.asarray(result.draws[..., 0])
    tolerance = 16 * np.finfo(values.dtype).eps
    np.testing.assert_allclose(result.expectation(lambda x: x[0]),
                               np.average(values, weights=result.weights),
                               rtol=tolerance)
    assert np.ptp(result.weights) > 0
    with pytest.raises(ValueError, match="equal weights"):
        _ = result.ess

    ordinary_clock = SamAdams(kernel.target, clock_bounds=(1.0, 1.0))
    result = sample(ordinary_clock, key, position, 8)
    np.testing.assert_array_equal(result.weights, np.ones((1, 8)))


def test_unadjusted_warmup_uses_the_specified_step_size():
    position = jnp.zeros(2)
    kernel = ULA(lambda q: -0.5 * jnp.vdot(q, q), step_size=0.1)
    result = sample(kernel, jax.random.key(1), position, 8, num_warmup=20)

    np.testing.assert_allclose(result.info.step_size, 0.1)


def test_diagnostics_agree_with_arviz(tmp_path, monkeypatch):
    import platformdirs

    monkeypatch.setattr(platformdirs, "user_cache_dir", lambda *args: tmp_path)
    az = pytest.importorskip("arviz")
    generator = np.random.default_rng(84)
    draws = generator.normal(size=(4, 151, 3))
    draws[..., 1] = np.cumsum(draws[..., 1], axis=1)
    draws[..., 2] = np.round(draws[..., 2], 1)

    reference = [draws[:, :, i] for i in range(3)]
    np.testing.assert_allclose(rhat(draws), [az.rhat(x) for x in reference],
                               rtol=3e-5)
    for method in ("bulk", "tail"):
        expected = [az.ess(x, method=method) for x in reference]
        np.testing.assert_allclose(ess(draws, method), expected, rtol=3e-5)

    short = generator.normal(size=(4, 10, 12))
    expected = [az.ess(x, method="tail") for x in np.moveaxis(short, 2, 0)]
    np.testing.assert_allclose(ess(short, "tail"), expected, rtol=3e-5)
