"""Cross-model mathematical and behavioral consistency tests."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from hopfield_jax.core.metrics import best_match, capacity_half
from hopfield_jax.core.patterns import flip_fraction, random_patterns, random_states
from hopfield_jax.core.utils import make_key
from hopfield_jax.models import build_model
from hopfield_jax.models.hopfield_1982 import Hopfield1982
from hopfield_jax.models.hopfield_1984 import Hopfield1984, stable_state_correspondence
from hopfield_jax.models.hopfield_2016 import DenseAM, xor_memories


def test_dam_n2_equals_h82_exact_outcomes():
    pats = random_patterns(make_key(0), K=5, N=30)
    starts = random_states(make_key(1), 20, 30)
    m82 = Hopfield1982.fit(pats, {"model": {"name": "hopfield_1982"}})
    dam2 = DenseAM.fit(pats, {"model": {"name": "hopfield_2016", "n": 2, "energy": "power"}})

    r82 = m82.recall(starts, make_key(2))
    r16 = dam2.recall(starts, make_key(2))
    assert jnp.array_equal(r82.state, r16.state)
    assert jnp.array_equal(r82.steps, r16.steps)


def test_xor_hebbian_T_is_zero():
    mems = xor_memories()
    m82 = Hopfield1982.fit(mems, {"model": {"name": "hopfield_1982"}})
    m84 = Hopfield1984.fit(mems, {"model": {"name": "hopfield_1984", "lam": 20.0}})
    assert jnp.all(m82.T == 0.0)
    assert jnp.all(m84.T == 0.0)

    dam3 = DenseAM.fit(mems, {"model": {"name": "hopfield_2016", "n": 3, "energy": "power"}})
    clamp = jnp.array([True, True, False])
    cues = mems.at[:, 2].set(-mems[:, 2])
    assert jnp.array_equal(dam3.recall(cues, make_key(3), clamp=clamp).state[:, 2], mems[:, 2])


def test_1984_high_gain_correspondence_and_single_pattern_recall():
    pats = random_patterns(make_key(4), K=2, N=8)
    m84 = Hopfield1984.fit(pats, {"model": {"name": "hopfield_1984", "lam": 20.0}})
    m82 = Hopfield1982.fit(pats, {"model": {"name": "hopfield_1982", "weight_norm": "N"}})
    corners, st84 = stable_state_correspondence(m84.T)
    assert jnp.array_equal(st84, jax.vmap(m82.is_fixed_point)(corners))

    p1 = random_patterns(make_key(5), K=1, N=30)
    cue = flip_fraction(make_key(6), p1, 0.2)
    for cfg in [
        {"model": {"name": "hopfield_1982"}},
        {"model": {"name": "hopfield_1984", "lam": 20.0}},
        {"model": {"name": "hopfield_2016", "n": 3, "energy": "power"}},
    ]:
        m = build_model(cfg, p1)
        assert jnp.array_equal(m.recall(cue, make_key(7)).state, p1)


@pytest.mark.slow
def test_capacity_ordering_slow():
    N = 40
    ks = [4, 8, 16, 32, 64]
    khalfs = {}
    for label, cfg in [
        ("h82", {"model": {"name": "hopfield_1982"}}),
        ("dam_n2", {"model": {"name": "hopfield_2016", "n": 2, "energy": "power"}}),
        ("dam_n3", {"model": {"name": "hopfield_2016", "n": 3, "energy": "power"}}),
    ]:
        succs = []
        for K in ks:
            pats = random_patterns(make_key(0, N, K), K, N)
            starts = random_states(make_key(1, N, K), 40, N)
            res = build_model(cfg, pats).recall(starts, make_key(2, N, K))
            _, _, abs_ov = best_match(res.state, pats)
            succs.append(float(jnp.mean(abs_ov >= 1.0 - 1e-9)))
        khalfs[label] = capacity_half(ks, succs)
    assert abs(khalfs["h82"] - khalfs["dam_n2"]) < 1e-6
    assert khalfs["dam_n3"] >= khalfs["dam_n2"]


def test_2017_jku_bridge_property():
    from hopfield_jax.models.hopfield_2017 import ExpDenseAM
    from hopfield_jax.models.hopfield_jku import mixture_closed_form

    pats = random_patterns(make_key(40), K=10, N=16)
    cues = random_states(make_key(41), 12, 16)
    for beta in (0.5, 1.0, 2.0):
        m17 = ExpDenseAM.fit(pats, {"model": {"name": "hopfield_2017", "beta": beta, "dynamics": "parallel1"}})
        res = m17.recall(cues, make_key(42))
        o = mixture_closed_form(pats, cues, beta)
        gap = o - cues * jnp.tanh(beta)
        expected = jnp.where(gap > 0.0, 1.0, jnp.where(gap < 0.0, -1.0, cues))
        assert jnp.array_equal(res.state, expected)
