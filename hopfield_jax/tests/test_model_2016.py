"""Unit and property tests for Krotov & Hopfield (2016) Dense Associative Memory."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hopfield_jax.core.data import to_pm1_labels
from hopfield_jax.core.patterns import random_patterns, random_states
from hopfield_jax.core.stats import fit_power_law
from hopfield_jax.core.utils import make_key
from hopfield_jax.models.hopfield_1982 import Hopfield1982
from hopfield_jax.models.hopfield_2016 import (
    DenseAM,
    capacity_error_free,
    classify_feedforward,
    classify_onestep,
    parity_memories,
    xor_memories,
)
from hopfield_jax.models.hopfield_2016_train import (
    grad_reference,
    init_memories,
    init_state,
    loss,
    schedule,
    train,
    train_step,
)


def test_F_dF_nbody_energy_and_eq4_gap():
    pats = random_patterns(make_key(0), K=4, N=6)
    s = random_states(make_key(1), 1, 6)[0]

    for kind in ("power", "rect"):
        m = DenseAM(xi=pats, n=3, energy_kind=kind, scale=6.0)
        x = jnp.array(2.5)
        assert abs(float(m.dF(x)) - float(jax.grad(m.F)(x))) < 1e-10
        if kind == "rect":
            assert float(m.F(jnp.array(-1.0))) == 0.0

        # Eq. 4 is exact energy difference E(s_i=-1) - E(s_i=+1)
        spec = m.async_spec()
        ov = spec.init_cache(s)
        for i in range(6):
            gap = float(spec.site_gap(s, ov, jnp.int32(i)))
            e_neg = float(m.energy(s.at[i].set(-1.0)))
            e_pos = float(m.energy(s.at[i].set(1.0)))
            assert abs(gap - (e_neg - e_pos)) < 1e-10

    # Explicit n-body tensor form for n=2, 3
    m3 = DenseAM(xi=pats, n=3, energy_kind="power", scale=1.0)
    T3 = jnp.einsum("mi,mj,mk->ijk", pats, pats, pats)
    e_tensor = -float(jnp.einsum("ijk,i,j,k->", T3, s, s, s))
    assert abs(float(m3.energy(s)) - e_tensor) < 1e-9

    # Scale invariance of update sign
    m_scaled = DenseAM(xi=pats, n=3, energy_kind="power", scale=6.0)
    g1 = float(m3.async_spec().site_gap(s, pats @ s, jnp.int32(0)))
    g2 = float(m_scaled.async_spec().site_gap(s, pats @ s, jnp.int32(0)))
    assert np.sign(g1) == np.sign(g2)


def test_n2_equivalence_and_closed_forms():
    pats = random_patterns(make_key(2), K=5, N=20)
    s = random_states(make_key(3), 1, 20)[0]
    m82 = Hopfield1982.fit(pats, {"model": {"name": "hopfield_1982"}})
    dam2 = DenseAM(xi=pats, n=2, energy_kind="power", scale=1.0)
    spec2 = dam2.async_spec()
    ov = spec2.init_cache(s)
    for i in range(20):
        g82 = float(m82.T[i] @ s)
        g2016 = float(spec2.site_gap(s, ov, jnp.int32(i)))
        assert abs(g2016 - 4.0 * g82) < 1e-10

    # Closed form Eq. 6
    assert abs(capacity_error_free(100, 2) - 100 / (2 * 1 * math.log(100))) < 1e-9
    assert abs(capacity_error_free(100, 3) - (100**2) / (2 * 3 * math.log(100))) < 1e-9
    assert abs(capacity_error_free(100, 4) - (100**3) / (2 * 15 * math.log(100))) < 1e-9


def test_xor_and_duality():
    mems = xor_memories()
    for n in range(1, 8):
        for kind in ("power", "rect"):
            m = DenseAM(xi=mems, n=n, energy_kind=kind, scale=1.0)
            spec = m.async_spec()
            solved = all(
                (1.0 if float(spec.site_gap(r, mems @ r, jnp.int32(2))) > 0 else -1.0) == float(r[2])
                and float(spec.site_gap(r, mems @ r, jnp.int32(2))) != 0.0
                for r in mems
            )
            if kind == "power":
                assert solved == (n >= 3 and n % 2 == 1)
            else:
                assert solved == (n >= 2)

    # Duality: error between onestep and feedforward decays linearly in eps
    W_vis, W_cls = init_memories(make_key(4), 16, 20, 4, dtype=jnp.float64)
    v = jax.random.normal(make_key(5), (6, 20), dtype=jnp.float64)
    eps_list = np.array([1e-1, 3e-2, 1e-2, 3e-3, 1e-3])
    errs = []
    for eps in eps_list:
        c_one = classify_onestep(W_vis, W_cls, v, beta=1.0 / (2.0 * eps), kind="rect", n=3, eps=float(eps))
        c_ff = classify_feedforward(W_vis, W_cls, v, beta=0.5, kind="rect", n=3)
        errs.append(float(jnp.max(jnp.abs(c_one - c_ff))))
    _, slope, _, _ = fit_power_law(eps_list, errs)
    assert abs(slope - 1.0) < 0.15


def test_training_gradients_and_smoke(synthetic_mnist):
    params = init_memories(make_key(6), K=8, Nv=12, Nc=4, dtype=jnp.float64)
    v = jax.random.normal(make_key(7), (5, 12), dtype=jnp.float64)
    t = to_pm1_labels(jnp.array([0, 1, 2, 3, 0]), n_classes=4).astype(jnp.float64)

    g_auto = jax.grad(loss)(params, v, t, T=10.0, n=3, m_exponent=2, kind="rect", form="feedforward")
    g_ref = grad_reference(params, v, t, T=10.0, n=3, m_exponent=2, kind="rect")
    assert jnp.allclose(g_auto[0], g_ref[0], atol=1e-8)
    assert jnp.allclose(g_auto[1], g_ref[1], atol=1e-8)

    # train_step per-memory max step <= lr and clipped to [-1, 1]
    st = init_state(params)
    (new_p, _, step), _ = train_step(st, (v, t), lr=0.05, T=10.0, momentum=0.8, n=3, m_exponent=2, kind="rect")
    assert int(step) == 1
    assert float(jnp.max(jnp.abs(new_p[0] - params[0]))) <= 0.05 + 1e-12
    assert float(jnp.max(jnp.abs(new_p[0]))) <= 1.0

    # schedule
    cfg = {"model": {"n": 3}, "train": {"lr0": 0.02, "T_i": 300.0, "T_f": 100.0, "window": {"ramp_epochs": 200, "lr_decay": 0.998}}}
    lr0, T0 = schedule(0, cfg)
    lr100, T100 = schedule(100, cfg)
    assert abs(lr0 - 0.02) < 1e-12 and abs(T0 - 300.0) < 1e-12
    assert abs(lr100 - 0.02 * (0.998**100)) < 1e-12 and abs(T100 - 200.0) < 1e-12

    # Smoke training on synthetic_mnist
    x_tr, y_tr, x_te, y_te = synthetic_mnist
    tcfg = {
        "model": {"name": "hopfield_2016", "energy": "rect", "n": 3, "classifier": {"form": "feedforward"}},
        "train": {"K": 60, "epochs": 15, "batch_per_class": 10, "m_exponent": 2, "eval_every": 5, "T_i": 20.0, "T_f": 10.0, "lr0": 0.05},
    }
    out = train(make_key(8), tcfg, (np.array(x_tr), np.array(y_tr), np.array(x_te), np.array(y_te)))
    assert out["history"]["train_loss"][-1] < out["history"]["train_loss"][0]
    assert out["history"]["test_error"][-1] < 50.0