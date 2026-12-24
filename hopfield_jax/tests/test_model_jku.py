"""Unit tests and official-layer parity gates (G-J1, G-J2, G-J3) for hopfield_jku."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hopfield_jax.core.patterns import flip_bits, random_patterns, random_states
from hopfield_jax.core.utils import make_key
from hopfield_jax.models.hopfield_jku import (
    JKUHopfield,
    PINNED_COMMIT,
    jku_package_info,
    mixture_closed_form,
    ramsauer_energy,
    retrieval_error_bound,
    separation,
    sign_readout,
)


# --- Pure-JAX tests (always run, no torch/hflayers required) ---


def test_sign_readout_and_tie_keep():
    s = jnp.array([1.0, -1.0, 1.0, -1.0])
    o = jnp.array([0.2, 0.5, 0.0, 0.0])
    out = sign_readout(o, s)
    assert jnp.array_equal(out, jnp.array([1.0, 1.0, 1.0, -1.0]))


def test_ramsauer_energy_and_separation_by_hand():
    xi = jnp.array([[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, -1.0, -1.0]], dtype=jnp.float64)
    sep = separation(xi)
    # x_i.x_i = 4, x_0.x_1 = 0 -> Delta_i = 4
    assert jnp.allclose(sep, jnp.array([4.0, 4.0]))

    s = jnp.array([1.0, 1.0, 1.0, -1.0], dtype=jnp.float64)
    beta = 1.5
    dots = xi @ s  # [2, 2]
    lse_manual = float(np.log(np.sum(np.exp(beta * np.array(dots)))) / beta)
    e_manual = -lse_manual + 0.5 * 4.0 + np.log(2.0) / beta + 0.5 * 4.0
    assert abs(float(ramsauer_energy(xi, s, beta)) - e_manual) < 1e-12


def test_retrieval_error_bound_never_violated():
    N, K = 32, 16
    pats = random_patterns(make_key(10), K, N)
    deltas = separation(pats)
    for beta in (0.5, 1.0, 2.0):
        cues = flip_bits(make_key(11), pats, 1)  # Euclidean distance = 2*sqrt(1) = 2.0
        out = mixture_closed_form(pats, cues, beta)
        errs = jnp.linalg.norm(out - pats, axis=-1)
        bounds = jax.vmap(lambda d: retrieval_error_bound(beta, K, N, d, dist_cue=2.0, dist_fp=0.0))(deltas)
        assert bool(jnp.all(errs <= bounds + 1e-10))


# --- Official hflayers gate tests (skip cleanly when torch/hflayers absent) ---


def _require_jku():
    pytest.importorskip("torch")
    pytest.importorskip("hflayers")


def test_gate_j1_official_layer_parity():
    """G-J1: official hflayers.Hopfield equals mixture_closed_form to 1e-10 in float64."""
    _require_jku()
    N = 16
    for K in (1, 2, 24, 500):
        pats = random_patterns(make_key(100, K), K, N, dtype=jnp.float64)
        q_rand = random_states(make_key(101, K), 20, N, dtype=jnp.float64)
        q_mid = 0.5 * (pats[0:1] + pats[-1:])
        queries = jnp.concatenate([q_rand, q_mid], axis=0)
        for beta in (0.1, 1.0, 4.0):
            model = JKUHopfield.fit(pats, {"model": {"name": "hopfield_jku", "beta": beta}})
            out_official = model.mixture(queries)
            out_closed = mixture_closed_form(pats, queries, beta)
            max_diff = float(jnp.max(jnp.abs(out_official - out_closed)))
            assert max_diff <= 1e-10, f"G-J1 failed for K={K}, beta={beta}: max_diff={max_diff}"


def test_gate_j2_zero_params_and_single_update():
    """G-J2: official static layer has 0 parameters and update_steps_max=0 is one pass."""
    _require_jku()
    from hopfield_jax.models.hopfield_jku import _cached_official_layer

    layer = _cached_official_layer(1.0, 0)
    assert sum(p.numel() for p in layer.parameters()) == 0

    pats = random_patterns(make_key(102), 8, 12, dtype=jnp.float64)
    q = random_states(make_key(103), 5, 12, dtype=jnp.float64)
    model = JKUHopfield.fit(pats, {"model": {"name": "hopfield_jku", "beta": 1.0, "update_steps_max": 0}})
    assert jnp.allclose(model.mixture(q), mixture_closed_form(pats, q, 1.0), atol=1e-10)


def test_gate_j3_multistep_and_chunk_jit_vmap():
    """G-J3 + chunking invariance + jit/vmap compatibility via pure_callback."""
    _require_jku()
    pats = random_patterns(make_key(104), 12, 16, dtype=jnp.float64)
    q = random_states(make_key(105), 10, 16, dtype=jnp.float64)

    # Chunking invariance
    m_full = JKUHopfield.fit(pats, {"model": {"name": "hopfield_jku", "beta": 1.0}, "run": {"chunk_B": 64}})
    m_chunk = JKUHopfield.fit(pats, {"model": {"name": "hopfield_jku", "beta": 1.0}, "run": {"chunk_B": 3}})
    assert jnp.allclose(m_full.mixture(q), m_chunk.mixture(q), atol=1e-12)

    # jit and vmap compatibility
    rk = make_key(106)
    r_eager = m_full.recall(q, rk)
    r_jit = jax.jit(lambda c, k: m_full.recall(c, k))(q, rk)
    assert jnp.array_equal(r_eager.state, r_jit.state)

    r_vmap = jax.vmap(lambda c: m_full.recall(c[None, :], rk).state[0])(q)
    assert jnp.array_equal(r_eager.state, r_vmap)

    # Package metadata reports pinned commit field
    info = jku_package_info()
    assert info["pinned_commit"] == PINNED_COMMIT
    assert info["torch_version"] is not None
