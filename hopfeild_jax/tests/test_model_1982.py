"""Unit and property tests for Hopfield (1982) and its variants."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hopfield_jax.core.dynamics import async_sweep
from hopfield_jax.core.patterns import flip_bits, random_patterns, random_states, to_01
from hopfield_jax.core.utils import make_key
from hopfield_jax.models.hopfield_1982 import (
    Hopfield1982,
    alpha_c_from_error,
    hebbian_T,
    noise_statistics,
    p_error_theory,
)
from hopfield_jax.models.hopfield_1982_variants import (
    clipped,
    familiarity,
    glauber_recall,
    one_way,
    saturating,
    sequence_T,
)


def test_hebbian_T_and_energy_descent():
    pats = random_patterns(make_key(0), K=4, N=20)
    T = hebbian_T(pats, zero_diag=True)
    assert jnp.allclose(T, T.T)
    assert jnp.all(jnp.diag(T) == 0.0)

    # Explicit outer-product loop check
    T_ref = sum(np.outer(np.array(p), np.array(p)) for p in pats)
    np.fill_diagonal(T_ref, 0.0)
    assert np.allclose(np.array(T), T_ref)

    model = Hopfield1982.fit(pats, {"model": {"name": "hopfield_1982"}})
    s = random_states(make_key(1), 1, 20)[0]
    spec = model.async_spec()
    h = spec.init_cache(s)
    for step in range(40):
        i = step % 20
        e_before = float(model.energy(s))
        gap = float(spec.site_gap(s, h, jnp.int32(i)))
        new_si = 1.0 if gap > 0 else (-1.0 if gap < 0 else float(s[i]))
        if new_si != float(s[i]):
            h = spec.update_cache(s, h, jnp.int32(i), jnp.asarray(new_si))
            s = s.at[i].set(new_si)
            e_after = float(model.energy(s))
            assert e_after < e_before  # Strict decrease on nonzero gap flip


def test_fixed_point_complement_and_tie_rule():
    pats = random_patterns(make_key(2), K=1, N=15)
    model = Hopfield1982.fit(pats, {"model": {"name": "hopfield_1982"}})
    assert bool(model.is_fixed_point(pats[0]))
    assert bool(model.is_fixed_point(-pats[0]))

    # Fixed point agrees with zero-flip sweep
    res = model.recall(random_states(make_key(3), 5, 15), make_key(4))
    for row in res.state:
        _, _, flips = async_sweep(model.async_spec(), row, model.async_spec().init_cache(row), make_key(5))
        assert bool(model.is_fixed_point(row)) == (int(flips) == 0)

    # Tie rule (D1): zero weight matrix keeps state unchanged
    zero_m = Hopfield1982.from_weights(jnp.zeros((6, 6)))
    s0 = jnp.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
    assert jnp.array_equal(zero_m.recall(s0, make_key(6)).state[0], s0)


def test_01_coding_equivalence():
    pats = random_patterns(make_key(10), K=3, N=16)
    T = hebbian_T(pats, zero_diag=True)
    for U in [0.0, 1.5, -2.0]:
        m01 = Hopfield1982.fit(pats, {"model": {"name": "hopfield_1982", "coding": "01", "threshold": U}})
        s = random_states(make_key(11), 1, 16)[0]
        V = to_01(s)
        gap_01 = T @ V - U
        gap_pm1 = m01.T @ s + m01.bias
        assert jnp.allclose(2.0 * gap_01, gap_pm1)


def test_variants_and_theory():
    pats = random_patterns(make_key(20), K=5, N=30)
    m_clip = clipped(pats)
    assert jnp.all((m_clip.T == -1.0) | (m_clip.T == 0.0) | (m_clip.T == 1.0))

    m_sat = saturating(pats, limit=2)
    assert float(jnp.max(jnp.abs(m_sat.T))) <= 2.0

    m_ow = one_way(pats, delete_frac=0.5, key=make_key(21))
    assert not jnp.allclose(m_ow.T, m_ow.T.T)

    tiny = jnp.array([[1.0, -1.0, 1.0], [-1.0, -1.0, 1.0]])
    m_seq = sequence_T(tiny, A=0.5, cyclic=False)
    expected_T = hebbian_T(tiny) + 0.5 * jnp.outer(tiny[1], tiny[0]).at[jnp.diag_indices(3)].set(0.0)
    assert jnp.allclose(m_seq.T, expected_T)

    m_base = Hopfield1982.fit(pats, {"model": {"name": "hopfield_1982"}})
    fam_stored = int(familiarity(m_base, pats[0], make_key(22)))
    fam_rand = int(familiarity(m_base, random_states(make_key(23), 1, 30)[0], make_key(22)))
    assert fam_stored < fam_rand

    cue = flip_bits(make_key(24), pats[0], 2)
    g0 = glauber_recall(m_base, cue, temp=0.0, key=make_key(25), n_sweeps=15)
    assert jnp.array_equal(g0[0], pats[0])

    # Theory
    assert abs(p_error_theory(0.14) - 0.00376) < 0.001
    assert abs(alpha_c_from_error(p_error_theory(0.14)) - 0.14) < 1e-9


@pytest.mark.slow
def test_signal_noise_theory_slow():
    bers = []
    for t in range(100):
        pats = random_patterns(make_key(t, 100, 10), 10, 100)
        bers.append(noise_statistics(pats, pats[0])["bit_error_rate"])
    emp = float(np.mean(bers))
    theo = p_error_theory(0.10)
    assert abs(emp - theo) < 0.01