"""Unit and property tests for Demircigil et al. (2017) Exponential Dense AM."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hopfield_jax.core.data import xor_dataset
from hopfield_jax.core.dynamics import async_sweep
from hopfield_jax.core.patterns import flip_bits, flip_fraction, random_patterns, random_states
from hopfield_jax.core.utils import make_key
from hopfield_jax.models.hopfield_2017 import (
    ExpDenseAM,
    alpha_bound,
    k_all_stable,
    k_bound,
    mixture_closed_form,
    parallel_step_closed_form,
    rate_I,
    tensor_capacity_constant,
    tensor_rule_step,
)
from hopfield_jax.models.hopfield_jku import sign_readout


def test_site_gap_matches_unshifted_definition_and_shift_invariance():
    pats = random_patterns(make_key(0), K=6, N=10, dtype=jnp.float64)
    s = random_states(make_key(1), 1, 10, dtype=jnp.float64)[0]
    for beta in (0.3, 1.0, 2.0):
        m = ExpDenseAM.fit(pats, {"model": {"name": "hopfield_2017", "beta": beta}})
        ov = pats @ s
        for i in range(10):
            col = pats[:, i]
            rest = ov - col * s[i]
            # Unshifted Eq. 1 definition: sum_mu [exp(beta*(rest + col)) - exp(beta*(rest - col))]
            unshifted = float(jnp.sum(jnp.exp(beta * (rest + col)) - jnp.exp(beta * (rest - col))))
            shifted = float(m.site_gap(s, ov, jnp.int32(i)))
            assert np.sign(shifted) == np.sign(unshifted)
            # Ratio must be strictly positive (2 * sinh(beta) * exp(max_z))
            if abs(unshifted) > 1e-12:
                assert unshifted / shifted > 0.0


def test_bridge_identity_closed_form_vs_direct():
    pats = random_patterns(make_key(2), K=12, N=14, dtype=jnp.float64)
    S = random_states(make_key(3), 20, 14, dtype=jnp.float64)
    for beta in (0.3, 1.0, 2.0):
        m = ExpDenseAM.fit(pats, {"model": {"name": "hopfield_2017", "beta": beta, "dynamics": "parallel1"}})
        s_closed, o = m.parallel_step(S)
        s_direct = m.parallel_step_direct(S)
        assert jnp.array_equal(s_closed, s_direct)

        # Explicit Section 2.3 identity: sign(o - s * tanh(beta))
        o_ref = mixture_closed_form(pats, S, beta)
        assert jnp.allclose(o, o_ref, atol=1e-12)
        gap = o_ref - S * jnp.tanh(beta)
        s_manual = jnp.where(gap > 0.0, 1.0, jnp.where(gap < 0.0, -1.0, S))
        assert jnp.array_equal(s_closed, s_manual)


def test_energy_descent_paper_and_log_forms():
    pats = random_patterns(make_key(4), K=5, N=10, dtype=jnp.float64)
    m = ExpDenseAM.fit(pats, {"model": {"name": "hopfield_2017", "beta": 0.5}})
    s = random_states(make_key(5), 1, 10, dtype=jnp.float64)[0]
    spec = m.async_spec()
    ov = spec.init_cache(s)
    for step in range(30):
        i = step % 10
        e_log_0 = float(m.energy(s))
        e_pap_0 = float(m.energy_paper(s))
        gap = float(spec.site_gap(s, ov, jnp.int32(i)))
        new_si = 1.0 if gap > 0.0 else (-1.0 if gap < 0.0 else float(s[i]))
        if new_si != float(s[i]):
            ov = spec.update_cache(s, ov, jnp.int32(i), jnp.asarray(new_si))
            s = s.at[i].set(new_si)
            assert float(m.energy(s)) < e_log_0
            assert float(m.energy_paper(s)) < e_pap_0


def test_mnist_scale_float32_no_overflow():
    pats = random_patterns(make_key(6), K=3000, N=784, dtype=jnp.float32)
    cues = flip_fraction(make_key(7), pats[:4], 0.1)
    for beta in (1.0, 10.0, 50.0):
        m = ExpDenseAM.fit(pats, {"model": {"name": "hopfield_2017", "beta": beta, "dynamics": "parallel1"}})
        res = m.recall(cues, make_key(8))
        assert bool(jnp.all(jnp.isfinite(res.state)))
        assert bool(jnp.all(jnp.isfinite(res.energy)))
        assert bool(jnp.all(jnp.isfinite(res.aux["mixture"])))
        assert jnp.array_equal(res.state, pats[:4])


def test_edge_cases_k1_duplicates_ties_and_fixed_points():
    # K = 1
    p1 = random_patterns(make_key(9), K=1, N=16, dtype=jnp.float64)
    m1 = ExpDenseAM.fit(p1, {"model": {"name": "hopfield_2017", "beta": 1.0}})
    cue = flip_bits(make_key(10), p1, 3)
    assert jnp.array_equal(m1.recall(cue, make_key(11)).state, p1)

    # Duplicated patterns
    p_dup = jnp.concatenate([p1, p1], axis=0)
    m_dup = ExpDenseAM.fit(p_dup, {"model": {"name": "hopfield_2017", "beta": 1.0}})
    assert jnp.array_equal(m_dup.recall(cue, make_key(11)).state, p1)

    # Exact tie at unit 0 keeps its state. The 2017 rule excludes the unit's own term, so a tie needs
    # r_mu = (xi^mu . s) - xi_0^mu s_0 = 0 for both patterns: N = 3, patterns +/-(1,1,1), s = (1,1,-1).
    p_opp = jnp.array([[1.0, 1.0, 1.0], [-1.0, -1.0, -1.0]], dtype=jnp.float64)
    m_opp = ExpDenseAM.fit(p_opp, {"model": {"name": "hopfield_2017", "beta": 1.0}})
    s_tie = jnp.array([1.0, 1.0, -1.0], dtype=jnp.float64)
    m_tie = p_opp @ s_tie
    assert float(m_opp.site_gap(s_tie, m_tie, jnp.int32(0))) == 0.0
    # The definition-based step keeps the state exactly. (The closed form o - s*tanh(beta) is zero only
    # up to rounding here, so a literal tie is not reliable there; real data never hit it.)
    nxt = m_opp.parallel_step_direct(s_tie)
    assert float(nxt[0, 0]) == float(s_tie[0])  # tie keeps the state (D1)

    # is_fixed_point consistent with zero-flip async_sweep
    pats = random_patterns(make_key(13), K=4, N=16, dtype=jnp.float64)
    m = ExpDenseAM.fit(pats, {"model": {"name": "hopfield_2017", "beta": 1.0}})
    res = m.recall(random_states(make_key(14), 5, 16, dtype=jnp.float64), make_key(15))
    for row in res.state:
        _, _, flips = async_sweep(m.async_spec(), row, m.async_spec().init_cache(row), make_key(16))
        assert bool(m.is_fixed_point(row)) == (int(flips) == 0)


def test_theory_functions_and_tensor_rule():
    assert abs(rate_I(1.0) - math.log(2.0)) < 1e-12
    assert abs(alpha_bound(0.0) - 0.5 * math.log(2.0)) < 1e-12
    rhos = [0.0, 0.05, 0.1, 0.2, 0.3, 0.4]
    alphas = [alpha_bound(r) for r in rhos]
    assert all(alphas[i] > alphas[i + 1] > 0.0 for i in range(len(alphas) - 1))
    assert abs(k_bound(20, 0.0) - k_all_stable(20)) < 1e-9
    assert tensor_capacity_constant(3) == 6
    assert tensor_capacity_constant(4) == 30

    # Theorem 1.2 tensor_rule_step equals explicit n=3 tensor contraction
    pats = random_patterns(make_key(17), K=5, N=6, dtype=jnp.float64)
    s = random_states(make_key(18), 3, 6, dtype=jnp.float64)
    T3 = jnp.einsum("mi,mj,mk->ijk", pats, pats, pats)
    h_explicit = jnp.einsum("ijk,bj,bk->bi", T3, s, s)
    expected = jnp.where(h_explicit > 0.0, 1.0, jnp.where(h_explicit < 0.0, -1.0, s))
    assert jnp.array_equal(tensor_rule_step(pats, s, n=3), expected)


def test_xor_and_beta_to_zero_limit():
    mems = xor_dataset(dtype=jnp.float64)
    clamp = jnp.array([True, True, False])
    cues = mems.at[:, 2].set(-mems[:, 2])
    for beta in (0.1, 1.0, 8.0):
        m = ExpDenseAM.fit(mems, {"model": {"name": "hopfield_2017", "beta": beta, "dynamics": "async"}})
        res = m.recall(cues, make_key(19), clamp=clamp)
        assert jnp.array_equal(res.state[:, 2], mems[:, 2])

    # As beta -> 0, self-offset tanh(beta) -> 0 and parallel_step agrees with JKU sign readout
    # Odd K keeps |o_i| >= 1/K, far above tanh(beta); with even K balanced columns make o ~ 0 and the
    # O(beta) self-offset decides, so the two rules legitimately differ there.
    pats = random_patterns(make_key(20), K=9, N=16, dtype=jnp.float64)
    S = random_states(make_key(21), 10, 16, dtype=jnp.float64)
    beta_tiny = 1e-6
    s_17, o = parallel_step_closed_form(pats, S, beta_tiny)
    s_jku = sign_readout(o, S)
    assert jnp.array_equal(s_17, s_jku)


@pytest.mark.slow
def test_thm13_trend_slow():
    """Failure rate at K = exp(0.8 * alpha(0.1) * N) decreases as N grows."""
    rho = 0.1
    a = alpha_bound(rho)
    fail_rates = []
    for N in (14, 22):
        K = max(2, int(round(math.exp(0.8 * a * N))))
        pats = random_patterns(make_key(30, N), K, N, dtype=jnp.float64)
        cues = flip_fraction(make_key(31, N), pats[: min(K, 100)], rho)
        m = ExpDenseAM.fit(pats, {"model": {"name": "hopfield_2017", "beta": 1.0, "dynamics": "parallel1"}})
        res = m.recall(cues, make_key(32, N))
        fail_rates.append(float(jnp.mean(~jnp.all(res.state == pats[: min(K, 100)], axis=-1))))
    assert fail_rates[-1] <= fail_rates[0] + 0.05
