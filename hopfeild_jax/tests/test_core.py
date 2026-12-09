"""Unit tests for hopfield_jax.core (patterns, dynamics, metrics, stats, data, utils)."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hopfield_jax.core.data import (
    binarize,
    class_balanced_batches,
    load_mnist,
    parity_dataset,
    to_pm1_labels,
    xor_dataset,
)
from hopfield_jax.core.dynamics import (
    AsyncSpec,
    async_run,
    batch_recall,
    euler_step,
    expeuler_step,
    heun_step,
    lyapunov_monotone,
    rk4_step,
    run_to_equilibrium,
)
from hopfield_jax.core.metrics import (
    basin_radius,
    best_match,
    capacity_half,
    capacity_stab,
    error_histogram,
    exact_recall,
    overlaps,
)
from hopfield_jax.core.patterns import (
    flip_bits,
    flip_fraction,
    from_01,
    hamming_distance,
    occlude,
    random_patterns,
    to_01,
)
from hopfield_jax.core.stats import bootstrap_ci, crossing_point, fit_power_law, wilson_interval
from hopfield_jax.core.utils import config_hash, deep_merge, load_config, make_key


def test_patterns_flip_and_coding():
    k = make_key(1)
    pats = random_patterns(k, 8, 50)
    assert jnp.all((pats == 1.0) | (pats == -1.0))
    assert abs(float(jnp.mean(pats))) < 0.3

    corrupted = flip_bits(make_key(2), pats, 7)
    assert jnp.all(hamming_distance(corrupted, pats) == 7)

    corrupted_f = flip_fraction(make_key(3), pats, 0.2)
    assert jnp.all(hamming_distance(corrupted_f, pats) == 10)

    cues, mask = occlude(make_key(4), pats, 0.3, fill=0.0)
    assert jnp.all(jnp.sum(~mask, axis=1) == 15)
    assert jnp.all(cues[~mask] == 0.0)

    assert jnp.all(from_01(to_01(pats)) == pats)
    assert jnp.array_equal(random_patterns(k, 8, 50), pats)


def test_async_driver_matches_python_reference():
    N = 12
    pats = random_patterns(make_key(5), 2, N)
    T = (pats.T @ pats).at[jnp.diag_indices(N)].set(0.0)
    spec = AsyncSpec(
        init_cache=lambda s: T @ s,
        site_gap=lambda s, h, i: h[i],
        update_cache=lambda s, h, i, new_si: h + T[:, i] * (new_si - s[i]),
    )
    s0 = flip_bits(make_key(6), pats[0], 3)
    run_key = make_key(7)
    res = async_run(spec, s0, run_key, max_sweeps=20)
    assert bool(res.converged)

    # Plain-Python reference with identical key splitting and permutation order
    s_ref = np.array(s0, dtype=np.float64)
    T_np = np.array(T, dtype=np.float64)
    k = run_key
    sweeps_ref = 0
    for _ in range(20):
        k, k_sweep = jax.random.split(k)
        order = np.array(jax.random.permutation(k_sweep, N))
        flips = 0
        for i in order:
            gap = float(T_np[i] @ s_ref)
            new_v = 1.0 if gap > 0 else (-1.0 if gap < 0 else s_ref[i])
            if new_v != s_ref[i]:
                s_ref[i] = new_v
                flips += 1
        sweeps_ref += 1
        if flips == 0:
            break
    assert np.array_equal(np.array(res.state), s_ref)
    assert int(res.steps) == sweeps_ref

    # Clamped unit never changes
    clamp = jnp.zeros((N,), dtype=jnp.bool_).at[0].set(True)
    res_cl = async_run(spec, s0, run_key, max_sweeps=20, clamp=clamp)
    assert float(res_cl.state[0]) == float(s0[0])

    # max_sweeps=1 on a state requiring flips returns converged=False
    res_short = async_run(spec, s0, run_key, max_sweeps=1)
    assert not bool(res_short.converged)

    # Chunked batch_recall equals unchunked
    cues = flip_bits(make_key(8), jnp.repeat(pats[:1], 10, axis=0), 3)
    r_full = batch_recall(spec, cues, make_key(9), max_sweeps=20, chunk=None)
    r_chunk = batch_recall(spec, cues, make_key(9), max_sweeps=20, chunk=3)
    assert jnp.array_equal(r_full.state, r_chunk.state)


def test_ode_integrators_orders_and_lyapunov():
    f = lambda u: -u
    u0 = jnp.array([1.0])
    t_end = 1.0
    exact = math.exp(-t_end)

    for step_fn, expected_order in [(euler_step, 1), (heun_step, 2), (rk4_step, 4)]:
        errs = []
        for n_steps in [20, 40]:
            dt = t_end / n_steps
            u = u0
            for _ in range(n_steps):
                u = step_fn(f, u, jnp.asarray(dt))
            errs.append(abs(float(u[0]) - exact))
        ratio = errs[0] / errs[1]
        assert abs(math.log2(ratio) - expected_order) < 0.15

    # Exponential Euler is exact for pure linear decay (drive = 0)
    u_exp = expeuler_step(lambda u: jnp.zeros_like(u), u0, jnp.asarray(t_end), tau=1.0)
    assert abs(float(u_exp[0]) - exact) < 1e-12

    xf, _, conv = run_to_equilibrium(f, u0, dt=0.05, t_max=30.0, tol=1e-6, integrator="rk4")
    assert bool(conv) and float(jnp.max(jnp.abs(xf))) < 1e-6

    assert bool(lyapunov_monotone(jnp.array([3.0, 2.0, 1.0, 1.0])))
    assert not bool(lyapunov_monotone(jnp.array([3.0, 2.0, 2.5, 1.0]), tol=1e-10))


def test_metrics_and_stats():
    xi = jnp.array([[1.0, 1.0, -1.0, -1.0], [1.0, -1.0, 1.0, -1.0]])
    s = jnp.array([[-1.0, -1.0, 1.0, 1.0]])  # complement of xi[0]
    ov = overlaps(s, xi)
    assert float(ov[0, 0]) == -1.0
    idx, signed, abs_ov = best_match(s, xi)
    assert int(idx[0]) == 0 and float(signed[0]) == -1.0 and float(abs_ov[0]) == 1.0
    assert bool(exact_recall(s, xi[:1])[0])

    ks = np.array([10, 20, 30, 40])
    assert abs(capacity_half(ks, np.array([1.0, 0.75, 0.25, 0.0])) - 25.0) < 1e-9
    assert math.isnan(capacity_half(ks, np.array([0.9, 0.8, 0.7, 0.6])))
    assert abs(capacity_stab(ks, np.array([1.0, 1.0, 0.5, 0.0]), level=0.99) - 20.2) < 1e-9
    assert abs(basin_radius(np.array([0.0, 0.2, 0.4]), np.array([1.0, 0.6, 0.2]), level=0.5) - 0.25) < 1e-9

    hist = error_histogram(jnp.array([0, 0, 2, 4]), N=4)
    assert int(jnp.sum(hist)) == 4

    lo, hi = wilson_interval(0, 10)
    assert lo == 0.0 and abs(hi - 0.2775) < 0.01
    b_lo, b_hi = bootstrap_ci(np.array([1.0, 2.0, 3.0, 4.0]), rng=np.random.default_rng(0))
    assert b_lo <= 2.5 <= b_hi

    xs = np.array([10.0, 20.0, 40.0, 80.0])
    c, p, _, r2 = fit_power_law(xs, 3.0 * xs**2)
    assert abs(c - 3.0) < 1e-9 and abs(p - 2.0) < 1e-9 and abs(r2 - 1.0) < 1e-9
    assert abs(crossing_point([0.0, 1.0], [1.0, 0.0], 0.5) - 0.5) < 1e-12


def test_data_and_utils(tmp_path):
    assert jnp.array_equal(binarize(jnp.array([0.2, 0.5, 0.8]), thresh=0.5), jnp.array([-1.0, -1.0, 1.0]))
    lbls = to_pm1_labels(jnp.array([0, 2]), n_classes=3)
    assert jnp.all(jnp.sum(lbls == 1.0, axis=1) == 1)

    y = np.repeat(np.arange(10, dtype=np.int32), 5)
    batches = class_balanced_batches(make_key(11), y, per_class=2, n_batches=3)
    assert batches.shape == (3, 20)
    for b in batches:
        counts = np.bincount(y[b], minlength=10)
        assert np.all(counts == 2)

    xor = xor_dataset()
    assert xor.shape == (4, 3) and jnp.all(xor[:, 2] == -xor[:, 0] * xor[:, 1])
    assert parity_dataset(4).shape == (16, 5)

    with pytest.raises(FileNotFoundError, match="MNIST not found"):
        load_mnist(root=tmp_path, allow_download=False)

    assert not jnp.array_equal(make_key(0, 1), make_key(0, 2))
    cfg_file = tmp_path / "c.yaml"
    cfg_file.write_text("a:\n  b: 1\n  c: [0]\n", encoding="utf-8")
    cfg = load_config(cfg_file, overrides=["a.b=3", "a.c=[1, 2]"])
    assert cfg["a"]["b"] == 3 and cfg["a"]["c"] == [1, 2]
    assert deep_merge({"a": {"x": 1, "y": 2}}, {"a": {"y": 9}}) == {"a": {"x": 1, "y": 9}}
    assert config_hash({"a": 1, "b": 2}) == config_hash({"b": 2, "a": 1})