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


def test_q0_stratified_sample_kgrid_and_variant_groups(tmp_path):
    from hopfield_jax.core.data import stratified_sample
    from hopfield_jax.experiments.compare.capacity import _k_grid_for_model
    from hopfield_jax.experiments.run import ExperimentResult, _save_summary, build_report
    from hopfield_jax.models import default_test_config, list_models, select_variants

    # Stratified sample is deterministic, balanced, and without replacement
    y = np.repeat(np.arange(10, dtype=np.int32), 20)
    idx_a = stratified_sample(0, y, 50)
    idx_b = stratified_sample(0, y, 50)
    idx_c = stratified_sample(1, y, 50)
    assert np.array_equal(idx_a, idx_b)
    assert not np.array_equal(idx_a, idx_c)
    assert len(idx_a) == 50 and len(np.unique(idx_a)) == 50
    assert np.all(np.bincount(y[idx_a], minlength=10) == 5)

    # Default test config exists for every registered model
    for name in list_models():
        assert default_test_config(name)["model"]["name"] == name

    # Variant group selection
    cfg = {
        "models": [{"id": "a"}, {"id": "b"}, {"id": "c"}],
        "groups": {"sub": ["c", "a"]},
        "protocol": {
            "group": "sub",
            "k_grid": {
                "pairwise": {"k_min": 2, "per_N": 0.4},
                "poly": {"k_min": 2, "c": 4.0, "power_from_n": True, "cap": 5000},
                "exp": {"k_min": 2, "exp_alpha": 0.5, "cap": 5000},
            },
        },
    }
    assert [v["id"] for v in select_variants(cfg)] == ["c", "a"]

    # Config-driven K-grid scales by family
    k_pair = _k_grid_for_model(50, 8, {"family": "pairwise"}, cfg)
    k_poly = _k_grid_for_model(50, 8, {"family": "poly", "n": 3}, cfg)
    k_exp = _k_grid_for_model(20, 8, {"family": "exp"}, cfg)
    assert max(k_pair) == 20
    assert max(k_poly) == 5000
    assert max(k_exp) == 5000

    # Loud synthetic banner in REPORT.md
    res = ExperimentResult(id="img_test", tables={"t": [{"variant": "h82", "synthetic": True}]})
    _save_summary(tmp_path, "images", res, "abc123")
    report_txt = build_report(tmp_path).read_text(encoding="utf-8")
    assert "SYNTHETIC DATA" in report_txt


def test_q3_growth_models_mcnemar_and_metrics():
    from hopfield_jax.core.metrics import (
        all_fixed_fraction,
        exact_all_units,
        log_capacity_rate,
        one_step_error,
        separation_stats,
    )
    from hopfield_jax.core.stats import compare_growth_models, fit_exponential_law, mcnemar_exact

    # Exponential vs power-law recovery on noiseless synthetic curves
    Ns = np.array([12.0, 16.0, 20.0, 24.0, 28.0, 32.0])
    K_exp = 2.0 * np.exp(0.35 * Ns)
    _, alpha_hat, _, r2 = fit_exponential_law(Ns, K_exp)
    assert abs(alpha_hat - 0.35) < 1e-9 and abs(r2 - 1.0) < 1e-9
    assert abs(log_capacity_rate(Ns, K_exp) - 0.35) < 1e-9

    cmp_exp = compare_growth_models(Ns, K_exp, n_boot=200)
    assert cmp_exp["preferred"] == "exponential"
    assert cmp_exp["delta_aic_power_minus_exp"] >= 4.0

    K_pow = 0.5 * (Ns ** 2.0)
    cmp_pow = compare_growth_models(Ns, K_pow, n_boot=200)
    assert cmp_pow["preferred"] == "power"
    assert cmp_pow["delta_aic_power_minus_exp"] <= -4.0

    # Exact McNemar
    assert mcnemar_exact(0, 0) == 1.0
    assert abs(mcnemar_exact(0, 10) - (2.0 * (0.5 ** 10))) < 1e-12

    # Metrics
    t = jnp.array([[1.0, -1.0, 1.0], [-1.0, -1.0, 1.0]])
    o = jnp.array([[1.0, -1.0, 1.0], [1.0, 1.0, -1.0]])  # row 1 is complement, not exact_all_units
    assert jnp.array_equal(exact_all_units(o, t), jnp.array([True, False]))
    assert all_fixed_fraction(jnp.array([[True, True], [True, False]])) == 0.5
    assert float(one_step_error(jnp.array([[1.0, 0.0]]), jnp.array([[1.0, 3.0]]))[0]) == 3.0
    sep = separation_stats(jnp.array([[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, -1.0, -1.0]]))
    assert sep["min"] == 4.0 and sep["mean"] == 4.0


def test_q5_occlude_square_and_dataset_archive(tmp_path):
    from hopfield_jax.core.data import dataset_meta, load_dataset, save_prepared_dataset
    from hopfield_jax.core.patterns import occlude_square

    # occlude_square hides exactly side^2 pixels per image
    imgs = random_patterns(make_key(50), 4, 28 * 28)
    cues, mask = occlude_square(make_key(51), imgs, side=7, shape=(28, 28), fill=-1.0)
    assert cues.shape == imgs.shape and mask.shape == imgs.shape
    assert jnp.all(jnp.sum(~mask, axis=1) == 49)
    assert jnp.all(cues[~mask] == -1.0)
    assert jnp.all(cues[mask] == imgs[mask])

    # save_prepared_dataset -> load_dataset + dataset_meta round-trip on tiny fake archive
    x_tr = np.random.default_rng(0).uniform(0, 1, size=(20, 16)).astype(np.float32)
    y_tr = np.repeat(np.arange(10, dtype=np.int32), 2)
    x_te = np.random.default_rng(1).uniform(0, 1, size=(10, 16)).astype(np.float32)
    y_te = np.arange(10, dtype=np.int32)
    npz_p, meta_p = save_prepared_dataset("fashion_mnist", x_tr, y_tr, x_te, y_te, tmp_path)
    assert npz_p.exists() and meta_p.exists()
    meta = dataset_meta("fashion_mnist", root=tmp_path)
    assert meta["name"] == "fashion_mnist" and isinstance(meta["sha256"], str) and len(meta["sha256"]) == 64
    lx_tr, ly_tr, lx_te, ly_te = load_dataset("fashion_mnist", root=tmp_path, allow_download=False)
    assert lx_tr.shape == (20, 16) and ly_te.shape == (10,)


def test_q7_cifar10_encoders():
    from hopfield_jax.core.data import encode_cifar10_grayscale, encode_cifar10_rgb3bit

    imgs = np.random.default_rng(7).uniform(0.0, 1.0, size=(4, 32, 32, 3)).astype(np.float32)
    g = encode_cifar10_grayscale(imgs)
    rgb = encode_cifar10_rgb3bit(imgs)
    assert g.shape == (4, 1024) and jnp.all((g == 1.0) | (g == -1.0))
    assert rgb.shape == (4, 9216) and jnp.all((rgb == 1.0) | (rgb == -1.0))
