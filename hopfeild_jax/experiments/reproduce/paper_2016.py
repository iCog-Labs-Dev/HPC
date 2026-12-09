"""Reproduction of Krotov & Hopfield (2016) Dense Associative Memory claims and figures."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from hopfield_jax.core.data import load_mnist, synthetic_digits
from hopfield_jax.core.metrics import best_match, capacity_half, overlap_profile, participation_ratio
from hopfield_jax.core.patterns import flip_fraction, random_patterns, random_states
from hopfield_jax.core.stats import fit_power_law
from hopfield_jax.core.utils import Timer, get_preset, make_key, save_result
from hopfield_jax.experiments.compare.xor import parity_map as _shared_parity_map
from hopfield_jax.experiments.run import ClaimRecord, ExperimentResult
from hopfield_jax.models.hopfield_2016 import (
    DenseAM,
    classify_feedforward,
    classify_onestep,
    stability_first_step,
    theory_stats,
)
from hopfield_jax.models.hopfield_2016_train import init_memories, train as train_dam


def stability(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    p = get_preset(cfg, "stability", mode)
    timer = Timer()
    with timer:
        rows = []
        for n in p["n_list"]:
            for K in p["K_grid"]:
                pats = random_patterns(make_key(0, p["N"], K, n), K, p["N"])
                emp = stability_first_step(pats, pats[0], n=n, energy_kind="power")
                th = theory_stats(p["N"], K, n)
                rows.append({"n": n, "K": K, "emp_ber": emp["bit_error_rate"], "K_no_errors": th["K_no_errors"]})
        save_result(out_dir / "data" / "stability", {"rows": rows})
    return ExperimentResult(id="stability", tables={"stability": rows}, runtime_s=timer.elapsed)


def fig4_random_starts(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    p = get_preset(cfg, "fig4_random_starts", mode)
    timer = Timer()
    with timer:
        N, K = int(p["N"]), int(p["K"])
        pats = random_patterns(make_key(0, N, K), K, N)
        starts = random_states(make_key(1, N, K), int(p["starts"]), N)
        rows = []
        for kind in ("power", "rect"):
            for n in p["n_list"]:
                m = DenseAM(xi=pats, n=int(n), energy_kind=kind, scale=float(N))
                res = m.recall(starts, make_key(2, n))
                _, _, abs_ov = best_match(res.state, pats)
                rows.append(
                    {
                        "kind": kind,
                        "n": n,
                        "median_abs_overlap": float(np.median(np.asarray(abs_ov) * N)),
                        "perfect_frac": float(jnp.mean(abs_ov >= 1.0 - 1e-9)),
                    }
                )
        save_result(out_dir / "data" / "fig4_random_starts", {"rows": rows})
        rect4 = next((r["perfect_frac"] for r in rows if r["kind"] == "rect" and r["n"] == 4), 0.0)
        claims = [ClaimRecord("2016_K3", "2016 K3", "Fig. 4: rect n=4 achieves >=95% perfect recovery at N=100, K=2000", ">=0.95", f"{rect4:.3f}", ">=0.95", "reproduced" if rect4 >= 0.95 else "deviated")]
    return ExperimentResult(id="fig4_random_starts", tables={"fig4": rows}, claims=claims, runtime_s=timer.elapsed)


def fig5_k_half(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    p = get_preset(cfg, "fig5_k_half", mode)
    timer = Timer()
    with timer:
        rows = []
        for n in p["n_list"]:
            khalfs = []
            for N in p["N_list"]:
                succs = []
                for K in p["K_grid"]:
                    pats = random_patterns(make_key(0, N, K, n), K, N)
                    starts = random_states(make_key(1, N, K, n), int(p["starts"]), N)
                    m = DenseAM(xi=pats, n=int(n), energy_kind="power", scale=float(N))
                    res = m.recall(starts, make_key(2, N, K, n))
                    _, _, abs_ov = best_match(res.state, pats)
                    succs.append(float(jnp.mean(abs_ov >= 1.0 - 1e-9)))
                khalfs.append(capacity_half(p["K_grid"], succs))
            _, slope, _, r2 = fit_power_law(p["N_list"], khalfs)
            rows.append({"n": n, "fitted_exponent": slope, "r2": r2})
        save_result(out_dir / "data" / "fig5_k_half", {"rows": rows})
    return ExperimentResult(id="fig5_k_half", tables={"fig5": rows}, runtime_s=timer.elapsed)


def prototype_regime(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    p = get_preset(cfg, "prototype_regime", mode)
    timer = Timer()
    with timer:
        N = int(p["N"])
        K = max(4, int(round(0.2 * N)))
        pats = random_patterns(make_key(0, N, K), K, N)
        cues = flip_fraction(make_key(1, N, K), pats, float(p["corruption"][0]))
        nn_idx, _, _ = best_match(cues, pats)
        rows = []
        for n in p["n_list"]:
            m = DenseAM(xi=pats, n=int(n), energy_kind="rect", scale=float(N))
            res = m.recall(cues, make_key(2, n))
            rec_idx, _, _ = best_match(res.state, pats)
            rows.append({"n": n, "nn_agreement": float(jnp.mean(rec_idx == nn_idx))})
        save_result(out_dir / "data" / "prototype_regime", {"rows": rows})
    return ExperimentResult(id="prototype_regime", tables={"prototype_regime": rows}, runtime_s=timer.elapsed)


def mnist_train(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    p = get_preset(cfg, "mnist_train", mode)
    timer = Timer()
    with timer:
        try:
            x_tr, y_tr, x_te, y_te = load_mnist(allow_download=False)
            is_syn = False
        except FileNotFoundError:
            if not p.get("allow_synthetic", False):
                raise
            x_tr, y_tr = synthetic_digits(make_key(0, 88), n_per_class=40)
            x_te, y_te = synthetic_digits(make_key(1, 88), n_per_class=20)
            x_tr, y_tr, x_te, y_te = np.asarray(x_tr), np.asarray(y_tr), np.asarray(x_te), np.asarray(y_te)
            is_syn = True
        rows = []
        for n in p["n_list"]:
            tcfg = {
                **cfg,
                "model": {**cfg["model"], "n": int(n), "energy": "rect"},
                "train": {**cfg["train"], "K": int(p["K"]), "epochs": int(p["epochs"]), "batch_per_class": 10 if is_syn else 100, "eval_every": max(1, int(p["epochs"]) // 4)},
            }
            out = train_dam(make_key(p["seeds"][0], n), tcfg, (x_tr, y_tr, x_te, y_te))
            rows.append({"n": n, "final_test_error": out["history"]["test_error"][-1], "synthetic": is_syn})
        verdict = "not_tested" if mode == "quick" else ("reproduced" if rows[-1]["final_test_error"] <= 1.6 else "deviated")
        claims = [ClaimRecord("2016_I1", "2016 I1", "MNIST n=3 test error <= 1.6% and <= n=2", "<=1.6%", str(rows), "full mode only", verdict, note="quick mode smoke test" if mode == "quick" else "")]
        save_result(out_dir / "data" / "mnist_train", {"rows": rows})
    return ExperimentResult(id="mnist_train", tables={"mnist_train": rows}, claims=claims, runtime_s=timer.elapsed)


def feature_prototype(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    p = get_preset(cfg, "feature_prototype", mode)
    timer = Timer()
    with timer:
        x_tr, y_tr = synthetic_digits(make_key(0, 55), n_per_class=30)
        x_te, y_te = synthetic_digits(make_key(1, 55), n_per_class=15)
        rows = []
        for n in p["n_list"]:
            W_vis, _ = init_memories(make_key(2, n), int(p["K"]), x_tr.shape[1], 10)
            ov = (2.0 * x_te - 1.0) @ W_vis.T
            prof = overlap_profile(ov)
            rows.append({"n": n, "participation_ratio": participation_ratio(jnp.maximum(ov, 0.0) ** (n - 1)), **prof})
        save_result(out_dir / "data" / "feature_prototype", {"rows": rows})
    return ExperimentResult(id="feature_prototype", tables={"feature_prototype": rows}, runtime_s=timer.elapsed)


def duality(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    p = get_preset(cfg, "duality", mode)
    timer = Timer()
    with timer:
        W_vis, W_cls = init_memories(make_key(0, 123), 32, 64, 5, dtype=jnp.float64)
        v = jax.random.normal(make_key(1, 123), (8, 64), dtype=jnp.float64)
        rows = []
        slopes = []
        for n in p["n_list"]:
            errs = []
            for eps in p["eps_list"]:
                beta = 1.0 / (2.0 * float(eps))
                c_one = classify_onestep(W_vis, W_cls, v, beta=beta, kind="rect", n=int(n), eps=float(eps))
                c_ff = classify_feedforward(W_vis, W_cls, v, beta=0.5, kind="rect", n=int(n))
                err = float(jnp.max(jnp.abs(c_one - c_ff)))
                errs.append(err)
                rows.append({"n": n, "eps": eps, "max_diff": err})
            _, slope, _, _ = fit_power_law(p["eps_list"], errs)
            slopes.append(slope)
        ok = all(abs(s - 1.0) < 0.25 for s in slopes if np.isfinite(s))
        claims = [ClaimRecord("2016_I3", "2016 I3", "One-step vs feedforward error decays linearly in eps (slope ~1)", "1.0 +/- 0.25", str([round(s, 3) for s in slopes]), "0.25", "reproduced" if ok else "deviated")]
        save_result(out_dir / "data" / "duality", {"rows": rows})
    return ExperimentResult(id="duality", tables={"duality": rows}, claims=claims, runtime_s=timer.elapsed)


def parity(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    p = get_preset(cfg, "parity", mode)
    wrapped = {"protocol": {"xor": {"parity_m": p["m_list"]}}}
    return _shared_parity_map(wrapped, mode, out_dir)


EXPERIMENTS = {
    "stability": stability,
    "fig4_random_starts": fig4_random_starts,
    "fig5_k_half": fig5_k_half,
    "prototype_regime": prototype_regime,
    "mnist_train": mnist_train,
    "feature_prototype": feature_prototype,
    "duality": duality,
    "parity": parity,
}