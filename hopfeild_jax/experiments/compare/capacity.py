"""Cross-model capacity, scaling, basin radius, outcome census, and damage robustness."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from hopfield_jax.core.metrics import (
    basin_radius,
    best_match,
    capacity_half,
    capacity_stab,
    recalled,
    spurious_fraction,
    stability_fraction,
)
from hopfield_jax.core.patterns import flip_fraction, random_patterns, random_states
from hopfield_jax.core.stats import fit_power_law, summarize
from hopfield_jax.core.utils import Timer, make_key, save_result
from hopfield_jax.experiments.run import ClaimRecord, ExperimentResult, plot_curve_with_ci
from hopfield_jax.models import build_from_variant


def _k_grid(N: int, n_points: int, variant_id: str) -> list[int]:
    max_k = max(4, int(N * 0.4)) if variant_id in {"h82", "h84_lam5", "h84_lam20", "dam_n2"} else max(10, int(N * 2.5))
    vals = np.unique(np.round(np.geomspace(2, max_k, n_points)).astype(int))
    return [int(v) for v in vals]


def stability_curve(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    timer = Timer()
    with timer:
        proto = cfg["protocol"]
        preset = proto["capacity"][mode]
        seeds = proto["seeds"][:2] if mode == "quick" else proto["seeds"]
        rows = []
        for var in cfg["models"]:
            vid = var["id"]
            for N in preset["N"]:
                ks = _k_grid(N, preset["K_grid_points"], vid)
                k99_seeds, k50_seeds = [], []
                for s in seeds:
                    stab_vals = []
                    for K in ks:
                        key_p = make_key(s, N, K, 0)
                        pats = random_patterns(key_p, K, N)
                        model = build_from_variant(var, cfg, pats)
                        flags = jax.vmap(model.is_fixed_point)(pats)
                        stab_vals.append(stability_fraction(flags))
                    k99_seeds.append(capacity_stab(ks, stab_vals, level=0.99))
                    k50_seeds.append(capacity_stab(ks, stab_vals, level=0.5))
                s99, s50 = summarize(k99_seeds), summarize(k50_seeds)
                rows.append({"variant": vid, "N": N, "K_stab_99": s99["mean"], "K_stab_50": s50["mean"]})
        save_result(out_dir / "data" / "stability_curve", {"rows": rows})
    return ExperimentResult(id="stability_curve", tables={"stability": rows}, runtime_s=timer.elapsed)


def random_start_curve(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    timer = Timer()
    claims: list[ClaimRecord] = []
    with timer:
        proto = cfg["protocol"]
        preset = proto["capacity"][mode]
        seeds = proto["seeds"][:2] if mode == "quick" else proto["seeds"]
        rows = []
        dam2_states, h82_states = None, None
        for var in cfg["models"]:
            vid = var["id"]
            for N in preset["N"]:
                ks = _k_grid(N, preset["K_grid_points"], vid)
                khalf_seeds = []
                for s in seeds:
                    succ_vals = []
                    for K in ks:
                        pats = random_patterns(make_key(s, N, K, 0), K, N)
                        starts = random_states(make_key(s, N, K, 0, 1), preset["starts"], N)
                        model = build_from_variant(var, cfg, pats)
                        res = model.recall(starts, make_key(s, N, K, 0, 2))
                        _, _, abs_ov = best_match(res.state, pats)
                        succ_vals.append(float(jnp.mean(abs_ov >= 1.0 - 1e-9)))
                        if N == preset["N"][0] and K == ks[0] and s == seeds[0]:
                            if vid == "h82":
                                h82_states = np.asarray(res.state)
                            elif vid == "dam_n2":
                                dam2_states = np.asarray(res.state)
                    khalf_seeds.append(capacity_half(ks, succ_vals))
                sm = summarize(khalf_seeds)
                rows.append({"variant": vid, "N": N, "K_half": sm["mean"], "sem": sm["sem"]})

        if h82_states is not None and dam2_states is not None:
            exact = bool(np.array_equal(h82_states, dam2_states))
            claims.append(
                ClaimRecord(
                    claim_id="V3_n2_equiv",
                    source="2016 V3",
                    statement="dam_n2 and h82 produce identical outcomes input by input",
                    expected="exact match",
                    measured="exact" if exact else "mismatch",
                    tolerance="exact",
                    verdict="reproduced" if exact else "not_reproduced",
                )
            )
        save_result(out_dir / "data" / "random_start_curve", {"rows": rows})
    return ExperimentResult(id="random_start_curve", tables={"K_half": rows}, claims=claims, runtime_s=timer.elapsed)


def corrupted_start_curve(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    timer = Timer()
    with timer:
        proto = cfg["protocol"]
        preset = proto["capacity"][mode]
        N = preset["N"][0]
        K = max(4, int(0.1 * N))
        thresh = float(proto["success"]["threshold"])
        rows = []
        for var in cfg["models"]:
            pats = random_patterns(make_key(0, N, K, 0), K, N)
            model = build_from_variant(var, cfg, pats)
            for corr in proto["corruption"]:
                cues = flip_fraction(make_key(0, N, K, int(corr * 100), 1), pats, corr)
                res = model.recall(cues, make_key(0, N, K, 0, 2))
                rec = recalled(res.state, pats, jnp.arange(K), thresh=thresh)
                rows.append({"variant": var["id"], "N": N, "K": K, "corruption": corr, "retrieval": float(jnp.mean(rec))})
        save_result(out_dir / "data" / "corrupted_start_curve", {"rows": rows})
    return ExperimentResult(id="corrupted_start_curve", tables={"corrupted_retrieval": rows}, runtime_s=timer.elapsed)


def scaling_fit(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    res = random_start_curve(cfg, mode, out_dir)
    rows_in = res.tables["K_half"]
    by_var: dict[str, tuple[list[float], list[float]]] = {}
    for r in rows_in:
        by_var.setdefault(r["variant"], ([], []))
        by_var[r["variant"]][0].append(float(r["N"]))
        by_var[r["variant"]][1].append(float(r["K_half"]))
    fit_rows = []
    for vid, (ns, ks) in by_var.items():
        c, p, se, r2 = fit_power_law(ns, ks)
        fit_rows.append({"variant": vid, "c": c, "exponent_p": p, "p_stderr": se, "r2": r2})
    save_result(out_dir / "data" / "scaling_fit", {"rows": fit_rows})
    return ExperimentResult(id="scaling_fit", tables={"power_law_fit": fit_rows}, runtime_s=res.runtime_s)


def outcome_census(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    timer = Timer()
    with timer:
        proto = cfg["protocol"]
        preset = proto["capacity"][mode]
        N = preset["N"][0]
        K = max(4, int(0.12 * N))
        thresh = float(proto["success"]["threshold"])
        pats = random_patterns(make_key(0, N, K, 0), K, N)
        starts = random_states(make_key(0, N, K, 0, 1), preset["starts"], N)
        rows = []
        for var in cfg["models"]:
            model = build_from_variant(var, cfg, pats)
            res = model.recall(starts, make_key(0, N, K, 0, 2))
            _, signed, abs_ov = best_match(res.state, pats)
            mem = float(jnp.mean(signed >= thresh))
            comp = float(jnp.mean(signed <= -thresh))
            spur = spurious_fraction(res.state, pats, res.converged, thresh=thresh)
            conv = float(jnp.mean(res.converged))
            rows.append({"variant": var["id"], "memory": mem, "complement": comp, "spurious": spur, "converged": conv})
        save_result(out_dir / "data" / "outcome_census", {"rows": rows})
    return ExperimentResult(id="outcome_census", tables={"census": rows}, runtime_s=timer.elapsed)


def basin_curves(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    timer = Timer()
    with timer:
        proto = cfg["protocol"]
        preset = proto["capacity"][mode]
        N = preset["N"][0]
        K = max(4, int(0.08 * N))
        dists = np.linspace(0.0, 0.45, 7 if mode == "quick" else 10)
        thresh = float(proto["success"]["threshold"])
        pats = random_patterns(make_key(0, N, K, 0), K, N)
        rows = []
        series = {}
        for var in cfg["models"]:
            model = build_from_variant(var, cfg, pats)
            succ = []
            for d in dists:
                cues = flip_fraction(make_key(0, N, K, int(d * 1000), 1), pats, float(d))
                res = model.recall(cues, make_key(0, N, K, 0, 2))
                succ.append(float(jnp.mean(recalled(res.state, pats, jnp.arange(K), thresh=thresh))))
            r50 = basin_radius(dists, succ, level=0.5)
            rows.append({"variant": var["id"], "N": N, "K": K, "basin_r50": r50})
            s_arr = np.array(succ)
            series[var["id"]] = (s_arr, s_arr, s_arr)
        fig = plot_curve_with_ci(
            dists, series, xlabel="Corruption fraction", ylabel="Retrieval rate",
            title=f"Basin curves (N={N}, K={K})", out_path=out_dir / "figures" / "basin_curves.png"
        )
        save_result(out_dir / "data" / "basin_curves", {"rows": rows})
    return ExperimentResult(id="basin_curves", tables={"basin_r50": rows}, figures=[fig], runtime_s=timer.elapsed)


def damage_robustness(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    timer = Timer()
    with timer:
        proto = cfg["protocol"]
        preset = proto["capacity"][mode]
        N = preset["N"][0]
        K = max(4, int(0.08 * N))
        fracs = [0.0, 0.2, 0.4, 0.6]
        pats = random_patterns(make_key(0, N, K, 0), K, N)
        cues = flip_fraction(make_key(0, N, K, 10, 1), pats, 0.1)
        rows = []
        for var in cfg["models"]:
            base_model = build_from_variant(var, cfg, pats)
            for frac in fracs:
                k_d = make_key(0, N, K, int(frac * 100), 9)
                if hasattr(base_model, "T"):
                    mask = jax.random.bernoulli(k_d, 1.0 - frac, shape=base_model.T.shape)
                    sym = jnp.triu(mask, 1)
                    sym = sym | sym.T
                    damaged = replace(base_model, T=jnp.where(sym, base_model.T, 0.0))
                else:
                    mask = jax.random.bernoulli(k_d, 1.0 - frac, shape=base_model.xi.shape)
                    damaged = replace(base_model, xi=jnp.where(mask, base_model.xi, 0.0))
                res = damaged.recall(cues, make_key(0, N, K, 0, 2))
                rec = float(jnp.mean(recalled(res.state, pats, jnp.arange(K))))
                rows.append({"variant": var["id"], "damage_frac": frac, "retrieval": rec})
        save_result(out_dir / "data" / "damage_robustness", {"rows": rows})
    return ExperimentResult(id="damage_robustness", tables={"damage": rows}, runtime_s=timer.elapsed)


EXPERIMENTS = {
    "stability_curve": stability_curve,
    "random_start_curve": random_start_curve,
    "corrupted_start_curve": corrupted_start_curve,
    "scaling_fit": scaling_fit,
    "outcome_census": outcome_census,
    "basin_curves": basin_curves,
    "damage_robustness": damage_robustness,
}