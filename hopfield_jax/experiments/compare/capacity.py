"""Cross-model capacity, scaling, basin radius, outcome census, and damage robustness."""

from __future__ import annotations

import math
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
    capacity_stab_ex,
    fixed_point_flags,
    recalled,
    spurious_fraction,
    stability_fraction,
)
from hopfield_jax.core.patterns import flip_fraction, random_patterns, random_states
from hopfield_jax.core.stats import compare_growth_models, fit_power_law, summarize
from hopfield_jax.core.utils import Timer, make_key, save_result
from hopfield_jax.experiments.run import ClaimRecord, ExperimentResult, plot_curve_with_ci
from hopfield_jax.models import build_from_variant, select_variants


def _k_grid_for_model(
    N: int,
    n_points: int,
    model_desc: dict[str, Any],
    cfg: dict[str, Any],
    mode_cap: int | None = None,
) -> list[int]:
    """Build a geometric K-grid driven by ``protocol.k_grid`` and model family (E3)."""
    kcfg = cfg.get("protocol", {}).get("k_grid", {})
    family = str(model_desc.get("family", "pairwise"))
    rule = kcfg.get(family, {})
    k_min = int(rule.get("k_min", 2))
    cap = int(rule.get("cap", 200_000))
    if mode_cap is not None:
        cap = min(cap, int(mode_cap))

    if family == "pairwise":
        per_n = float(rule.get("per_N", 0.4))
        max_k = max(4, int(round(per_n * N)))
    elif family == "poly":
        n_ord = int(model_desc.get("n", 3))
        c = float(rule.get("c", 4.0))
        power = max(1, n_ord - 1) if rule.get("power_from_n", True) else 1
        max_k = max(10, int(round(c * (N ** power))))
    elif family == "exp":
        alpha = float(rule.get("exp_alpha", 0.5))
        max_k = max(10, int(round(math.exp(min(alpha * N, 20.0)))))
    else:
        max_k = max(10, int(round(2.5 * N)))

    max_k = min(max_k, cap)
    max_k = max(k_min + 1, max_k)
    vals = np.unique(np.round(np.geomspace(k_min, max_k, int(n_points))).astype(int))
    return [int(v) for v in vals]


def _probe_desc(var: dict[str, Any], cfg: dict[str, Any], N: int) -> dict[str, Any]:
    dummy = random_patterns(make_key(0, N, 2, 999), 2, N)
    return build_from_variant(var, cfg, dummy).describe()


def stability_curve(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    timer = Timer()
    with timer:
        proto = cfg["protocol"]
        preset = proto["capacity"][mode]
        seeds = proto["seeds"][:2] if mode == "quick" else proto["seeds"]
        mode_cap = preset.get("K_cap")
        rows = []
        for var in select_variants(cfg):
            vid = var["id"]
            for N in preset["N"]:
                desc = _probe_desc(var, cfg, N)
                ks = _k_grid_for_model(N, preset["K_grid_points"], desc, cfg, mode_cap=mode_cap)
                k99_seeds, k50_seeds, st99 = [], [], []
                n_eval_cap = int(preset.get("stab_trials", 200))
                for s in seeds:
                    stab_vals = []
                    for K in ks:
                        key_p = make_key(s, N, K, 0)
                        pats = random_patterns(key_p, K, N)
                        model = build_from_variant(var, cfg, pats)
                        # Check a random subset: the full check is O(K^2 N) for the exponential family.
                        flags = fixed_point_flags(model, pats[: min(K, n_eval_cap)])
                        stab_vals.append(stability_fraction(flags))
                    v99, status99 = capacity_stab_ex(ks, stab_vals, level=0.99)
                    k99_seeds.append(v99)
                    st99.append(status99)
                    k50_seeds.append(capacity_stab(ks, stab_vals, level=0.5))
                s99, s50 = summarize(k99_seeds), summarize(k50_seeds)
                rows.append({
                    "variant": vid,
                    "N": N,
                    "K_stab_99": s99["mean"],
                    "K_stab_99_sem": s99["sem"],
                    "K_stab_99_censored_seeds": int(sum(t == "censored_high" for t in st99)),
                    "K_grid_max": int(ks[-1]),
                    "K_stab_50": s50["mean"],
                    "per_seed_99": k99_seeds,
                })
        save_result(out_dir / "data" / "stability_curve", {"rows": rows})
    return ExperimentResult(id="stability_curve", tables={"stability": rows}, runtime_s=timer.elapsed)


def random_start_curve(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    timer = Timer()
    claims: list[ClaimRecord] = []
    with timer:
        proto = cfg["protocol"]
        preset = proto["capacity"][mode]
        seeds = proto["seeds"][:2] if mode == "quick" else proto["seeds"]
        mode_cap = preset.get("K_cap")
        rows = []
        dam2_states, h82_states = None, None
        for var in select_variants(cfg):
            vid = var["id"]
            for N in preset["N"]:
                desc = _probe_desc(var, cfg, N)
                ks = _k_grid_for_model(N, preset["K_grid_points"], desc, cfg, mode_cap=mode_cap)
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
                rows.append({"variant": vid, "N": N, "K_half": sm["mean"], "sem": sm["sem"], "per_seed": khalf_seeds})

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
        seeds = proto["seeds"][:2] if mode == "quick" else proto["seeds"]
        thresh = float(proto["success"]["threshold"])
        rows = []
        for N in preset["N"]:
            K = max(4, int(0.1 * N))
            for var in select_variants(cfg):
                for corr in proto["corruption"]:
                    per_seed = []
                    for s in seeds:
                        pats = random_patterns(make_key(s, N, K, 0), K, N)
                        model = build_from_variant(var, cfg, pats)
                        cues = flip_fraction(make_key(s, N, K, int(corr * 100), 1), pats, corr)
                        res = model.recall(cues, make_key(s, N, K, 0, 2))
                        rec = recalled(res.state, pats, jnp.arange(K), thresh=thresh)
                        per_seed.append(float(jnp.mean(rec)))
                    sm = summarize(per_seed)
                    rows.append({
                        "variant": var["id"],
                        "N": N,
                        "K": K,
                        "corruption": corr,
                        "retrieval": sm["mean"],
                        "sem": sm["sem"],
                        "per_seed": per_seed,
                    })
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
        cmp = compare_growth_models(ns, ks, n_boot=200 if mode == "quick" else 1000)
        fit_rows.append({
            "variant": vid,
            "c": c,
            "exponent_p": p,
            "p_stderr": se,
            "r2": r2,
            "alpha_hat": cmp["alpha_hat"],
            "delta_aic": cmp["delta_aic_power_minus_exp"],
            "preferred": cmp["preferred"],
        })
    save_result(out_dir / "data" / "scaling_fit", {"rows": fit_rows})
    return ExperimentResult(id="scaling_fit", tables={"power_law_fit": fit_rows}, runtime_s=res.runtime_s)


def outcome_census(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    timer = Timer()
    with timer:
        proto = cfg["protocol"]
        preset = proto["capacity"][mode]
        seeds = proto["seeds"][:2] if mode == "quick" else proto["seeds"]
        thresh = float(proto["success"]["threshold"])
        rows = []
        for N in preset["N"]:
            K = max(4, int(0.12 * N))
            for var in select_variants(cfg):
                mems, comps, spurs, convs = [], [], [], []
                for s in seeds:
                    pats = random_patterns(make_key(s, N, K, 0), K, N)
                    starts = random_states(make_key(s, N, K, 0, 1), preset["starts"], N)
                    model = build_from_variant(var, cfg, pats)
                    res = model.recall(starts, make_key(s, N, K, 0, 2))
                    _, signed, _ = best_match(res.state, pats)
                    mems.append(float(jnp.mean(signed >= thresh)))
                    comps.append(float(jnp.mean(signed <= -thresh)))
                    spurs.append(spurious_fraction(res.state, pats, res.converged, thresh=thresh))
                    convs.append(float(jnp.mean(res.converged)))
                rows.append({
                    "variant": var["id"],
                    "N": N,
                    "K": K,
                    "memory": summarize(mems)["mean"],
                    "complement": summarize(comps)["mean"],
                    "spurious": summarize(spurs)["mean"],
                    "converged": summarize(convs)["mean"],
                    "per_seed_memory": mems,
                })
        save_result(out_dir / "data" / "outcome_census", {"rows": rows})
    return ExperimentResult(id="outcome_census", tables={"census": rows}, runtime_s=timer.elapsed)


def basin_curves(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    timer = Timer()
    with timer:
        proto = cfg["protocol"]
        preset = proto["capacity"][mode]
        seeds = proto["seeds"][:2] if mode == "quick" else proto["seeds"]
        dists = np.linspace(0.0, 0.45, 7 if mode == "quick" else 10)
        thresh = float(proto["success"]["threshold"])
        rows = []
        figures: list[str] = []
        for N in preset["N"]:
            K = max(4, int(0.08 * N))
            series = {}
            for var in select_variants(cfg):
                r50_seeds = []
                curves_seeds = []
                for s in seeds:
                    pats = random_patterns(make_key(s, N, K, 0), K, N)
                    model = build_from_variant(var, cfg, pats)
                    succ = []
                    for d in dists:
                        cues = flip_fraction(make_key(s, N, K, int(d * 1000), 1), pats, float(d))
                        res = model.recall(cues, make_key(s, N, K, 0, 2))
                        succ.append(float(jnp.mean(recalled(res.state, pats, jnp.arange(K), thresh=thresh))))
                    r50_seeds.append(basin_radius(dists, succ, level=0.5))
                    curves_seeds.append(succ)
                sm = summarize(r50_seeds)
                rows.append({
                    "variant": var["id"],
                    "N": N,
                    "K": K,
                    "basin_r50": sm["mean"],
                    "sem": sm["sem"],
                    "per_seed": r50_seeds,
                })
                arr = np.asarray(curves_seeds, dtype=np.float64)
                mean_c = np.mean(arr, axis=0)
                sem_c = np.std(arr, axis=0, ddof=1) / np.sqrt(arr.shape[0]) if arr.shape[0] > 1 else np.zeros_like(mean_c)
                series[var["id"]] = (mean_c, np.clip(mean_c - 1.96 * sem_c, 0.0, 1.0), np.clip(mean_c + 1.96 * sem_c, 0.0, 1.0))
            fig = plot_curve_with_ci(
                dists, series, xlabel="Corruption fraction", ylabel="Retrieval rate",
                title=f"Basin curves (N={N}, K={K})", out_path=out_dir / "figures" / f"basin_curves_N{N}.png"
            )
            figures.append(fig)
        save_result(out_dir / "data" / "basin_curves", {"rows": rows})
    return ExperimentResult(id="basin_curves", tables={"basin_r50": rows}, figures=figures, runtime_s=timer.elapsed)


def damage_robustness(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    timer = Timer()
    with timer:
        proto = cfg["protocol"]
        preset = proto["capacity"][mode]
        seeds = proto["seeds"][:2] if mode == "quick" else proto["seeds"]
        fracs = [0.0, 0.2, 0.4, 0.6]
        rows = []
        for N in preset["N"]:
            K = max(4, int(0.08 * N))
            for var in select_variants(cfg):
                for frac in fracs:
                    per_seed = []
                    for s in seeds:
                        pats = random_patterns(make_key(s, N, K, 0), K, N)
                        cues = flip_fraction(make_key(s, N, K, 10, 1), pats, 0.1)
                        base_model = build_from_variant(var, cfg, pats)
                        k_d = make_key(s, N, K, int(frac * 100), 9)
                        if hasattr(base_model, "T"):
                            mask = jax.random.bernoulli(k_d, 1.0 - frac, shape=base_model.T.shape)
                            sym = jnp.triu(mask, 1)
                            sym = sym | sym.T
                            damaged = replace(base_model, T=jnp.where(sym, base_model.T, 0.0))
                        else:
                            mask = jax.random.bernoulli(k_d, 1.0 - frac, shape=base_model.xi.shape)
                            damaged = replace(base_model, xi=jnp.where(mask, base_model.xi, 0.0))
                        res = damaged.recall(cues, make_key(s, N, K, 0, 2))
                        per_seed.append(float(jnp.mean(recalled(res.state, pats, jnp.arange(K)))))
                    sm = summarize(per_seed)
                    rows.append({
                        "variant": var["id"],
                        "N": N,
                        "damage_frac": frac,
                        "retrieval": sm["mean"],
                        "sem": sm["sem"],
                        "per_seed": per_seed,
                    })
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
