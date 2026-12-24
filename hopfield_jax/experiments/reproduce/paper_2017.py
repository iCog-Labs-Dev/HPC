"""Reproduction of Demircigil et al. (2017) claims (J. Stat. Phys., arXiv:1702.01929)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from hopfield_jax.core.metrics import (
    all_fixed_fraction,
    basin_radius,
    capacity_half_ex,
    capacity_stab_ex,
    fixed_point_flags,
    exact_all_units,
    recalled,
    stability_fraction,
)
from hopfield_jax.core.patterns import flip_fraction, random_patterns, random_states
from hopfield_jax.core.stats import (
    censor_aware_growth_fit,
    decreasing_trend_test,
    paired_difference,
    summarize,
    wilson_interval,
)
from hopfield_jax.core.utils import Timer, get_preset, make_key, save_result
from hopfield_jax.experiments.run import ClaimRecord, ExperimentResult
from hopfield_jax.models.hopfield_1982 import Hopfield1982
from hopfield_jax.models.hopfield_2017 import (
    ExpDenseAM,
    alpha_bound,
    tensor_rule_step,
)


def thm13_one_step(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    p = get_preset(cfg, "thm13_one_step", mode)
    timer = Timer()
    with timer:
        rows = []
        seeds = list(p["seeds"])
        c_list = list(p["c_list"])
        rho_trends: dict[float, dict[str, Any]] = {}

        for rho in p["rho_list"]:
            a_rho = alpha_bound(float(rho))
            n_vals_08, fails_08, trials_08 = [], [], []
            for N in p["N_list"]:
                for c in c_list:
                    K = max(2, int(round(math.exp(float(c) * a_rho * float(N)))))
                    per_seed_succ = []
                    for s in seeds:
                        pats = random_patterns(make_key(s, N, K, int(rho * 1000)), K, N)
                        n_q = min(int(p["trials"]), K)
                        cues = flip_fraction(make_key(s, N, K, int(rho * 1000), 1), pats[:n_q], float(rho))
                        m = ExpDenseAM.fit(pats, {**cfg, "model": {**cfg["model"], "dynamics": "parallel1", "beta": 1.0}})
                        res = m.recall(cues, make_key(s, N, K, 2))
                        per_seed_succ.append(float(jnp.mean(exact_all_units(res.state, pats[:n_q]))))
                    sm = summarize(per_seed_succ)
                    n_q_cell = min(int(p["trials"]), K)
                    fails_cell = int(sum(round((1.0 - x) * n_q_cell) for x in per_seed_succ))
                    trials_cell = int(n_q_cell * len(per_seed_succ))
                    rows.append({
                        "rho": float(rho),
                        "N": int(N),
                        "c": float(c),
                        "K": K,
                        "exact_one_step": sm["mean"],
                        "sem": sm["sem"],
                        "p_fail": 1.0 - sm["mean"],
                        "fails": fails_cell,
                        "trials": trials_cell,
                        "per_seed": per_seed_succ,
                    })
                    if abs(float(c) - 0.8) < 1e-9:
                        n_vals_08.append(float(N))
                        fails_08.append(fails_cell)
                        trials_08.append(trials_cell)
            if len(n_vals_08) >= 3:
                # Exact failure counts with a one-sided trend test; zero failures everywhere counts as supported.
                rho_trends[float(rho)] = decreasing_trend_test(n_vals_08, fails_08, trials_08)

        if mode == "quick":
            verdict = "not_tested"
            note = "quick mode smoke test; A1 requires full N_list and 5 seeds"
        else:
            ok = bool(rho_trends) and all(t["supported"] for t in rho_trends.values())
            informative = sum(1 for t in rho_trends.values() if t["any_failures"])
            verdict = "reproduced" if ok else "deviated"
            note = (
                f"{informative}/{len(rho_trends)} rho values had at least one failure; "
                "rho values without failures are supported but uninformative about the trend"
            )
        claims = [
            ClaimRecord(
                claim_id="2017_A1",
                source="2017 Thm 1.3",
                statement="Below alpha(rho), the one-parallel-step failure rate decreases with N (or is zero)",
                expected="no failures, or a significant decrease of failures with N, for each rho at c=0.8",
                measured=str({
                    k: ("no failures" if not v["any_failures"] else f"z={v['z']:.2f}, p={v['p_one_sided']:.3g}")
                    for k, v in rho_trends.items()
                }),
                tolerance="one-sided Cochran-Armitage p < 0.05",
                verdict=verdict,
                note=note,
            )
        ]
        save_result(out_dir / "data" / "thm13_one_step", {"rows": rows, "rho_trends": rho_trends})
    return ExperimentResult(id="thm13_one_step", tables={"thm13_one_step": rows}, claims=claims, runtime_s=timer.elapsed)


def remark14_all_fixed(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    p = get_preset(cfg, "remark14_all_fixed", mode)
    timer = Timer()
    with timer:
        rows = []
        c08_probs = []
        for N in p["N_list"]:
            for c in p["c_list"]:
                K = max(2, int(round(2.0 ** (0.5 * float(c) * float(N)))))
                all_fixed_draws = []
                for d in range(int(p["draws"])):
                    pats = random_patterns(make_key(d, N, K, 14), K, N)
                    m = ExpDenseAM.fit(pats, {**cfg, "model": {**cfg["model"], "dynamics": "parallel1", "beta": 1.0}})
                    # Check all K patterns in one chunked parallel step: fixed iff parallel_step(pats) == pats
                    nxt, _ = m.parallel_step(pats)
                    flags = jnp.all(nxt == pats, axis=-1)
                    all_fixed_draws.append(all_fixed_fraction(flags))
                k_ok = int(round(sum(all_fixed_draws)))
                n_tot = len(all_fixed_draws)
                prob = k_ok / max(1, n_tot)
                lo, hi = wilson_interval(k_ok, n_tot)
                rows.append({
                    "N": int(N),
                    "c": float(c),
                    "K": K,
                    "p_all_fixed": prob,
                    "ci_lo": lo,
                    "ci_hi": hi,
                })
                if abs(float(c) - 0.8) < 1e-9:
                    c08_probs.append(prob)
        if mode == "quick":
            verdict, note = "not_tested", "quick mode smoke test"
        else:
            non_dec = all(c08_probs[i] <= c08_probs[i + 1] + 0.02 for i in range(len(c08_probs) - 1))
            verdict = "reproduced" if (c08_probs and non_dec and c08_probs[-1] >= 0.9) else "deviated"
            note = ""
        claims = [
            ClaimRecord(
                claim_id="2017_A2",
                source="2017 Rem 1.4",
                statement="All K = 2^(0.4 N) patterns are simultaneous fixed points w.h.p.",
                expected="non-decreasing in N and >= 0.9 at largest N",
                measured=str([round(x, 3) for x in c08_probs]),
                tolerance=">= 0.9",
                verdict=verdict,
                note=note,
            )
        ]
        save_result(out_dir / "data" / "remark14_all_fixed", {"rows": rows})
    return ExperimentResult(id="remark14_all_fixed", tables={"remark14": rows}, claims=claims, runtime_s=timer.elapsed)


def capacity_rate(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    p = get_preset(cfg, "capacity_rate", mode)
    timer = Timer()
    with timer:
        N_list = [int(x) for x in p["N_list"]]
        seeds = list(p["seeds"])
        rho = float(p["rho"])
        n_q_cap = int(p["patterns_per_cell"])
        rows = []
        k99_means, krho_means = [], []
        k99_cens, krho_cens = [], []
        for N in N_list:
            max_k = min(200_000, max(10, int(round(math.exp(0.5 * N)))))
            ks = [int(v) for v in np.unique(np.round(np.geomspace(2, max_k, int(p["K_grid_points"]))).astype(int))]
            k99_s, krho_s, st99, strho = [], [], [], []
            for s in seeds:
                stabs, succs = [], []
                for K in ks:
                    pats = random_patterns(make_key(s, N, K, 30), K, N)
                    m = ExpDenseAM.fit(pats, {**cfg, "model": {**cfg["model"], "dynamics": "async", "beta": 1.0}})
                    n_eval = min(K, n_q_cap)
                    stabs.append(stability_fraction(fixed_point_flags(m, pats[:n_eval])))
                    cues = flip_fraction(make_key(s, N, K, 31), pats[:n_eval], rho)
                    res = m.recall(cues, make_key(s, N, K, 32))
                    succs.append(float(jnp.mean(exact_all_units(res.state, pats[:n_eval]))))
                v99, a99 = capacity_stab_ex(ks, stabs, level=0.99)
                vr, ar = capacity_half_ex(ks, succs)
                k99_s.append(v99)
                krho_s.append(vr)
                st99.append(a99)
                strho.append(ar)
            s99, srho = summarize(k99_s), summarize(krho_s)
            c99 = any(t != "crossed" for t in st99)
            cr = any(t != "crossed" for t in strho)
            k99_means.append(s99["mean"])
            krho_means.append(srho["mean"])
            k99_cens.append(c99)
            krho_cens.append(cr)
            rows.append({
                "N": N,
                "K_stab_99": s99["mean"],
                "K_stab_99_sem": s99["sem"],
                "K_rho": srho["mean"],
                "K_rho_sem": srho["sem"],
                "K_stab_99_censored": c99,
                "K_rho_censored": cr,
                "K_grid_max": int(ks[-1]),
                "proven_alpha_0": alpha_bound(0.0),
                "proven_alpha_rho": alpha_bound(rho),
            })

        n_boot = 300 if mode == "quick" else 1000
        fit_stab = censor_aware_growth_fit(N_list, k99_means, k99_cens, n_boot=n_boot)
        fit_rho = censor_aware_growth_fit(N_list, krho_means, krho_cens, n_boot=n_boot)
        if mode == "quick":
            verdict, note = "not_tested", "quick mode smoke test"
        elif fit_stab["preferred"] == "insufficient_uncensored_data":
            verdict = "not_tested"
            note = (
                f"only {fit_stab['n_used']} uncensored N (>= 4 needed): K_stab99 reached the K grid maximum "
                "for the others. Raise protocol K caps or shrink N_list; do not read this as a deviation."
            )
        else:
            ok = (
                fit_stab["delta_aic_power_minus_exp"] >= 4.0
                and fit_stab["alpha_ci"][0] > 0.0
            )
            verdict = "reproduced" if ok else "deviated"
            note = ""
        claims = [
            ClaimRecord(
                claim_id="2017_A3",
                source="2017 Thm 1.3",
                statement="Capacity is exponential in N rather than polynomial (Delta AIC >= 4)",
                expected="exponential preferred, alpha_hat CI > 0",
                measured=(
                    f"stab: dAIC={fit_stab['delta_aic_power_minus_exp']:.2f}, alpha={fit_stab['alpha_hat']:.3f}, "
                    f"n_used={fit_stab['n_used']}, n_censored={fit_stab['n_censored']}"
                ),
                tolerance="dAIC >= 4",
                verdict=verdict,
                note=note,
            )
        ]
        save_result(out_dir / "data" / "capacity_rate", {"rows": rows, "fit_stab": fit_stab, "fit_rho": fit_rho})
    return ExperimentResult(id="capacity_rate", tables={"capacity_rate": rows}, claims=claims, runtime_s=timer.elapsed)


def tensor_thm12(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    p = get_preset(cfg, "tensor_thm12", mode)
    timer = Timer()
    with timer:
        n_ord = int(p["n"])
        rows = []
        by_c: dict[float, list[float]] = {}
        for N in p["N_list"]:
            for c in p["c_list"]:
                K = max(2, int(round((float(N) ** (n_ord - 1)) / (float(c) * math.log(float(N))))))
                K = min(K, 50_000)
                ok_count = 0
                for t in range(int(p["trials"])):
                    pats = random_patterns(make_key(t, N, K, 12), K, N, dtype=jnp.float32)
                    out = tensor_rule_step(pats, pats[0:1], n=n_ord)
                    ok_count += int(bool(jnp.all(out[0] == pats[0])))
                prob = ok_count / max(1, int(p["trials"]))
                rows.append({"N": int(N), "c": float(c), "K": K, "p_stable": prob})
                by_c.setdefault(float(c), []).append(prob)
        c12 = by_c.get(12.0, [])
        c3 = by_c.get(3.0, [])
        consistent = bool(c12 and c3 and c12[-1] >= c3[-1])
        claims = [
            ClaimRecord(
                claim_id="2017_A4",
                source="2017 Thm 1.2",
                statement="Exploratory tensor-rule stability increases for c=12 vs c=3",
                expected="P(c=12) >= P(c=3) at largest N",
                measured=f"c12={c12}, c3={c3}",
                tolerance="exploratory",
                verdict="reproduced" if consistent else "deviated",
                note="exploratory asymptotic check",
            )
        ]
        save_result(out_dir / "data" / "tensor_thm12", {"rows": rows})
    return ExperimentResult(id="tensor_thm12", tables={"tensor_thm12": rows}, claims=claims, runtime_s=timer.elapsed)


def basin_vs_hopfield(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    p = get_preset(cfg, "basin_vs_hopfield", mode)
    timer = Timer()
    with timer:
        dists = np.linspace(0.0, 0.45, int(p["dist_points"]))
        seeds = list(p["seeds"])
        rows = []
        ratios_all = []
        for N in p["N_list"]:
            K = max(2, int(round(float(p["load"]) * float(N))))
            r82_s, r17a_s, r17p_s = [], [], []
            for s in seeds:
                pats = random_patterns(make_key(s, N, K, 50), K, N)
                m82 = Hopfield1982.fit(pats, {"model": {"name": "hopfield_1982"}})
                m17a = ExpDenseAM.fit(pats, {**cfg, "model": {**cfg["model"], "dynamics": "async", "beta": 1.0}})
                m17p = ExpDenseAM.fit(pats, {**cfg, "model": {**cfg["model"], "dynamics": "parallel1", "beta": 1.0}})
                for m, acc_list in [(m82, r82_s), (m17a, r17a_s), (m17p, r17p_s)]:
                    succ = []
                    for d in dists:
                        cues = flip_fraction(make_key(s, N, K, int(d * 1000), 51), pats, float(d))
                        res = m.recall(cues, make_key(s, N, K, 52))
                        succ.append(float(jnp.mean(recalled(res.state, pats, jnp.arange(K), thresh=0.95))))
                    acc_list.append(basin_radius(dists, succ, level=0.5))
            ratio_s = [a / max(b, 1e-9) for a, b in zip(r17a_s, r82_s) if np.isfinite(a) and np.isfinite(b)]
            ratios_all.extend(ratio_s)
            diff = paired_difference(r17a_s, r82_s)
            rows.append({
                "N": int(N),
                "K": K,
                "r50_h82": summarize(r82_s)["mean"],
                "r50_dam17_async": summarize(r17a_s)["mean"],
                "r50_dam17_par1": summarize(r17p_s)["mean"],
                "ratio_async_to_h82": float(np.mean(ratio_s)) if ratio_s else float("nan"),
                "paired_diff_ci_lo": diff["ci_lo"],
                "paired_diff_ci_hi": diff["ci_hi"],
            })
        mean_ratio = float(np.mean(ratios_all)) if ratios_all else float("nan")
        verdict = "not_tested" if mode == "quick" else ("reproduced" if mean_ratio >= 0.8 else "deviated")
        claims = [
            ClaimRecord(
                claim_id="2017_A5",
                source="2017 Basin",
                statement="dam17_async basin radius r50 >= 0.8 * r50(h82) at K=0.05N",
                expected="ratio >= 0.8",
                measured=f"{mean_ratio:.3f}",
                tolerance=">= 0.8",
                verdict=verdict,
                note="quick mode smoke test" if mode == "quick" else "",
            )
        ]
        save_result(out_dir / "data" / "basin_vs_hopfield", {"rows": rows})
    return ExperimentResult(id="basin_vs_hopfield", tables={"basin_vs_hopfield": rows}, claims=claims, runtime_s=timer.elapsed)


def beta_extension(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    p = get_preset(cfg, "beta_extension", mode)
    timer = Timer()
    with timer:
        N, K = int(p["N"]), int(p["K"])
        rho = float(p["rho"])
        n_q = min(int(p["queries"]), K)
        pats = random_patterns(make_key(0, N, K, 60), K, N)
        cues = flip_fraction(make_key(0, N, K, 61), pats[:n_q], rho)
        rows = []
        for beta in p["beta_list"]:
            m_a = ExpDenseAM.fit(pats, {**cfg, "model": {**cfg["model"], "dynamics": "async", "beta": float(beta)}})
            m_p = ExpDenseAM.fit(pats, {**cfg, "model": {**cfg["model"], "dynamics": "parallel1", "beta": float(beta)}})
            r_a = m_a.recall(cues, make_key(0, N, K, 62))
            r_p = m_p.recall(cues, make_key(0, N, K, 62))
            nxt, _ = m_p.parallel_step(pats[:n_q])
            rows.append({
                "beta": float(beta),
                "is_paper_beta": abs(float(beta) - 1.0) < 1e-9,
                "async_exact": float(jnp.mean(exact_all_units(r_a.state, pats[:n_q]))),
                "par1_exact": float(jnp.mean(exact_all_units(r_p.state, pats[:n_q]))),
                "stability": stability_fraction(jnp.all(nxt == pats[:n_q], axis=-1)),
            })
        save_result(out_dir / "data" / "beta_extension", {"rows": rows})
    return ExperimentResult(id="beta_extension", tables={"beta_extension": rows}, runtime_s=timer.elapsed)


def bridge_identity(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    p = get_preset(cfg, "bridge_identity", mode)
    timer = Timer()
    with timer:
        N, K = int(p["N"]), int(p["K"])
        pats = random_patterns(make_key(0, N, K, 70), K, N)
        S = random_states(make_key(0, N, K, 71), int(p["states"]), N)
        rows = []
        all_exact = True
        for beta in p["beta_list"]:
            m = ExpDenseAM.fit(pats, {**cfg, "model": {**cfg["model"], "dynamics": "parallel1", "beta": float(beta)}})
            s_closed, _ = m.parallel_step(S)
            s_direct = m.parallel_step_direct(S)
            exact = bool(jnp.array_equal(s_closed, s_direct))
            all_exact = all_exact and exact
            rows.append({"beta": float(beta), "states": int(p["states"]), "exact_match": exact})
        if not all_exact:
            raise AssertionError("Section 2.3 bridge_identity gate failed")
        save_result(out_dir / "data" / "bridge_identity", {"rows": rows})
    return ExperimentResult(id="bridge_identity", tables={"bridge_identity": rows}, runtime_s=timer.elapsed)


EXPERIMENTS = {
    "thm13_one_step": thm13_one_step,
    "remark14_all_fixed": remark14_all_fixed,
    "capacity_rate": capacity_rate,
    "tensor_thm12": tensor_thm12,
    "basin_vs_hopfield": basin_vs_hopfield,
    "beta_extension": beta_extension,
    "bridge_identity": bridge_identity,
}
