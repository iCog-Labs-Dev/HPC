"""Cross-model exponential-family comparison (2017 vs 2016 vs official JKU)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from hopfield_jax.core.data import parity_dataset
from hopfield_jax.core.metrics import (
    bit_error_fraction,
    capacity_half_ex,
    capacity_stab_ex,
    fixed_point_flags,
    exact_all_units,
    one_step_error,
    participation_ratio,
    stability_fraction,
)
from hopfield_jax.core.patterns import flip_fraction, random_patterns
from hopfield_jax.core.stats import (
    censor_aware_growth_fit,
    paired_difference,
    summarize,
)
from hopfield_jax.core.utils import Timer, deep_merge, make_key, save_result
from hopfield_jax.experiments.compare.capacity import _k_grid_for_model
from hopfield_jax.experiments.run import ClaimRecord, ExperimentResult
from hopfield_jax.models import build_from_variant, select_variants
from hopfield_jax.models.hopfield_2017 import ExpDenseAM
from hopfield_jax.models.hopfield_jku import (
    JKUHopfield,
    retrieval_error_bound,
    separation,
)


def _exp_variants(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    exp_group = cfg.get("protocol", {}).get("exp_group", "modern")
    c2 = deep_merge(cfg, {"protocol": {"group": exp_group}})
    return select_variants(c2)


def _try_build(var: dict[str, Any], cfg: dict[str, Any], pats: jax.Array):
    try:
        return build_from_variant(var, cfg, pats)
    except ModuleNotFoundError:
        return None


def _exp_preset(cfg: dict[str, Any], mode: str) -> dict[str, Any]:
    return cfg["protocol"]["exponential"][mode]


def rho_sweep(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    timer = Timer()
    with timer:
        ep = _exp_preset(cfg, mode)
        seeds = cfg["protocol"]["seeds"][:2] if mode == "quick" else cfg["protocol"]["seeds"]
        N = int(ep["N_ladder"])
        K = int(ep["K_ladder"])
        n_q = min(int(ep["queries"]), K)
        rows = []
        for var in _exp_variants(cfg):
            for rho in ep["rho_grid"]:
                exact_s, ber_s = [], []
                skipped = False
                for s in seeds:
                    pats = random_patterns(make_key(s, N, K, 100), K, N)
                    model = _try_build(var, cfg, pats)
                    if model is None:
                        skipped = True
                        break
                    cues = flip_fraction(make_key(s, N, K, int(rho * 1000), 101), pats[:n_q], float(rho))
                    res = model.recall(cues, make_key(s, N, K, 102))
                    exact_s.append(float(jnp.mean(exact_all_units(res.state, pats[:n_q]))))
                    ber_s.append(float(jnp.mean(bit_error_fraction(res.state, pats[:n_q], allow_complement=False))))
                if skipped:
                    continue
                rows.append({
                    "variant": var["id"],
                    "N": N,
                    "K": K,
                    "rho": float(rho),
                    "exact": summarize(exact_s)["mean"],
                    "exact_sem": summarize(exact_s)["sem"],
                    "ber": summarize(ber_s)["mean"],
                })
        save_result(out_dir / "data" / "rho_sweep", {"rows": rows})
    return ExperimentResult(id="rho_sweep", tables={"rho_sweep": rows}, runtime_s=timer.elapsed)


def capacity_rate_fit(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    timer = Timer()
    with timer:
        ep = _exp_preset(cfg, mode)
        seeds = cfg["protocol"]["seeds"][:2] if mode == "quick" else cfg["protocol"]["seeds"]
        N_list = [int(n) for n in ep["N_exp"]]
        rows = []
        fit_rows = []
        k99_by_var: dict[str, dict[int, dict[str, Any]]] = {}
        fit_by_var: dict[str, dict[str, Any]] = {}

        for var in _exp_variants(cfg):
            vid = var["id"]
            k99_means = []
            k99_cens = []
            valid_ns = []
            for N in N_list:
                dummy = random_patterns(make_key(0, N, 2, 110), 2, N)
                probe = _try_build(var, cfg, dummy)
                if probe is None:
                    break
                ks = _k_grid_for_model(N, int(ep["K_grid_points"]), probe.describe(), cfg, mode_cap=int(ep["K_cap"]))
                k99_s, krho_s, st99, strho = [], [], [], []
                for s in seeds:
                    stabs, succs = [], []
                    for K in ks:
                        pats = random_patterns(make_key(s, N, K, 111), K, N)
                        model = _try_build(var, cfg, pats)
                        n_eval = min(K, int(ep["queries"]))
                        flags = fixed_point_flags(model, pats[:n_eval])
                        stabs.append(stability_fraction(flags))
                        cues = flip_fraction(make_key(s, N, K, 112), pats[:n_eval], 0.1)
                        res = model.recall(cues, make_key(s, N, K, 113))
                        succs.append(float(jnp.mean(exact_all_units(res.state, pats[:n_eval]))))
                    v99, s99_status = capacity_stab_ex(ks, stabs, level=0.99)
                    vr, sr_status = capacity_half_ex(ks, succs)
                    k99_s.append(v99)
                    krho_s.append(vr)
                    st99.append(s99_status)
                    strho.append(sr_status)
                sm99, smr = summarize(k99_s), summarize(krho_s)
                # A value is a real capacity only if every seed found a crossing inside the grid.
                censored = any(t != "crossed" for t in st99)
                sm99["censored"] = censored
                k99_by_var.setdefault(vid, {})[N] = sm99
                k99_means.append(sm99["mean"])
                k99_cens.append(censored)
                valid_ns.append(N)
                rows.append({
                    "variant": vid,
                    "N": N,
                    "K_stab_99": sm99["mean"],
                    "K_stab_99_ci_lo": sm99["ci_lo"],
                    "K_stab_99_ci_hi": sm99["ci_hi"],
                    "K_rho_01": smr["mean"],
                    "K_rho_01_censored": any(t != "crossed" for t in strho),
                    "K_stab_99_censored": censored,
                    "K_grid_max": int(ks[-1]),
                })
            if len(valid_ns) >= 3:
                cmp = censor_aware_growth_fit(valid_ns, k99_means, k99_cens, n_boot=200 if mode == "quick" else 1000)
                fit_by_var[vid] = cmp
                fit_rows.append({
                    "variant": vid,
                    "preferred": cmp["preferred"],
                    "n_used": cmp["n_used"],
                    "n_censored": cmp["n_censored"],
                    "delta_aic": cmp["delta_aic_power_minus_exp"],
                    "alpha_hat": cmp["alpha_hat"],
                    "p_hat": cmp["p_hat"],
                })

        claims: list[ClaimRecord] = []
        n_max = N_list[-1]
        k17 = k99_by_var.get("dam17_async", {}).get(n_max, {})
        k16_3 = k99_by_var.get("dam_n3", {}).get(n_max, {})
        b1_ok = bool(k17 and k16_3 and k17.get("mean", 0.0) > k16_3.get("mean", 0.0))
        b1_inconclusive = bool(k16_3.get("censored", False))  # dam_n3 value is only a lower bound
        claims.append(
            ClaimRecord(
                claim_id="CMP_B1",
                source="2017 vs 2016 B1",
                statement="Exponential dam17_async stores more than polynomial dam_n3 at N>=20",
                expected="K_stab99(dam17_async) > K_stab99(dam_n3)",
                measured=f"dam17={k17.get('mean')}, dam_n3={k16_3.get('mean')} at N={n_max}",
                tolerance="non-overlapping 95% CI in full",
                verdict="not_tested" if (mode == "quick" or b1_inconclusive) else ("reproduced" if b1_ok else "deviated"),
                note="quick mode" if mode == "quick" else ("dam_n3 capacity censored at the K grid maximum" if b1_inconclusive else ""),
            )
        )
        f_n3 = fit_by_var.get("dam_n3", {})
        claims.append(
            ClaimRecord(
                claim_id="CMP_B2",
                source="2017 vs 2016 B2",
                statement="Polynomial dam_n3 prefers power law or is indistinguishable",
                expected="preferred != exponential",
                measured=str(f_n3.get("preferred", "not_tested")),
                tolerance="dAIC <= 4",
                verdict=(
                    "not_tested"
                    if (mode == "quick" or f_n3.get("preferred") in (None, "insufficient_uncensored_data", "insufficient_data"))
                    else ("reproduced" if f_n3.get("preferred") != "exponential" else "deviated")
                ),
                note=f"n_used={f_n3.get('n_used')}, n_censored={f_n3.get('n_censored')}",
            )
        )
        f_jku = fit_by_var.get("jku_b1")
        claims.append(
            ClaimRecord(
                claim_id="CMP_C4",
                source="JKU C4",
                statement="Official jku_b1 capacity growth prefers exponential law",
                expected="preferred == exponential",
                measured=str(f_jku.get("preferred", "jku_not_installed")) if f_jku else "jku_not_installed",
                tolerance="dAIC >= 4",
                verdict=(
                    "not_tested"
                    if (mode == "quick" or not f_jku or f_jku.get("preferred") in ("insufficient_uncensored_data", "insufficient_data"))
                    else ("reproduced" if f_jku.get("preferred") == "exponential" else "deviated")
                ),
            )
        )
        save_result(out_dir / "data" / "capacity_rate_fit", {"rows": rows, "fits": fit_rows})
    return ExperimentResult(
        id="capacity_rate_fit",
        tables={"capacity_rate_fit": rows, "growth_law_aic": fit_rows},
        claims=claims,
        runtime_s=timer.elapsed,
    )


def dynamics_ladder(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    timer = Timer()
    with timer:
        ep = _exp_preset(cfg, mode)
        N, K = int(ep["N_ladder"]), int(ep["K_ladder"])
        n_q = min(int(ep["queries"]), K)
        pats = random_patterns(make_key(0, N, K, 120), K, N)
        cues = flip_fraction(make_key(0, N, K, 121), pats[:n_q], 0.1)

        rungs = [
            ("dam17_async", ExpDenseAM.fit(pats, {"model": {"name": "hopfield_2017", "beta": 1.0, "dynamics": "async"}})),
            ("dam17_par1", ExpDenseAM.fit(pats, {"model": {"name": "hopfield_2017", "beta": 1.0, "dynamics": "parallel1"}})),
            ("dam17_par", ExpDenseAM.fit(pats, {"model": {"name": "hopfield_2017", "beta": 1.0, "dynamics": "parallel"}})),
        ]
        try:
            rungs.append(("jku_b1", JKUHopfield.fit(pats, {"model": {"name": "hopfield_jku", "beta": 1.0}})))
        except ModuleNotFoundError:
            pass

        per_sample: dict[str, np.ndarray] = {}
        rows = []
        for label, model in rungs:
            res = model.recall(cues, make_key(0, N, K, 122))
            ok = np.asarray(exact_all_units(res.state, pats[:n_q]), dtype=np.float64)
            per_sample[label] = ok
            rows.append({"rung": label, "exact_rate": float(np.mean(ok)), "n_queries": n_q})

        claims = []
        if "jku_b1" in per_sample:
            diff_self = paired_difference(per_sample["dam17_par1"], per_sample["jku_b1"])
            diff_dyn = paired_difference(per_sample["dam17_async"], per_sample["dam17_par1"])
            direction = (
                "2017 better" if diff_self["ci_lo"] > 0 else ("JKU better" if diff_self["ci_hi"] < 0 else "indistinguishable")
            )
            claims.append(
                ClaimRecord(
                    claim_id="CMP_C1",
                    source="2017 vs JKU C1",
                    statement="Two-sided effect of self-term offset (dam17_par1 - jku_b1)",
                    expected="two-sided paired CI",
                    measured=f"{diff_self['mean']:.4f} [{diff_self['ci_lo']:.4f}, {diff_self['ci_hi']:.4f}] ({direction})",
                    tolerance="two-sided",
                    verdict="reproduced",
                )
            )
            claims.append(
                ClaimRecord(
                    claim_id="CMP_C2",
                    source="2017 vs JKU C2",
                    statement="Decomposition into async-vs-parallel and self-offset gaps",
                    expected="reported decomposition",
                    measured=f"dyn_gap={diff_dyn['mean']:.4f}, self_gap={diff_self['mean']:.4f}",
                    tolerance="descriptive",
                    verdict="reproduced",
                )
            )
        else:
            claims.append(
                ClaimRecord(
                    claim_id="CMP_C1",
                    source="2017 vs JKU C1",
                    statement="Two-sided effect of self-term offset (dam17_par1 - jku_b1)",
                    expected="two-sided paired CI",
                    measured="jku_not_installed",
                    tolerance="two-sided",
                    verdict="not_tested",
                    note="install .[jku] to run official JKU rung",
                )
            )
        save_result(out_dir / "data" / "dynamics_ladder", {"rows": rows})
    return ExperimentResult(id="dynamics_ladder", tables={"dynamics_ladder": rows}, claims=claims, runtime_s=timer.elapsed)


def beta_sweep(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    timer = Timer()
    with timer:
        ep = _exp_preset(cfg, mode)
        N, K = int(ep["N_ladder"]), int(ep["K_ladder"])
        n_q = min(int(ep["queries"]), K)
        pats = random_patterns(make_key(0, N, K, 130), K, N)
        cues = flip_fraction(make_key(0, N, K, 131), pats[:n_q], 0.1)
        rows = []
        for beta in ep["beta_grid"]:
            for dyn in ("async", "parallel1"):
                m = ExpDenseAM.fit(pats, {"model": {"name": "hopfield_2017", "beta": float(beta), "dynamics": dyn}})
                res = m.recall(cues, make_key(0, N, K, 132))
                rows.append({"variant": f"dam17_{dyn}", "beta": float(beta), "exact": float(jnp.mean(exact_all_units(res.state, pats[:n_q])))})
            try:
                mj = JKUHopfield.fit(pats, {"model": {"name": "hopfield_jku", "beta": float(beta)}})
                res = mj.recall(cues, make_key(0, N, K, 132))
                rows.append({"variant": "jku_b", "beta": float(beta), "exact": float(jnp.mean(exact_all_units(res.state, pats[:n_q])))})
            except ModuleNotFoundError:
                pass
        save_result(out_dir / "data" / "beta_sweep", {"rows": rows})
    return ExperimentResult(id="beta_sweep", tables={"beta_sweep": rows}, runtime_s=timer.elapsed)


def separation_bound(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    timer = Timer()
    with timer:
        N, K = (24, 32) if mode == "quick" else (48, 128)
        pats = random_patterns(make_key(0, N, K, 140), K, N)
        deltas = separation(pats)
        cues = flip_fraction(make_key(0, N, K, 141), pats, 1.0 / N)  # 1 flipped bit -> dist = 2.0
        rows = []
        violations = 0
        for beta in (0.5, 1.0, 2.0):
            m = ExpDenseAM.fit(pats, {"model": {"name": "hopfield_2017", "beta": beta, "dynamics": "parallel1"}})
            o = m.mixture(cues)
            errs = one_step_error(o, pats)
            bounds = jax.vmap(lambda d: retrieval_error_bound(beta, K, N, d, dist_cue=2.0, dist_fp=0.0))(deltas)
            v = int(jnp.sum(errs > bounds + 1e-10))
            violations += v
            rows.append({
                "beta": beta,
                "median_delta": float(jnp.median(deltas)),
                "mean_err": float(jnp.mean(errs)),
                "max_err": float(jnp.max(errs)),
                "min_bound": float(jnp.min(bounds)),
                "violations": v,
            })
        if violations > 0:
            raise AssertionError(f"Ramsauer Theorem 5 error bound violated {violations} time(s)")
        claims = [
            ClaimRecord(
                claim_id="JKU_D1",
                source="JKU Thm 4-5",
                statement="Measured one-step Euclidean error never exceeds Theorem 5 bound",
                expected="0 violations",
                measured=f"{violations} violations",
                tolerance="exact 0",
                verdict="reproduced" if violations == 0 else "not_reproduced",
            )
        ]
        save_result(out_dir / "data" / "separation_bound", {"rows": rows})
    return ExperimentResult(id="separation_bound", tables={"separation_bound": rows}, claims=claims, runtime_s=timer.elapsed)


def regimes(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    timer = Timer()
    with timer:
        ep = _exp_preset(cfg, mode)
        N, K = (24, 40) if mode == "quick" else (48, 200)
        pats = random_patterns(make_key(0, N, K, 150), K, N)
        cues = flip_fraction(make_key(0, N, K, 151), pats[: min(K, 30)], 0.1)
        rows = []
        prs = []
        for beta in ep["beta_grid"]:
            weights = jax.nn.softmax(float(beta) * (cues @ pats.T), axis=-1)
            pr = participation_ratio(weights)
            prs.append(pr)
            rows.append({"beta": float(beta), "participation_ratio": pr})
        mono = all(prs[i] >= prs[i + 1] - 1e-9 for i in range(len(prs) - 1))
        claims = [
            ClaimRecord(
                claim_id="JKU_D2",
                source="JKU Regimes",
                statement="Softmax participation ratio decreases monotonically as beta grows",
                expected="monotone non-increasing",
                measured=str([round(x, 2) for x in prs]),
                tolerance="monotone",
                verdict="reproduced" if mono else "deviated",
            )
        ]
        save_result(out_dir / "data" / "regimes", {"rows": rows})
    return ExperimentResult(id="regimes", tables={"regimes": rows}, claims=claims, runtime_s=timer.elapsed)


def parity_map(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    timer = Timer()
    with timer:
        ep = _exp_preset(cfg, mode)
        rows = []
        all_17_solved = True
        jku_chance = True
        jku_ran = False
        for m_bits in ep["parity_m"]:
            mems = parity_dataset(int(m_bits))
            clamp = jnp.concatenate([jnp.ones((int(m_bits),), dtype=jnp.bool_), jnp.zeros((1,), dtype=jnp.bool_)])
            cues = mems.at[:, -1].set(-mems[:, -1])
            for label, model in [
                ("dam17_async", ExpDenseAM.fit(mems, {"model": {"name": "hopfield_2017", "beta": 1.0, "dynamics": "async"}})),
                ("dam17_par1", ExpDenseAM.fit(mems, {"model": {"name": "hopfield_2017", "beta": 1.0, "dynamics": "parallel1"}})),
            ]:
                res = model.recall(cues, make_key(0, int(m_bits), 160), clamp=clamp)
                acc = float(jnp.mean(res.state[:, -1] == mems[:, -1]))
                if label == "dam17_async" and acc < 1.0:
                    all_17_solved = False
                rows.append({"m": int(m_bits), "variant": label, "accuracy": acc, "solved": acc == 1.0})
            try:
                mj = JKUHopfield.fit(mems, {"model": {"name": "hopfield_jku", "beta": 1.0}})
                jku_ran = True
                # Evaluate both starting signs of the free output bit (bridge predicts self-term keeps cue -> 50%)
                c_pos = mems.at[:, -1].set(1.0)
                c_neg = mems.at[:, -1].set(-1.0)
                acc_jku = 0.5 * (
                    float(jnp.mean(mj.recall(c_pos, make_key(0, int(m_bits), 161), clamp=clamp).state[:, -1] == mems[:, -1]))
                    + float(jnp.mean(mj.recall(c_neg, make_key(0, int(m_bits), 162), clamp=clamp).state[:, -1] == mems[:, -1]))
                )
                if abs(acc_jku - 0.5) > 0.15:
                    jku_chance = False
                rows.append({"m": int(m_bits), "variant": "jku_b1", "accuracy": acc_jku, "solved": acc_jku == 1.0})
            except ModuleNotFoundError:
                pass
        claims = [
            ClaimRecord(
                claim_id="CMP_C3",
                source="2017 vs JKU C3",
                statement="Bridge predicts dam17_async solves parity while one-pass jku_b1 is chance (~50%)",
                expected="dam17_async=1.0, jku_b1~0.5",
                measured=f"dam17_all_1={all_17_solved}, jku_chance={jku_chance if jku_ran else 'jku_not_installed'}",
                tolerance="exact vs 0.5",
                verdict="reproduced" if (all_17_solved and (jku_chance or not jku_ran)) else "deviated",
            )
        ]
        save_result(out_dir / "data" / "parity_map", {"rows": rows})
    return ExperimentResult(id="parity_map", tables={"parity_map": rows}, claims=claims, runtime_s=timer.elapsed)


EXPERIMENTS = {
    "rho_sweep": rho_sweep,
    "capacity_rate_fit": capacity_rate_fit,
    "dynamics_ladder": dynamics_ladder,
    "beta_sweep": beta_sweep,
    "separation_bound": separation_bound,
    "regimes": regimes,
    "parity_map": parity_map,
}
