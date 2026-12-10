"""Reproduction of Hopfield (1982) claims and figures (PNAS 79:2554-2558)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from hopfield_jax.core.dynamics import detect_cycle
from hopfield_jax.core.metrics import best_match, error_histogram, exact_recall
from hopfield_jax.core.patterns import flip_bits, hamming_distance, random_patterns, random_states
from hopfield_jax.core.utils import Timer, get_preset, make_key, save_result
from hopfield_jax.experiments.run import ClaimRecord, ExperimentResult
from hopfield_jax.models.hopfield_1982 import Hopfield1982, noise_statistics, p_error_theory
from hopfield_jax.models.hopfield_1982_variants import (
    asymmetric,
    clipped,
    familiarity,
    glauber_recall,
    one_way,
    partial_storage,
    saturating,
    sequence_T,
    weight_damage,
)


def noise_theory(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    p = get_preset(cfg, "noise_theory", mode)
    timer = Timer()
    with timer:
        bers = []
        for t in range(p["trials"]):
            pats = random_patterns(make_key(t, p["N"], p["n"]), p["n"], p["N"])
            st = noise_statistics(pats, pats[0])
            bers.append(st["bit_error_rate"])
        emp = float(np.mean(bers))
        theo = p_error_theory(p["n"] / p["N"])
        verdict = "reproduced" if abs(emp - theo) <= max(0.01, 0.35 * theo) else "deviated"
        claims = [ClaimRecord("1982_B1", "1982 B1", "First-step bit-error rate matches Gaussian theory", f"{theo:.4f}", f"{emp:.4f}", "35%", verdict)]
        save_result(out_dir / "data" / "noise_theory", {"emp_ber": emp, "theory_ber": theo})
    return ExperimentResult(id="noise_theory", tables={"noise": [{"emp_ber": emp, "theory_ber": theo}]}, claims=claims, runtime_s=timer.elapsed)


def error_correction(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    p = get_preset(cfg, "error_correction", mode)
    timer = Timer()
    with timer:
        exact_rates = []
        for t in range(p["trials"]):
            pats = random_patterns(make_key(t, p["N"], p["n"]), p["n"], p["N"])
            m = Hopfield1982.fit(pats, cfg)
            res = m.recall(pats, make_key(t, 1))
            exact_rates.append(float(jnp.mean(exact_recall(res.state, pats))))
        rate = float(np.mean(exact_rates))
        claims = [ClaimRecord("1982_B2", "1982 B2", "Error-free fraction at N=100, n=10 >= 0.40", ">= 0.40 (~0.6)", f"{rate:.3f}", ">= 0.40", "reproduced" if rate >= 0.40 else "not_reproduced")]
        save_result(out_dir / "data" / "error_correction", {"exact_rate": rate})
    return ExperimentResult(id="error_correction", tables={"error_correction": [{"exact_rate": rate}]}, claims=claims, runtime_s=timer.elapsed)


def fig2_histograms(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    p = get_preset(cfg, "fig2_histograms", mode)
    timer = Timer()
    with timer:
        rows = []
        for n in p["n_list"]:
            errs = []
            for t in range(p["trials"]):
                pats = random_patterns(make_key(t, p["N"], n), n, p["N"])
                m = Hopfield1982.fit(pats, cfg)
                res = m.recall(pats, make_key(t, n, 2))
                errs.append(np.asarray(hamming_distance(res.state, pats)))
            all_errs = np.concatenate(errs)
            hist = np.asarray(error_histogram(jnp.asarray(all_errs), p["N"]))
            rows.append({"n": n, "exact_frac": float(hist[0] / len(all_errs)), "mean_err": float(np.mean(all_errs))})
        save_result(out_dir / "data" / "fig2_histograms", {"rows": rows})
        claims = [ClaimRecord("1982_B3", "1982 B3", "Fig. 2 error distribution transitions from exact (n=5) to bimodal (n=15)", "exact(5)>0.9", str(rows), "qualitative", "reproduced" if rows[0]["exact_frac"] > 0.9 else "not_reproduced")]
    return ExperimentResult(id="fig2_histograms", tables={"fig2": rows}, claims=claims, runtime_s=timer.elapsed)


def capacity_curve(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    p = get_preset(cfg, "capacity_curve", mode)
    timer = Timer()
    with timer:
        rows = []
        for N in p["N_list"]:
            for alpha in p["load_grid"]:
                K = max(2, int(round(alpha * N)))
                rates = []
                for t in range(p["trials"]):
                    pats = random_patterns(make_key(t, N, K), K, N)
                    m = Hopfield1982.fit(pats, cfg)
                    res = m.recall(pats, make_key(t, 3))
                    rates.append(float(jnp.mean(exact_recall(res.state, pats))))
                rows.append({"N": N, "alpha": alpha, "K": K, "exact_frac": float(np.mean(rates))})
        save_result(out_dir / "data" / "capacity_curve", {"rows": rows})
    return ExperimentResult(id="capacity_curve", tables={"capacity": rows}, runtime_s=timer.elapsed)


def random_starts(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    p = get_preset(cfg, "random_starts", mode)
    timer = Timer()
    with timer:
        pats = random_patterns(make_key(0, p["N"], p["n"]), p["n"], p["N"])
        m = Hopfield1982.fit(pats, cfg)
        starts = random_states(make_key(1, p["N"], p["n"]), p["trials"], p["N"])
        res = m.recall(starts, make_key(2, p["N"], p["n"]))
        _, _, abs_ov = best_match(res.state, pats)
        mem_frac = float(jnp.mean(abs_ov >= 1.0 - 1e-9))
        claims = [ClaimRecord("1982_B5", "1982 B5", "Random starts at N=30, n=5 mostly end in stored memories (~85%)", "~0.85 +/- 0.15", f"{mem_frac:.3f}", "+/-0.15", "reproduced" if mem_frac >= 0.70 else "deviated")]
        save_result(out_dir / "data" / "random_starts", {"mem_frac": mem_frac})
    return ExperimentResult(id="random_starts", tables={"random_starts": [{"mem_frac": mem_frac}]}, claims=claims, runtime_s=timer.elapsed)


def basin(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    p = get_preset(cfg, "basin", mode)
    timer = Timer()
    with timer:
        pats = random_patterns(make_key(0, p["N"], p["n"]), p["n"], p["N"])
        m = Hopfield1982.fit(pats, cfg)
        rows = []
        for d in p["distances"]:
            cues = flip_bits(make_key(d, 1), jnp.repeat(pats[:1], p["trials"], axis=0), d)
            res = m.recall(cues, make_key(d, 2))
            rate = float(jnp.mean(exact_recall(res.state, jnp.repeat(pats[:1], p["trials"], axis=0))))
            rows.append({"distance": d, "success": rate})
        save_result(out_dir / "data" / "basin", {"rows": rows})
    return ExperimentResult(id="basin", tables={"basin": rows}, runtime_s=timer.elapsed)


def asymmetric_exp(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    p = get_preset(cfg, "asymmetric", mode)
    timer = Timer()
    with timer:
        T = jax.random.uniform(make_key(0, p["N"]), (p["N"], p["N"]), minval=-1.0, maxval=1.0).at[jnp.diag_indices(p["N"])].set(0.0)
        m = Hopfield1982.from_weights(T)
        starts = random_states(make_key(1, p["N"]), p["trials"], p["N"])
        res = m.recall(starts, make_key(2, p["N"]))
        conv = float(jnp.mean(res.converged))
        save_result(out_dir / "data" / "asymmetric", {"converged": conv})
    return ExperimentResult(id="asymmetric", tables={"asymmetric": [{"converged": conv}]}, runtime_s=timer.elapsed)


def clipped_exp(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    p = get_preset(cfg, "clipped", mode)
    timer = Timer()
    with timer:
        rows = []
        for n in p["n_list"]:
            pats = random_patterns(make_key(n, p["N"]), n, p["N"])
            m_full = Hopfield1982.fit(pats, cfg)
            m_clip = clipped(pats)
            r_full = float(jnp.mean(exact_recall(m_full.recall(pats, make_key(n, 1)).state, pats)))
            r_clip = float(jnp.mean(exact_recall(m_clip.recall(pats, make_key(n, 1)).state, pats)))
            rows.append({"n": n, "full": r_full, "clipped": r_clip})
        save_result(out_dir / "data" / "clipped", {"rows": rows})
    return ExperimentResult(id="clipped", tables={"clipped": rows}, runtime_s=timer.elapsed)


def pm1_vs_01(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    p = get_preset(cfg, "pm1_vs_01", mode)
    timer = Timer()
    with timer:
        rows = []
        for n in p["n_list"]:
            pats = random_patterns(make_key(n, p["N"]), n, p["N"])
            m_pm1 = Hopfield1982.fit(pats, {**cfg, "model": {**cfg["model"], "coding": "pm1"}})
            m_01 = Hopfield1982.fit(pats, {**cfg, "model": {**cfg["model"], "coding": "01"}})
            r1 = float(jnp.mean(exact_recall(m_pm1.recall(pats, make_key(n, 1)).state, pats)))
            r0 = float(jnp.mean(exact_recall(m_01.recall(pats, make_key(n, 1)).state, pats)))
            rows.append({"n": n, "pm1": r1, "01": r0})
        save_result(out_dir / "data" / "pm1_vs_01", {"rows": rows})
    return ExperimentResult(id="pm1_vs_01", tables={"pm1_vs_01": rows}, runtime_s=timer.elapsed)


def saturating_exp(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    p = get_preset(cfg, "saturating", mode)
    timer = Timer()
    with timer:
        pats = random_patterns(make_key(0, p["N"], p["n_total"]), p["n_total"], p["N"])
        m = saturating(pats, limit=p["limit"])
        res = m.recall(pats, make_key(1, p["N"]))
        ok = np.asarray(exact_recall(res.state, pats))
        old_rate = float(np.mean(ok[: p["n_total"] // 2]))
        new_rate = float(np.mean(ok[p["n_total"] // 2 :]))
        save_result(out_dir / "data" / "saturating", {"old_rate": old_rate, "new_rate": new_rate})
    return ExperimentResult(id="saturating", tables={"saturating": [{"old_rate": old_rate, "new_rate": new_rate}]}, runtime_s=timer.elapsed)


def one_way_exp(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    p = get_preset(cfg, "one_way", mode)
    timer = Timer()
    with timer:
        pats = random_patterns(make_key(0, p["N"], p["n"]), p["n"], p["N"])
        rows = []
        for f in p["delete_fracs"]:
            m = one_way(pats, f, make_key(int(f * 100), 1))
            res = m.recall(pats, make_key(int(f * 100), 2))
            rows.append({"delete_frac": f, "exact_frac": float(jnp.mean(exact_recall(res.state, pats)))})
        save_result(out_dir / "data" / "one_way", {"rows": rows})
    return ExperimentResult(id="one_way", tables={"one_way": rows}, runtime_s=timer.elapsed)


def similar_memories(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    p = get_preset(cfg, "similar_memories", mode)
    timer = Timer()
    with timer:
        rows = []
        for d in p["distances"]:
            base = random_patterns(make_key(d, 0), p["n"] - 1, p["N"])
            near = flip_bits(make_key(d, 1), base[0], d)
            pats = jnp.concatenate([base, near[None, :]], axis=0)
            m = Hopfield1982.fit(pats, cfg)
            r0 = m.recall(pats[0], make_key(d, 2)).state[0]
            r1 = m.recall(pats[-1], make_key(d, 3)).state[0]
            rows.append({"distance": d, "final_dist": int(hamming_distance(r0, r1))})
        save_result(out_dir / "data" / "similar_memories", {"rows": rows})
    return ExperimentResult(id="similar_memories", tables={"similar_memories": rows}, runtime_s=timer.elapsed)


def familiarity_exp(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    p = get_preset(cfg, "familiarity", mode)
    timer = Timer()
    with timer:
        pats = random_patterns(make_key(0, p["N"], p["n"]), p["n"], p["N"])
        m = Hopfield1982.fit(pats, cfg)
        novel = random_states(make_key(1, p["N"]), p["n"], p["N"])
        fam_flips = [int(familiarity(m, pats[i], make_key(i, 2))) for i in range(p["n"])]
        nov_flips = [int(familiarity(m, novel[i], make_key(i, 3))) for i in range(p["n"])]
        row = {"mean_familiar_flips": float(np.mean(fam_flips)), "mean_novel_flips": float(np.mean(nov_flips))}
        save_result(out_dir / "data" / "familiarity", row)
    return ExperimentResult(id="familiarity", tables={"familiarity": [row]}, runtime_s=timer.elapsed)


def overload_exp(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    p = get_preset(cfg, "overload", mode)
    timer = Timer()
    with timer:
        pats = random_patterns(make_key(0, p["N"], p["n"]), p["n"], p["N"])
        m = Hopfield1982.fit(pats, cfg)
        novel = random_states(make_key(1, p["N"]), 20, p["N"])
        fam = float(np.mean([int(familiarity(m, pats[i], make_key(i, 4))) for i in range(20)]))
        nov = float(np.mean([int(familiarity(m, novel[i], make_key(i, 5))) for i in range(20)]))
        row = {"overload_familiar_flips": fam, "overload_novel_flips": nov}
        save_result(out_dir / "data" / "overload", row)
    return ExperimentResult(id="overload", tables={"overload": [row]}, runtime_s=timer.elapsed)


def partial_storage_exp(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    p = get_preset(cfg, "partial_storage", mode)
    timer = Timer()
    with timer:
        rows = []
        for k_each in p["k_list"]:
            pats = random_patterns(make_key(k_each, 0), 5, p["N"])
            m = partial_storage(pats, k_each, make_key(k_each, 1))
            res = m.recall(pats, make_key(k_each, 2))
            rows.append({"k_each": k_each, "exact_frac": float(jnp.mean(exact_recall(res.state, pats)))})
        save_result(out_dir / "data" / "partial_storage", {"rows": rows})
    return ExperimentResult(id="partial_storage", tables={"partial_storage": rows}, runtime_s=timer.elapsed)


def sequences_exp(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    p = get_preset(cfg, "sequences", mode)
    timer = Timer()
    with timer:
        pats = random_patterns(make_key(0, p["N"]), 5, p["N"])
        rows = []
        for A in p["A_list"]:
            m = sequence_T(pats, A=A)
            res = m.recall(pats[0], make_key(int(A * 10), 1), max_steps=10)
            idx, _, _ = best_match(res.state, pats)
            rows.append({"A": A, "final_pattern_idx": int(idx[0])})
        save_result(out_dir / "data" / "sequences", {"rows": rows})
    return ExperimentResult(id="sequences", tables={"sequences": rows}, runtime_s=timer.elapsed)


def clamping_exp(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    p = get_preset(cfg, "clamping", mode)
    timer = Timer()
    with timer:
        pats = random_patterns(make_key(0, p["N"], p["n"]), p["n"], p["N"])
        m = Hopfield1982.fit(pats, cfg)
        rows = []
        for frac in p["cue_fracs"]:
            k_keep = int(round(frac * p["N"]))
            clamp = jnp.arange(p["N"]) < k_keep
            cues = jnp.where(clamp[None, :], pats, -pats)
            r_cl = float(jnp.mean(exact_recall(m.recall(cues, make_key(k_keep, 1), clamp=clamp).state, pats)))
            r_un = float(jnp.mean(exact_recall(m.recall(cues, make_key(k_keep, 1)).state, pats)))
            rows.append({"cue_frac": frac, "clamped": r_cl, "unclamped": r_un})
        save_result(out_dir / "data" / "clamping", {"rows": rows})
    return ExperimentResult(id="clamping", tables={"clamping": rows}, runtime_s=timer.elapsed)


def sync_vs_async(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    p = get_preset(cfg, "sync_vs_async", mode)
    timer = Timer()
    with timer:
        pats = random_patterns(make_key(0, p["N"], p["n"]), p["n"], p["N"])
        m = Hopfield1982.fit(pats, cfg)
        starts = random_states(make_key(1, p["N"]), p["trials"], p["N"])
        periods = [detect_cycle(m.field, starts[i], max_steps=30)[0] for i in range(p["trials"])]
        two_cycles = float(np.mean([per == 2 for per in periods]))
        async_conv = float(jnp.mean(m.recall(starts, make_key(2, p["N"])).converged))
        row = {"sync_2cycle_frac": two_cycles, "async_converged": async_conv}
        save_result(out_dir / "data" / "sync_vs_async", row)
    return ExperimentResult(id="sync_vs_async", tables={"sync_vs_async": [row]}, runtime_s=timer.elapsed)


def temperature_exp(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    p = get_preset(cfg, "temperature", mode)
    timer = Timer()
    with timer:
        pats = random_patterns(make_key(0, p["N"], p["n"]), p["n"], p["N"])
        m = Hopfield1982.fit(pats, cfg)
        rows = []
        for temp in p["temps"]:
            states = glauber_recall(m, pats, temp=float(temp), key=make_key(int(temp * 10), 1), n_sweeps=15)
            rows.append({"temp": temp, "exact_frac": float(jnp.mean(exact_recall(states, pats)))})
        save_result(out_dir / "data" / "temperature", {"rows": rows})
    return ExperimentResult(id="temperature", tables={"temperature": rows}, runtime_s=timer.elapsed)


def weight_damage_exp(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    p = get_preset(cfg, "weight_damage", mode)
    timer = Timer()
    with timer:
        pats = random_patterns(make_key(0, p["N"], p["n"]), p["n"], p["N"])
        rows = []
        for f in p["frac_list"]:
            m = weight_damage(pats, float(f), make_key(int(f * 100), 1))
            res = m.recall(pats, make_key(int(f * 100), 2))
            rows.append({"damage_frac": f, "exact_frac": float(jnp.mean(exact_recall(res.state, pats)))})
        save_result(out_dir / "data" / "weight_damage", {"rows": rows})
    return ExperimentResult(id="weight_damage", tables={"weight_damage": rows}, runtime_s=timer.elapsed)


EXPERIMENTS = {
    "noise_theory": noise_theory,
    "error_correction": error_correction,
    "fig2_histograms": fig2_histograms,
    "capacity_curve": capacity_curve,
    "random_starts": random_starts,
    "basin": basin,
    "asymmetric": asymmetric_exp,
    "clipped": clipped_exp,
    "pm1_vs_01": pm1_vs_01,
    "saturating": saturating_exp,
    "one_way": one_way_exp,
    "similar_memories": similar_memories,
    "familiarity": familiarity_exp,
    "overload": overload_exp,
    "partial_storage": partial_storage_exp,
    "sequences": sequences_exp,
    "clamping": clamping_exp,
    "sync_vs_async": sync_vs_async,
    "temperature": temperature_exp,
    "weight_damage": weight_damage_exp,
}