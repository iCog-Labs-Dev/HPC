"""Reproduction of Hopfield (1984) claims and figures (PNAS 81:3088-3092)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from hopfield_jax.core.dynamics import lyapunov_monotone, run_to_equilibrium
from hopfield_jax.core.metrics import exact_recall
from hopfield_jax.core.patterns import flip_fraction, random_patterns
from hopfield_jax.core.utils import Timer, get_preset, make_key, save_result
from hopfield_jax.experiments.run import ClaimRecord, ExperimentResult
from hopfield_jax.models.hopfield_1982 import Hopfield1982
from hopfield_jax.models.hopfield_1984 import Hopfield1984, stable_state_correspondence
from hopfield_jax.models.hopfield_1984_extras import (
    add_self_connection,
    amplifier_lag_rhs,
    energy_along_trajectory,
    heterogeneous,
    hopf_threshold,
    noise_escape,
    perturb_asymmetric,
    simulate_ring,
    spiking_sde,
    two_neuron_energy_grid,
    two_neuron_equilibria,
)


def fig3_two_neuron(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    p = get_preset(cfg, "fig3_two_neuron", mode)
    timer = Timer()
    with timer:
        V1, V2, E = two_neuron_energy_grid(lam=float(p["lam"]), n_grid=int(p["n_grid"]))
        roots = two_neuron_equilibria(lam=float(p["lam"]))
        stable_roots = [r for r in roots if r["stable"]]
        min_e = min(r["E"] for r in stable_roots)
        ok = abs(min_e - (-0.0530)) < 1e-3
        claims = [ClaimRecord("1984_B1", "1984 B1", "Fig. 3 two-neuron minima at +/-(0.5729, 0.5729), E=-0.0530", "-0.0530", f"{min_e:.5f}", "1e-3", "reproduced" if ok else "not_reproduced")]
        save_result(out_dir / "data" / "fig3_two_neuron", {"V1": V1, "V2": V2, "E": E, "min_E": min_e})
    return ExperimentResult(id="fig3_two_neuron", tables={"fig3": [{"n_stable": len(stable_roots), "min_E": min_e}]}, claims=claims, runtime_s=timer.elapsed)


def lyapunov_exp(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    p = get_preset(cfg, "lyapunov", mode)
    timer = Timer()
    with timer:
        ok_all = True
        for N in p["N_list"]:
            for t in range(p["trials"]):
                pats = random_patterns(make_key(t, N), max(2, N // 10), N)
                m = Hopfield1984.fit(pats, cfg)
                u0 = m.init_state(flip_fraction(make_key(t, N, 1), pats[0], 0.2))
                dt = float(m.suggest_dt())
                _, _, _, traj = run_to_equilibrium(m.rhs, u0, dt=dt, t_max=10.0, tol=1e-6, integrator="rk4", record=True)
                energies = energy_along_trajectory(m, traj)
                ok_all = ok_all and bool(lyapunov_monotone(energies, tol=1e-10))
        claims = [ClaimRecord("1984_B2", "1984 B2", "Energy is monotonically non-increasing along symmetric trajectories", "100% monotone", str(ok_all), "1e-10", "reproduced" if ok_all else "not_reproduced")]
        save_result(out_dir / "data" / "lyapunov", {"all_monotone": ok_all})
    return ExperimentResult(id="lyapunov", tables={"lyapunov": [{"all_monotone": ok_all}]}, claims=claims, runtime_s=timer.elapsed)


def correspondence(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    p = get_preset(cfg, "correspondence", mode)
    timer = Timer()
    with timer:
        rows = []
        exact_all = True
        for N in p["N_list"]:
            for alpha in p["alpha_list"]:
                K = max(2, int(round(alpha * N)))
                pats = random_patterns(make_key(0, N, K), K, N)
                m84 = Hopfield1984.fit(pats, cfg)
                m82 = Hopfield1982.fit(pats, {"model": {"name": "hopfield_1982", "weight_norm": "N"}})
                corners, stable84 = stable_state_correspondence(m84.T)
                stable82 = jax.vmap(m82.is_fixed_point)(corners)
                match = bool(jnp.array_equal(stable84, stable82))
                exact_all = exact_all and match
                rows.append({"N": N, "K": K, "n_stable": int(jnp.sum(stable84)), "exact_match": match})
        claims = [ClaimRecord("1984_B3", "1984 B3", "High-gain 1984 stable corners match 1982 fixed points exactly", "100%", str(exact_all), "exact", "reproduced" if exact_all else "not_reproduced")]
        save_result(out_dir / "data" / "correspondence", {"rows": rows})
    return ExperimentResult(id="correspondence", tables={"correspondence": rows}, claims=claims, runtime_s=timer.elapsed)


def gain_sweep(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    p = get_preset(cfg, "gain_sweep", mode)
    timer = Timer()
    with timer:
        K = max(2, int(round(p["alpha"] * p["N"])))
        pats = random_patterns(make_key(0, p["N"], K), K, p["N"])
        rows = []
        for lam in p["lam_grid"]:
            m = Hopfield1984.fit(pats, {**cfg, "model": {**cfg["model"], "lam": lam}})
            res = m.recall(pats, make_key(0, 1))
            rows.append({"lam": lam, "mean_abs_V": float(jnp.mean(jnp.abs(res.aux["V"]))), "exact": float(jnp.mean(exact_recall(res.state, pats)))})
        save_result(out_dir / "data" / "gain_sweep", {"rows": rows})
    return ExperimentResult(id="gain_sweep", tables={"gain_sweep": rows}, runtime_s=timer.elapsed)


def bifurcation(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    p = get_preset(cfg, "bifurcation", mode)
    timer = Timer()
    with timer:
        k_val = 1.0
        lam_h = hopf_threshold(k_val)
        _, osc_below = simulate_ring(k_val, lam_h * 0.8, t_max=40.0)
        _, osc_above = simulate_ring(k_val, lam_h * 1.3, t_max=40.0)
        ok = (not osc_below) and osc_above
        claims = [ClaimRecord("1984_B5", "1984 B5", "3-neuron ring Hopf bifurcation at k*lam = 2", "below=False, above=True", f"below={osc_below}, above={osc_above}", "1%", "reproduced" if ok else "not_reproduced")]
        save_result(out_dir / "data" / "bifurcation", {"lam_h": lam_h, "osc_below": osc_below, "osc_above": osc_above})
    return ExperimentResult(id="bifurcation", tables={"bifurcation": [{"lam_h": lam_h, "osc_below": osc_below, "osc_above": osc_above}]}, claims=claims, runtime_s=timer.elapsed)


def asymmetry_exp(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    p = get_preset(cfg, "asymmetry", mode)
    timer = Timer()
    with timer:
        K = max(2, int(round(p["alpha"] * p["N"])))
        pats = random_patterns(make_key(0, p["N"], K), K, p["N"])
        base = Hopfield1984.fit(pats, cfg)
        rows = []
        for eps in p["eps_grid"]:
            m = replace(base, T=perturb_asymmetric(base.T, float(eps), make_key(int(eps * 100), 1)))
            res = m.recall(pats, make_key(0, 2))
            rows.append({"eps": eps, "converged": float(jnp.mean(res.converged))})
        save_result(out_dir / "data" / "asymmetry", {"rows": rows})
    return ExperimentResult(id="asymmetry", tables={"asymmetry": rows}, runtime_s=timer.elapsed)


def amplifier_lag(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    p = get_preset(cfg, "amplifier_lag", mode)
    timer = Timer()
    with timer:
        K = max(2, int(round(p["alpha"] * p["N"])))
        pats = random_patterns(make_key(0, p["N"], K), K, p["N"])
        m = Hopfield1984.fit(pats, cfg)
        u0 = m.init_state(pats[0])
        z0 = jnp.concatenate([u0, m.output(u0)])
        rows = []
        for rho in p["rho_grid"]:
            rhs = amplifier_lag_rhs(m, float(rho))
            z_f, steps, conv = run_to_equilibrium(rhs, z0, dt=0.02, t_max=30.0, tol=1e-4, integrator="rk4")
            rows.append({"rho": rho, "converged": bool(conv), "steps": int(steps)})
        save_result(out_dir / "data" / "amplifier_lag", {"rows": rows})
    return ExperimentResult(id="amplifier_lag", tables={"amplifier_lag": rows}, runtime_s=timer.elapsed)


def heterogeneity_exp(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    p = get_preset(cfg, "heterogeneity", mode)
    timer = Timer()
    with timer:
        K = max(2, int(round(p["alpha"] * p["N"])))
        pats = random_patterns(make_key(0, p["N"], K), K, p["N"])
        base = Hopfield1984.fit(pats, cfg)
        rows = []
        for sig in p["sigma_list"]:
            m = heterogeneous(base, float(sig), float(sig), make_key(int(sig * 100), 1))
            res = m.recall(pats, make_key(0, 2))
            rows.append({"sigma": sig, "exact": float(jnp.mean(exact_recall(res.state, pats)))})
        save_result(out_dir / "data" / "heterogeneity", {"rows": rows})
    return ExperimentResult(id="heterogeneity", tables={"heterogeneity": rows}, runtime_s=timer.elapsed)


def spiking_exp(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    p = get_preset(cfg, "spiking", mode)
    timer = Timer()
    with timer:
        pats = random_patterns(make_key(0, p["N"]), 2, p["N"])
        m = Hopfield1984.fit(pats, cfg)
        rows = []
        for V0 in p["V0_list"]:
            F_rate = float(p["F"]) / max(float(V0), 1e-6) * 0.05
            traj_u, mean_g = spiking_sde(m.T, float(m.lam), float(V0), F_rate, 1.0, 1.0, make_key(int(V0 * 1000), 1), t_max=float(p["T_total"]), dt=0.05)
            rows.append({"V0": V0, "mean_g_std": float(jnp.std(mean_g))})
        save_result(out_dir / "data" / "spiking", {"rows": rows})
    return ExperimentResult(id="spiking", tables={"spiking": rows}, runtime_s=timer.elapsed)


def self_connections(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    p = get_preset(cfg, "self_connections", mode)
    timer = Timer()
    with timer:
        pats = random_patterns(make_key(0, p["N"]), 3, p["N"])
        base = Hopfield1984.fit(pats, cfg)
        rows = []
        for d in p["d_grid"]:
            m = replace(base, T=add_self_connection(base.T, float(d)))
            res = m.recall(pats, make_key(int(d * 10), 1))
            rows.append({"d": d, "mean_abs_V": float(jnp.mean(jnp.abs(res.aux["V"])))})
        save_result(out_dir / "data" / "self_connections", {"rows": rows})
    return ExperimentResult(id="self_connections", tables={"self_connections": rows}, runtime_s=timer.elapsed)


def init_sensitivity(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    p = get_preset(cfg, "init_sensitivity", mode)
    timer = Timer()
    with timer:
        K = max(2, int(round(p["alpha"] * p["N"])))
        pats = random_patterns(make_key(0, p["N"], K), K, p["N"])
        cues = flip_fraction(make_key(0, 1), pats, 0.15)
        rows = []
        for kappa in p["kappa_grid"]:
            m = Hopfield1984.fit(pats, {**cfg, "model": {**cfg["model"], "init": {"mode": "state", "kappa": kappa}}})
            res = m.recall(cues, make_key(0, 2))
            rows.append({"kappa": kappa, "exact": float(jnp.mean(exact_recall(res.state, pats)))})
        save_result(out_dir / "data" / "init_sensitivity", {"rows": rows})
    return ExperimentResult(id="init_sensitivity", tables={"init_sensitivity": rows}, runtime_s=timer.elapsed)


def noise_escape_exp(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    p = get_preset(cfg, "noise_escape", mode)
    timer = Timer()
    with timer:
        K = max(2, int(round(p["alpha"] * p["N"])))
        pats = random_patterns(make_key(0, p["N"], K), K, p["N"])
        m = Hopfield1984.fit(pats, cfg)
        rows = []
        for ns in p["noise_grid"]:
            V_f = noise_escape(m, pats[0], float(ns), make_key(int(ns * 100), 1), t_max=20.0)
            ov = float(jnp.dot(jnp.sign(V_f), pats[0]) / p["N"])
            rows.append({"noise_std": ns, "final_overlap": abs(ov)})
        save_result(out_dir / "data" / "noise_escape", {"rows": rows})
    return ExperimentResult(id="noise_escape", tables={"noise_escape": rows}, runtime_s=timer.elapsed)


EXPERIMENTS = {
    "fig3_two_neuron": fig3_two_neuron,
    "lyapunov": lyapunov_exp,
    "correspondence": correspondence,
    "gain_sweep": gain_sweep,
    "bifurcation": bifurcation,
    "asymmetry": asymmetry_exp,
    "amplifier_lag": amplifier_lag,
    "heterogeneity": heterogeneity_exp,
    "spiking": spiking_exp,
    "self_connections": self_connections,
    "init_sensitivity": init_sensitivity,
    "noise_escape": noise_escape_exp,
}