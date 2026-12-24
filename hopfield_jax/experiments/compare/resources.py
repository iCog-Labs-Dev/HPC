"""Parameter counts, memory footprint, MACs per successful recall, and wall-clock throughput."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from hopfield_jax.core.metrics import cost_to_solution, recalled
from hopfield_jax.core.patterns import flip_fraction, random_patterns
from hopfield_jax.core.utils import Timer, make_key, save_result
from hopfield_jax.experiments.run import ExperimentResult
from hopfield_jax.models import build_from_variant, select_variants


def _stored_memory_bytes(model: Any) -> int:
    if hasattr(model, "xi"):
        return int(model.xi.size * model.xi.dtype.itemsize)
    if hasattr(model, "T"):
        return int(model.T.size * model.T.dtype.itemsize)
    return int(model.n_params * 8)


def _try_build(var: dict[str, Any], cfg: dict[str, Any], pats: jax.Array):
    try:
        return build_from_variant(var, cfg, pats)
    except ModuleNotFoundError:
        return None


def param_count(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    timer = Timer()
    with timer:
        rcfg = cfg["protocol"]["resources"]
        N_list = rcfg["N_list"][:2] if mode == "quick" else rcfg["N_list"]
        rows = []
        for N in N_list:
            K = max(2, int(round(rcfg["K_ratio"] * N)))
            pats = random_patterns(make_key(0, N, K), K, N)
            for var in select_variants(cfg):
                model = _try_build(var, cfg, pats)
                if model is None:
                    continue
                rows.append(
                    {
                        "variant": var["id"],
                        "N": N,
                        "K": K,
                        "n_params": model.n_params,
                        "memory_bytes": _stored_memory_bytes(model),
                        "cost_per_update": model.cost_per_update(K),
                    }
                )
        save_result(out_dir / "data" / "param_count", {"rows": rows})
    return ExperimentResult(id="param_count", tables={"param_count": rows}, runtime_s=timer.elapsed)


def cost_per_recall(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    timer = Timer()
    with timer:
        rcfg = cfg["protocol"]["resources"]
        N_list = rcfg["N_list"][:2] if mode == "quick" else rcfg["N_list"]
        thresh = float(cfg["protocol"]["success"]["threshold"])
        rows = []
        for N in N_list:
            K = max(2, int(round(rcfg["K_ratio"] * N)))
            pats = random_patterns(make_key(0, N, K), K, N)
            n_q = min(K, 16)
            cues = flip_fraction(make_key(0, N, K, 1), pats[:n_q], 0.1)
            for var in select_variants(cfg):
                model = _try_build(var, cfg, pats)
                if model is None:
                    continue
                res = model.recall(cues, make_key(0, N, K, 2))
                macs = cost_to_solution(res.steps, model.cost_per_update(K), N)
                ok = recalled(res.state, pats, jnp.arange(n_q), thresh=thresh)
                succ_rate = float(jnp.mean(ok))
                mean_macs = float(jnp.mean(macs))
                rows.append(
                    {
                        "variant": var["id"],
                        "N": N,
                        "mean_steps": float(jnp.mean(res.steps)),
                        "mean_macs": mean_macs,
                        "success_rate": succ_rate,
                        "macs_per_success": mean_macs / succ_rate if succ_rate > 0.0 else float("inf"),
                    }
                )
        save_result(out_dir / "data" / "cost_per_recall", {"rows": rows})
    return ExperimentResult(id="cost_per_recall", tables={"cost_per_recall": rows}, runtime_s=timer.elapsed)


def wall_clock(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    timer = Timer()
    with timer:
        rcfg = cfg["protocol"]["resources"]
        N = rcfg["N_list"][0]
        K = max(2, int(round(rcfg["K_ratio"] * N)))
        repeats = int(rcfg["repeats"])
        pats = random_patterns(make_key(0, N, K), K, N)
        n_q = min(K, 16)
        cues = flip_fraction(make_key(0, N, K, 1), pats[:n_q], 0.1)
        rows = []
        for var in select_variants(cfg):
            model = _try_build(var, cfg, pats)
            if model is None:
                continue
            is_jittable = bool(getattr(model, "jittable", True))
            fn = jax.jit(lambda c, k: model.recall(c, k)) if is_jittable else (lambda c, k: model.recall(c, k))
            if is_jittable:
                t_comp = Timer()
                with t_comp:
                    out = fn(cues, make_key(0, 1))
                    jax.block_until_ready(out)
                compile_s = t_comp.elapsed
            else:
                compile_s = 0.0
            times = []
            for r in range(repeats):
                t_run = Timer()
                with t_run:
                    out = fn(cues, make_key(0, r + 2))
                    jax.block_until_ready(out)
                times.append(t_run.elapsed)
            med = float(np.median(times))
            rows.append(
                {
                    "variant": var["id"],
                    "N": N,
                    "K": K,
                    "jittable": is_jittable,
                    "host_callback": model.describe().get("backend") == "hflayers",
                    "compile_s": compile_s,
                    "median_run_s": med,
                    "throughput_qps": n_q / max(med, 1e-12),
                    "memory_bytes": _stored_memory_bytes(model),
                    "device": str(jax.devices()[0]),
                }
            )
        save_result(out_dir / "data" / "wall_clock", {"rows": rows})
    return ExperimentResult(id="wall_clock", tables={"wall_clock": rows}, runtime_s=timer.elapsed)


EXPERIMENTS = {
    "param_count": param_count,
    "cost_per_recall": cost_per_recall,
    "wall_clock": wall_clock,
}
