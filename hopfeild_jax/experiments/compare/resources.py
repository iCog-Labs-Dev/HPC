"""Parameter counts, MACs per recall, and wall-clock benchmarking."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from hopfield_jax.core.metrics import cost_to_solution
from hopfield_jax.core.patterns import flip_fraction, random_patterns
from hopfield_jax.core.utils import Timer, make_key, save_result
from hopfield_jax.experiments.run import ExperimentResult
from hopfield_jax.models import build_from_variant


def param_count(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    timer = Timer()
    with timer:
        rcfg = cfg["protocol"]["resources"]
        N_list = rcfg["N_list"][:2] if mode == "quick" else rcfg["N_list"]
        rows = []
        for N in N_list:
            K = max(2, int(round(rcfg["K_ratio"] * N)))
            pats = random_patterns(make_key(0, N, K), K, N)
            for var in cfg["models"]:
                model = build_from_variant(var, cfg, pats)
                rows.append(
                    {
                        "variant": var["id"],
                        "N": N,
                        "K": K,
                        "n_params": model.n_params,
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
        rows = []
        for N in N_list:
            K = max(2, int(round(rcfg["K_ratio"] * N)))
            pats = random_patterns(make_key(0, N, K), K, N)
            cues = flip_fraction(make_key(0, N, K, 1), pats[: min(K, 16)], 0.1)
            for var in cfg["models"]:
                model = build_from_variant(var, cfg, pats)
                res = model.recall(cues, make_key(0, N, K, 2))
                macs = cost_to_solution(res.steps, model.cost_per_update(K), N)
                rows.append(
                    {
                        "variant": var["id"],
                        "N": N,
                        "mean_steps": float(jnp.mean(res.steps)),
                        "mean_macs": float(jnp.mean(macs)),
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
        cues = flip_fraction(make_key(0, N, K, 1), pats[: min(K, 16)], 0.1)
        rows = []
        for var in cfg["models"]:
            model = build_from_variant(var, cfg, pats)
            fn = jax.jit(lambda c, k: model.recall(c, k))
            t_comp = Timer()
            with t_comp:
                out = fn(cues, make_key(0, 1))
                jax.block_until_ready(out)
            times = []
            for r in range(repeats):
                t_run = Timer()
                with t_run:
                    out = fn(cues, make_key(0, r + 2))
                    jax.block_until_ready(out)
                times.append(t_run.elapsed)
            rows.append(
                {
                    "variant": var["id"],
                    "N": N,
                    "compile_s": t_comp.elapsed,
                    "median_run_s": float(np.median(times)),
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