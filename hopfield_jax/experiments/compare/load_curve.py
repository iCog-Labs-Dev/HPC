"""Load curve: recall success versus number of stored patterns K at fixed N (metric M7).

For each variant, K is swept on a log grid at a fixed number of neurons N. For every K, ``queries``
stored patterns are cued with ``rho * N`` flipped bits and the fraction recalled (absolute overlap
>= ``protocol.success.threshold``) is recorded, averaged over seeds. Headline numbers are K50 and K90,
the K at which the curve first falls below 0.5 and 0.9 (log-K interpolation, flagged as censored when
the curve never falls below the level inside the grid). The area under the curve (AUC) over log2 K is a
secondary number.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from hopfield_jax.core.metrics import capacity_stab_ex, recalled
from hopfield_jax.core.patterns import flip_fraction, random_patterns
from hopfield_jax.core.stats import summarize
from hopfield_jax.core.utils import Timer, make_key, save_result
from hopfield_jax.experiments.run import ExperimentResult
from hopfield_jax.models import build_from_variant, select_variants


_trapz = getattr(np, "trapezoid", None) or np.trapz


def load_curve_grid(k_min: int, k_max: int, per_octave: int = 2) -> list[int]:
    """Geometric K grid with ``per_octave`` points per doubling, always containing ``k_max``."""
    n = max(2, int(np.ceil(np.log2(k_max / k_min) * per_octave)) + 1)
    vals = np.unique(np.round(np.geomspace(k_min, k_max, n)).astype(int))
    return [int(v) for v in vals]


def curve_summary(ks: list[int], R: list[float]) -> dict[str, Any]:
    """K50 / K90 with censoring status, plus AUC of R over log2 K normalised to [0, 1]."""
    out: dict[str, Any] = {}
    for lvl, tag in ((0.5, "K50"), (0.9, "K90")):
        v, status = capacity_stab_ex(ks, R, level=lvl)
        out[tag] = v
        out[f"{tag}_status"] = status  # crossed | censored_high | never_stable
    x = np.log2(np.asarray(ks, dtype=np.float64))
    y = np.asarray(R, dtype=np.float64)
    out["auc"] = float(_trapz(y, x) / (x[-1] - x[0])) if len(ks) > 1 else float(y[0])
    return out


def _run_one(var: dict[str, Any], cfg: dict[str, Any], N: int, K: int, rho: float, seed: int,
             queries: int, thresh: float) -> float:
    pats = random_patterns(make_key(seed, N, K, 0), K, N)
    model = build_from_variant(var, cfg, pats)
    nq = min(K, queries)
    idx = jax.random.choice(make_key(seed, N, K, 3), K, shape=(nq,), replace=False)
    targets = pats[idx]
    cues = flip_fraction(make_key(seed, N, K, int(round(rho * 100)), 1), targets, rho) if rho > 0 else targets
    res = model.recall(cues, make_key(seed, N, K, 0, 2))
    return float(jnp.mean(recalled(res.state, pats, idx, thresh=thresh)))


def load_curve(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    timer = Timer()
    figures: list[str] = []
    with timer:
        proto = cfg["protocol"]
        lc = proto["load_curve"][mode]
        N = int(lc["N"])
        seeds = proto["seeds"][: int(lc["n_seeds"])]
        thresh = float(proto["success"]["threshold"])
        stop_below, stop_run = float(lc.get("stop_below", 0.01)), int(lc.get("stop_run", 2))
        ks_full = load_curve_grid(int(lc["K_min"]), int(lc["K_max"]), int(lc.get("per_octave", 2)))
        rows: list[dict[str, Any]] = []
        for var in select_variants(cfg):
            for rho in lc["noise"]:
                ks_done: list[int] = []
                means: list[float] = []
                low_run = 0
                for K in ks_full:
                    per_seed = [_run_one(var, cfg, N, K, float(rho), s, int(lc["queries"]), thresh) for s in seeds]
                    sm = summarize(per_seed)
                    ks_done.append(K)
                    means.append(sm["mean"])
                    rows.append({"variant": var["id"], "N": N, "rho": float(rho), "K": K,
                                 "recall": sm["mean"], "sem": sm["sem"], "per_seed": per_seed})
                    low_run = low_run + 1 if sm["mean"] < stop_below else 0
                    if low_run >= stop_run:  # curve is dead; larger K cannot help, skip the expensive tail
                        break
                summ = curve_summary(ks_done, means)
                rows.append({"variant": var["id"], "N": N, "rho": float(rho), "summary": True,
                             "K_grid_max": ks_full[-1], "n_points": len(ks_done), **summ})
        save_result(out_dir / "data" / "load_curve", {"rows": rows})
        for rho in lc["noise"]:
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(7, 4.5))
            for vid in [v["id"] for v in select_variants(cfg)]:
                pts = [r for r in rows if not r.get("summary") and r["variant"] == vid and r["rho"] == float(rho)]
                if pts:
                    ax.plot([p["K"] for p in pts], [p["recall"] for p in pts], marker="o", ms=3, label=vid)
            ax.set_xscale("log", base=2); ax.set_ylim(-0.02, 1.02); ax.grid(True, alpha=0.3)
            ax.set_xlabel(f"stored patterns K (N = {N})"); ax.set_ylabel("fraction recalled")
            ax.set_title(f"Load curve, {int(round(rho*100))}% flipped bits"); ax.legend(fontsize=7)
            fig.tight_layout()
            p = out_dir / "figures" / f"load_curve_rho{int(round(rho*100)):02d}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(p, dpi=150); plt.close(fig); figures.append(str(p))
    return ExperimentResult(id="load_curve", tables={"load_curve": [r for r in rows if not r.get("summary")],
                                                      "load_curve_summary": [r for r in rows if r.get("summary")]},
                            figures=figures, runtime_s=timer.elapsed)


EXPERIMENTS = {"load_curve": load_curve}
