"""CLI entry point, ExperimentResult/ClaimRecord dataclasses, plotting helpers, and REPORT.md builder."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hopfield_jax.core.utils import config_hash, load_config, set_x64, tabulate_md


@dataclass
class ClaimRecord:
    """Structured verdict for a paper claim."""

    claim_id: str
    source: str
    statement: str
    expected: str
    measured: str
    tolerance: str
    verdict: str  # reproduced | deviated | not_reproduced | not_tested
    note: str = ""


@dataclass
class ExperimentResult:
    """Standardized return object for every experiment function."""

    id: str
    tables: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    claims: list[ClaimRecord] = field(default_factory=list)
    figures: list[str] = field(default_factory=list)
    runtime_s: float = 0.0


# --- Shared plotting helpers (kept out of core/ so core has no matplotlib dependency) ---


def plot_curve_with_ci(
    x: np.ndarray,
    series: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    xlabel: str,
    ylabel: str,
    title: str,
    out_path: Path,
) -> str:
    """Plot multiple ``label -> (mean, lo, hi)`` curves with shaded CI bands."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for label, (y, lo, hi) in series.items():
        ax.plot(x, y, marker="o", markersize=3.5, label=label)
        ax.fill_between(x, lo, hi, alpha=0.2)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return str(out_path)


def plot_grouped_bars(
    groups: list[str],
    series: dict[str, list[float]],
    *,
    ylabel: str,
    title: str,
    out_path: Path,
) -> str:
    """Plot grouped bar chart."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    x = np.arange(len(groups))
    n_s = max(1, len(series))
    w = 0.8 / n_s
    for idx, (label, vals) in enumerate(series.items()):
        ax.bar(x + (idx - (n_s - 1) / 2.0) * w, vals, width=w, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, rotation=25, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return str(out_path)


def plot_heatmap(
    Z: np.ndarray,
    *,
    x_labels: list[str],
    y_labels: list[str],
    title: str,
    out_path: Path,
) -> str:
    """Plot a 2D heatmap."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    im = ax.imshow(Z, aspect="auto", origin="lower")
    ax.set_xticks(np.arange(len(x_labels)))
    ax.set_xticklabels(x_labels)
    ax.set_yticks(np.arange(len(y_labels)))
    ax.set_yticklabels(y_labels)
    ax.set_title(title)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return str(out_path)


def _load_registry() -> dict[str, dict[str, Callable[..., ExperimentResult]]]:
    from hopfield_jax.experiments.compare import capacity, images, resources, xor
    from hopfield_jax.experiments.reproduce import paper_1982, paper_1984, paper_2016

    return {
        "paper_1982": paper_1982.EXPERIMENTS,
        "paper_1984": paper_1984.EXPERIMENTS,
        "paper_2016": paper_2016.EXPERIMENTS,
        "capacity": capacity.EXPERIMENTS,
        "xor": xor.EXPERIMENTS,
        "images": images.EXPERIMENTS,
        "resources": resources.EXPERIMENTS,
    }


def _default_config_for(target: str) -> Path:
    root = Path(__file__).resolve().parent.parent / "config"
    if target.startswith("paper_"):
        return root / f"hopfield_{target.split('_')[1]}.yaml"
    return root / "compare.yaml"


def build_report(out_dir: Path) -> Path:
    """Collect all saved ExperimentResult summaries under ``out_dir`` and write ``REPORT.md``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_files = sorted(out_dir.glob("**/summary_*.json"))
    claims_rows: list[dict[str, Any]] = []
    deviations: list[dict[str, Any]] = []
    tables_md: list[str] = []
    figures: list[str] = []

    for sf in summary_files:
        with sf.open("r", encoding="utf-8") as f:
            data = json.load(f)
        for c in data.get("claims", []):
            verdict_str = f"**{c['verdict']}**" if c["verdict"] == "deviated" else c["verdict"]
            row = {
                "claim_id": c["claim_id"],
                "source": c["source"],
                "expected": c["expected"],
                "measured": c["measured"],
                "verdict": verdict_str,
                "note": c.get("note", ""),
            }
            claims_rows.append(row)
            if c["verdict"] == "deviated":
                deviations.append(row)
        for tname, rows in data.get("tables", {}).items():
            tables_md.append(f"### {data.get('id', sf.stem)} — {tname}\n\n{tabulate_md(rows)}")
        figures.extend(data.get("figures", []))

    sections = ["# hopfield_jax Experiment Report\n"]
    sections.append("## 1. Paper Claims & Verdicts\n\n" + tabulate_md(claims_rows))
    if deviations:
        sections.append("## 2. Logged Deviations\n\n" + tabulate_md(deviations))
    if tables_md:
        sections.append("## 3. Comparison & Reproduction Tables\n\n" + "\n\n".join(tables_md))
    if figures:
        fig_lines = "\n".join(f"- `{p}`" for p in figures)
        sections.append(f"## 4. Figures\n\n{fig_lines}")

    report_path = out_dir / "REPORT.md"
    report_path.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    return report_path


def _save_summary(out_dir: Path, target: str, res: ExperimentResult, cfg_hash: str) -> None:
    sdir = out_dir / "summaries"
    sdir.mkdir(parents=True, exist_ok=True)
    payload = asdict(res)
    payload["target"] = target
    payload["config_hash"] = cfg_hash
    with (sdir / f"summary_{target}_{res.id}.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run hopfield_jax experiments.")
    parser.add_argument("target", nargs="?", help="Target module (capacity, xor, images, resources, paper_1982, paper_1984, paper_2016)")
    parser.add_argument("experiment", nargs="?", help="Optional single experiment id")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config")
    parser.add_argument("--mode", choices=["quick", "full"], default="quick")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--out", type=str, default="hopfield_jax/results")
    parser.add_argument("--set", dest="overrides", action="append", default=[], help="Dotted override a.b=val")
    parser.add_argument("--no-x64", action="store_true", help="Disable float64")
    parser.add_argument("--list", action="store_true", help="List experiment ids for target")
    parser.add_argument("--all", action="store_true", help="Run all targets and build REPORT.md")
    args = parser.parse_args(argv)

    set_x64(not args.no_x64)
    import jax

    print(f"[hopfield_jax] JAX {jax.__version__} | device={jax.devices()[0]} | x64={not args.no_x64}")
    registry = _load_registry()

    if args.list:
        if args.target:
            print(f"{args.target}: {list(registry[args.target].keys())}")
        else:
            for k, v in registry.items():
                print(f"{k}: {list(v.keys())}")
        return 0

    targets = (
        ["paper_1982", "paper_2016", "paper_1984", "capacity", "xor", "images", "resources"]
        if args.all
        else ([args.target] if args.target else [])
    )
    if not targets:
        parser.print_help()
        return 1

    out_root = Path(args.out) / args.mode
    for tgt in targets:
        if tgt not in registry:
            raise ValueError(f"Unknown target {tgt!r}; expected one of {list(registry)}")
        cfg_path = Path(args.config) if (args.config and not args.all) else _default_config_for(tgt)
        overrides = list(args.overrides)
        if args.seed is not None:
            overrides.append(f"run.seed={args.seed}")
        cfg = load_config(cfg_path, overrides=overrides)
        chash = config_hash(cfg)

        exp_map = registry[tgt]
        exp_ids = [args.experiment] if (args.experiment and not args.all) else list(exp_map.keys())
        for eid in exp_ids:
            if eid not in exp_map:
                raise KeyError(f"Unknown experiment {eid!r} in {tgt}; available: {list(exp_map)}")
            print(f"-> Running {tgt}.{eid} (mode={args.mode})")
            res = exp_map[eid](cfg, args.mode, out_root / tgt)
            _save_summary(out_root, tgt, res, chash)

    report = build_report(out_root)
    print(f"[hopfield_jax] Report written to {report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())