"""CLI entry point, ExperimentResult/ClaimRecord dataclasses, plotting helpers, and REPORT.md builder."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import matplotlib

if "ipykernel" not in sys.modules:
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
    from hopfield_jax.experiments.compare import capacity, exponential, images, jku_classifier, load_curve, resources, robustness, xor
    from hopfield_jax.experiments.reproduce import paper_1982, paper_1984, paper_2016, paper_2017

    return {
        "paper_1982": paper_1982.EXPERIMENTS,
        "paper_1984": paper_1984.EXPERIMENTS,
        "paper_2016": paper_2016.EXPERIMENTS,
        "paper_2017": paper_2017.EXPERIMENTS,
        "capacity": capacity.EXPERIMENTS,
        "exponential": exponential.EXPERIMENTS,
        "xor": xor.EXPERIMENTS,
        "images": images.EXPERIMENTS,
        "resources": resources.EXPERIMENTS,
        "jku_classifier": jku_classifier.EXPERIMENTS,
        "robustness": robustness.EXPERIMENTS,
        "load_curve": load_curve.EXPERIMENTS,
    }


def resolve_group(cfg: dict[str, Any], target: str, cli_group: str | None = None) -> str | None:
    """Pick the variant group for ``target`` and write it to ``cfg['protocol']['group']``.

    Precedence: ``--group`` > explicit ``--set protocol.group=...`` > ``protocol.target_groups[target]``
    > ``protocol.group`` already in the config. Configs without a ``protocol`` block are left alone.
    """
    proto = cfg.get("protocol")
    if not isinstance(proto, dict):
        return None
    if cli_group:
        proto["group"] = cli_group
    elif "protocol.group" not in cfg.get("_overrides", {}):
        tg = proto.get("target_groups", {}).get(target)
        if tg:
            proto["group"] = tg
    return proto.get("group")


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

    any_synthetic = any(
        isinstance(r, dict) and r.get("synthetic") is True
        for sf in summary_files
        for rows in json.loads(sf.read_text(encoding="utf-8")).get("tables", {}).values()
        for r in rows
    )
    sections = ["# hopfield_jax Experiment Report\n"]
    if any_synthetic:
        sections.append(
            "> **WARNING — SYNTHETIC DATA:** One or more tables below were generated "
            "using `synthetic_digits` fallback rather than prepared real datasets."
        )
    groups_used = sorted({
        f"{json.loads(sf.read_text(encoding='utf-8')).get('target')}: {json.loads(sf.read_text(encoding='utf-8')).get('group')}"
        for sf in summary_files
    })
    if groups_used:
        sections.append("**Variant group per target:** " + "; ".join(f"`{g}`" for g in groups_used))
    sections.append("## 1. Paper Claims & Verdicts\n\n" + tabulate_md(claims_rows))
    if deviations:
        sections.append("## 2. Logged Deviations\n\n" + tabulate_md(deviations))
    if tables_md:
        sections.append("## 3. Comparison & Reproduction Tables\n\n" + "\n\n".join(tables_md))
    if figures:
        fig_lines = "\n".join(f"- `{p}`" for p in figures)
        sections.append(f"## 4. Figures\n\n{fig_lines}")

    # Verify JKU commit pin if official hflayers backend was used in any summary
    for sf in summary_files:
        raw = json.loads(sf.read_text(encoding="utf-8"))
        for rows in raw.get("tables", {}).values():
            for r in rows:
                if isinstance(r, dict) and r.get("backend") == "hflayers" and r.get("commit_matches_pin") is False:
                    raise RuntimeError(
                        f"JKU commit pin mismatch in {sf}: installed commit does not match pinned commit."
                    )

    try:
        import jax
        from hopfield_jax.models.hopfield_jku import jku_package_info

        pkg = jku_package_info()
        env_md = (
            f"## 0. Environment & Provenance\n\n"
            f"- **JAX:** `{jax.__version__}` (`{jax.devices()[0]}`)\n"
            f"- **PyTorch:** `{pkg.get('torch_version')}`\n"
            f"- **hopfield-layers:** `{pkg.get('hflayers_version')}` "
            f"(commit `{pkg.get('upstream_commit')}`, pin_match=`{pkg.get('commit_matches_pin')}`)"
        )
        sections.insert(1, env_md)
    except Exception:
        pass

    report_path = out_dir / "REPORT.md"
    report_path.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    return report_path


def _save_summary(out_dir: Path, target: str, res: ExperimentResult, cfg_hash: str, group: str | None = None) -> None:
    sdir = out_dir / "summaries"
    sdir.mkdir(parents=True, exist_ok=True)
    payload = asdict(res)
    payload["target"] = target
    payload["config_hash"] = cfg_hash
    payload["group"] = group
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
    parser.add_argument("--group", type=str, default=None, help="Variant group (core | modern | dev) for every target; overrides protocol.target_groups")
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
        ["paper_1982", "paper_2016", "paper_1984", "paper_2017", "capacity", "exponential", "xor", "images", "resources", "jku_classifier", "robustness", "load_curve"]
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
        group = resolve_group(cfg, tgt, args.group)
        chash = config_hash(cfg)
        print(f"[hopfield_jax] {tgt}: variant group = {group}")

        exp_map = registry[tgt]
        exp_ids = [args.experiment] if (args.experiment and not args.all) else list(exp_map.keys())
        for eid in exp_ids:
            if eid not in exp_map:
                raise KeyError(f"Unknown experiment {eid!r} in {tgt}; available: {list(exp_map)}")
            print(f"-> Running {tgt}.{eid} (mode={args.mode})")
            res = exp_map[eid](cfg, args.mode, out_root / tgt)
            _save_summary(out_root, tgt, res, chash, group)

    report = build_report(out_root)
    print(f"[hopfield_jax] Report written to {report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())