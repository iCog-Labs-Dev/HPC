"""Load-curve metric (M7): grid, K50/K90 summary, censoring, and a tiny end-to-end run."""

from __future__ import annotations

from pathlib import Path

from hopfield_jax.core.utils import load_config
from hopfield_jax.experiments.compare.load_curve import curve_summary, load_curve, load_curve_grid
from hopfield_jax.models import select_variants

_CFG = Path(__file__).resolve().parent.parent / "config" / "compare.yaml"


def test_grid_is_geometric_and_ends_at_kmax():
    g = load_curve_grid(2, 1024, 2)
    assert g[0] == 2 and g[-1] == 1024 and g == sorted(set(g))


def test_summary_crossing_and_censoring():
    s = curve_summary([2, 4, 8, 16], [1.0, 0.95, 0.4, 0.0])
    assert s["K50_status"] == "crossed" and 4 < s["K50"] < 8
    s = curve_summary([2, 4, 8], [1.0, 1.0, 1.0])
    assert s["K50_status"] == "censored_high" and s["K50"] == 8


def test_load_curve_group_has_old_and_new_models():
    cfg = load_config(_CFG, overrides=["protocol.group=load_curve"])
    ids = [v["id"] for v in select_variants(cfg)]
    assert {"h82", "h84_lam20", "dam_n3", "dam17_async", "jku_b1"} <= set(ids)


def test_tiny_run_h82(tmp_path):
    cfg = load_config(_CFG)
    cfg["groups"]["load_curve"] = ["h82"]
    cfg["protocol"]["group"] = "load_curve"
    cfg["protocol"]["load_curve"]["quick"].update(K_max=32, n_seeds=1, queries=10, noise=[0.0])
    r = load_curve(cfg, "quick", tmp_path)
    summ = r.tables["load_curve_summary"][0]
    assert summ["variant"] == "h82" and summ["N"] == 32
    assert r.tables["load_curve"][0]["recall"] >= 0.9  # K=2 at N=32 must be recalled
