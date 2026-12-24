"""End-to-end smoke tests for experiments and REPORT.md generation (marked slow)."""

from __future__ import annotations

from pathlib import Path

import pytest

from hopfield_jax.core.utils import load_config
from hopfield_jax.experiments.compare import exponential as exp_cmp
from hopfield_jax.experiments.compare import xor as xor_exp
from hopfield_jax.experiments.reproduce import paper_1982, paper_1984, paper_2016, paper_2017
from hopfield_jax.experiments.run import ExperimentResult, _save_summary, build_report

_CFG_DIR = Path(__file__).resolve().parent.parent / "config"


@pytest.mark.slow
def test_quick_experiments_and_report(tmp_path: Path):
    cfg_82 = load_config(_CFG_DIR / "hopfield_1982.yaml")
    r82 = paper_1982.noise_theory(cfg_82, "quick", tmp_path / "p82")
    assert isinstance(r82, ExperimentResult) and r82.claims
    _save_summary(tmp_path, "paper_1982", r82, "test")

    cfg_84 = load_config(_CFG_DIR / "hopfield_1984.yaml")
    r84 = paper_1984.fig3_two_neuron(cfg_84, "quick", tmp_path / "p84")
    assert r84.claims[0].verdict == "reproduced"
    _save_summary(tmp_path, "paper_1984", r84, "test")

    cfg_16 = load_config(_CFG_DIR / "hopfield_2016.yaml")
    r16 = paper_2016.duality(cfg_16, "quick", tmp_path / "p16")
    assert r16.claims[0].verdict == "reproduced"
    _save_summary(tmp_path, "paper_2016", r16, "test")

    cfg_17 = load_config(_CFG_DIR / "hopfield_2017.yaml")
    r17 = paper_2017.bridge_identity(cfg_17, "quick", tmp_path / "p17")
    assert all(row["exact_match"] for row in r17.tables["bridge_identity"])
    _save_summary(tmp_path, "paper_2017", r17, "test")

    cfg_cmp = load_config(_CFG_DIR / "compare.yaml")
    rxor = xor_exp.xor_table(cfg_cmp, "quick", tmp_path / "xor")
    assert rxor.claims[0].verdict == "reproduced"
    _save_summary(tmp_path, "xor", rxor, "test")

    rexp = exp_cmp.separation_bound(cfg_cmp, "quick", tmp_path / "exp")
    assert rexp.claims[0].verdict == "reproduced"
    _save_summary(tmp_path, "exponential", rexp, "test")

    report = build_report(tmp_path)
    text = report.read_text(encoding="utf-8")
    assert "1984_B1" in text and "X2_xor_solve" in text and "JKU_D1" in text
