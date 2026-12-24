"""Variant-group resolution in the experiment runner."""

from __future__ import annotations

from pathlib import Path

from hopfield_jax.core.utils import load_config
from hopfield_jax.experiments.run import resolve_group
from hopfield_jax.models import select_variants

_CFG = Path(__file__).resolve().parent.parent / "config" / "compare.yaml"


def _ids(cfg):
    return [v["id"] for v in select_variants(cfg)]


def test_target_groups_put_new_models_into_image_xor_resources():
    for target in ("images", "xor", "resources"):
        cfg = load_config(_CFG)
        assert resolve_group(cfg, target) == "modern"
        ids = _ids(cfg)
        assert "dam17_async" in ids and "jku_b1" in ids and "dam_n3" in ids


def test_capacity_stays_on_core_and_excludes_exponential_models():
    cfg = load_config(_CFG)
    assert resolve_group(cfg, "capacity") == "core"
    assert not any(i.startswith(("dam17", "jku")) for i in _ids(cfg))


def test_cli_group_and_explicit_override_take_precedence():
    cfg = load_config(_CFG)
    assert resolve_group(cfg, "images", cli_group="dev") == "dev"
    cfg = load_config(_CFG, overrides=["protocol.group=core"])
    assert resolve_group(cfg, "images") == "core"


def test_config_without_protocol_block_is_untouched():
    cfg = {"model": {"name": "hopfield_2017"}}
    assert resolve_group(cfg, "paper_2017") is None
    assert "protocol" not in cfg
