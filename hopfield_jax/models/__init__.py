"""Model registry, default test configs, and variant builders for hopfield_jax."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp

from hopfield_jax.core.interface import AssociativeMemory
from hopfield_jax.core.utils import deep_merge, load_config
from hopfield_jax.models.hopfield_1982 import Hopfield1982
from hopfield_jax.models.hopfield_1984 import Hopfield1984
from hopfield_jax.models.hopfield_2016 import DenseAM
from hopfield_jax.models.hopfield_2017 import ExpDenseAM
from hopfield_jax.models.hopfield_jku import JKUHopfield

REGISTRY: dict[str, type[AssociativeMemory]] = {
    "hopfield_1982": Hopfield1982,
    "hopfield_1984": Hopfield1984,
    "hopfield_2016": DenseAM,
    "hopfield_2017": ExpDenseAM,
    "hopfield_jku": JKUHopfield,
}


def list_models() -> list[str]:
    """Return all registered model names."""
    return list(REGISTRY.keys())


def default_test_config(name: str) -> dict[str, Any]:
    """Return the minimal test config exported by a registered model class."""
    if name not in REGISTRY:
        raise ValueError(f"Unknown model name {name!r}; expected one of {list_models()}")
    cls = REGISTRY[name]
    cfg = getattr(cls, "DEFAULT_TEST_CONFIG", None)
    if cfg is None:
        return {"model": {"name": name}}
    return deep_merge({}, cfg)


def select_variants(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the variant list filtered by ``protocol.group`` if ``groups`` is defined."""
    models = list(cfg.get("models", []))
    groups = cfg.get("groups")
    group_name = cfg.get("protocol", {}).get("group")
    if not groups or not group_name:
        return models
    if group_name not in groups:
        raise KeyError(f"Unknown variant group {group_name!r}; available: {list(groups)}")
    wanted = list(groups[group_name])
    by_id = {m["id"]: m for m in models}
    missing = [vid for vid in wanted if vid not in by_id]
    if missing:
        raise KeyError(f"Group {group_name!r} references unknown variant ids: {missing}")
    return [by_id[vid] for vid in wanted]


def build_model(cfg: dict[str, Any], patterns: jax.Array) -> AssociativeMemory:
    """Validate ``patterns`` and construct the model specified by ``cfg['model']['name']``."""
    model_cfg = cfg.get("model", {})
    name = model_cfg.get("name")
    if name not in REGISTRY:
        raise ValueError(f"Unknown model name {name!r}; expected one of {list_models()}")
    pat = jnp.asarray(patterns)
    if pat.ndim != 2:
        raise ValueError(f"patterns must be 2D (K, N), got shape {pat.shape}")
    if not bool(jnp.all(jnp.logical_or(pat == 1.0, pat == -1.0))):
        raise ValueError("patterns must contain only +/-1 values")
    return REGISTRY[name].fit(pat, cfg)


def build_from_variant(
    variant: dict[str, Any],
    compare_cfg: dict[str, Any] | None,
    patterns: jax.Array,
    base_dir: str | Path | None = None,
) -> AssociativeMemory:
    """Load a variant's YAML, merge its overrides, and fit on ``patterns``."""
    cfg_path = Path(variant["config"])
    if not cfg_path.exists() and base_dir is not None:
        cfg_path = Path(base_dir) / cfg_path
    cfg = load_config(cfg_path)
    if variant.get("override"):
        cfg = deep_merge(cfg, variant["override"])
    return build_model(cfg, patterns)


__all__ = [
    "DenseAM",
    "ExpDenseAM",
    "Hopfield1982",
    "Hopfield1984",
    "JKUHopfield",
    "REGISTRY",
    "build_from_variant",
    "build_model",
    "default_test_config",
    "list_models",
    "select_variants",
]
