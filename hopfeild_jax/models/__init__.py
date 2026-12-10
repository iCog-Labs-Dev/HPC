"""Model registry and variant builders for hopfield_jax."""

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

REGISTRY: dict[str, type[AssociativeMemory]] = {
    "hopfield_1982": Hopfield1982,
    "hopfield_1984": Hopfield1984,
    "hopfield_2016": DenseAM,
}


def list_models() -> list[str]:
    """Return all registered model names."""
    return list(REGISTRY.keys())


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
    "Hopfield1982",
    "Hopfield1984",
    "REGISTRY",
    "build_from_variant",
    "build_model",
    "list_models",
]