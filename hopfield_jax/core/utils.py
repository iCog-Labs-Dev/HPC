"""Shared utilities: PRNG key derivation, YAML config loading, I/O, timing, and markdown tables.

Imports nothing from the rest of hopfield_jax and has no matplotlib dependency.
"""

from __future__ import annotations

import copy
import datetime
import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import jax
import numpy as np
import yaml


def make_key(seed: int, *ints: int) -> jax.Array:
    """Derive a deterministic typed JAX PRNG key via ``fold_in`` chain.

    Args:
        seed: Base integer seed.
        *ints: Model-independent integer tags (e.g. ``N, K, trial``).

    Returns:
        Typed JAX PRNG key.
    """
    key = jax.random.key(int(seed))
    for val in ints:
        key = jax.random.fold_in(key, int(val))
    return key


def split_n(key: jax.Array, n: int) -> jax.Array:
    """Split a PRNG key into ``n`` subkeys."""
    return jax.random.split(key, int(n))


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a deep copy of ``base``."""
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _set_dotted(cfg: dict[str, Any], dotted_key: str, value: Any) -> None:
    parts = dotted_key.split(".")
    cur = cfg
    for part in parts[:-1]:
        if part not in cur or not isinstance(cur[part], dict):
            cur[part] = {}
        cur = cur[part]
    cur[parts[-1]] = value


def load_config(path: str | Path, overrides: tuple[str, ...] | list[str] = ()) -> dict[str, Any]:
    """Load a YAML config and apply dotted ``a.b=value`` overrides.

    Args:
        path: Path to YAML file.
        overrides: Sequence of ``"key.subkey=yaml_value"`` strings.

    Returns:
        Plain dictionary with applied overrides recorded under ``"_overrides"``.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")
    with p.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    applied = {}
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override must be 'key=value', got: {item!r}")
        k, raw_v = item.split("=", 1)
        val = yaml.safe_load(raw_v)
        _set_dotted(cfg, k.strip(), val)
        applied[k.strip()] = val
    cfg["_overrides"] = applied
    return cfg


def get_preset(cfg: dict[str, Any], experiment_id: str, mode: str) -> dict[str, Any]:
    """Return the ``quick`` or ``full`` preset dict for ``experiment_id``."""
    exps = cfg.get("experiments", {})
    if experiment_id not in exps:
        raise KeyError(f"Experiment id {experiment_id!r} not found in config['experiments'].")
    entry = exps[experiment_id]
    if isinstance(entry, dict) and mode in entry:
        return copy.deepcopy(entry[mode])
    if isinstance(entry, dict) and "quick" not in entry and "full" not in entry:
        return copy.deepcopy(entry)
    raise KeyError(f"Mode {mode!r} not found for experiment {experiment_id!r}.")


def config_hash(cfg: dict[str, Any]) -> str:
    """Compute a short deterministic SHA-256 hex digest of a config dict."""
    canonical = json.dumps(cfg, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()[:12]


def set_x64(flag: bool) -> None:
    """Enable or disable JAX 64-bit precision. Call only from entry points."""
    jax.config.update("jax_enable_x64", bool(flag))


class Timer:
    """Context manager recording wall-clock seconds with optional JAX synchronization."""

    def __init__(self) -> None:
        self.start: float = 0.0
        self.elapsed: float = 0.0

    def __enter__(self) -> Timer:
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args: Any) -> None:
        self.elapsed = time.perf_counter() - self.start

    def stop(self, result: Any = None) -> float:
        """Block on ``result`` if provided and record elapsed time."""
        if result is not None:
            jax.block_until_ready(result)
        self.elapsed = time.perf_counter() - self.start
        return self.elapsed


def _git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def save_result(path: str | Path, payload: dict[str, Any]) -> tuple[Path, Path]:
    """Save arrays to ``<path>.npz`` and scalars/metadata to ``<path>.json``.

    Args:
        path: Base path (without extension or with ``.json``/``.npz``).
        payload: Dict containing arrays, scalars, and optional ``"meta"``.

    Returns:
        Tuple of ``(json_path, npz_path)``.
    """
    base = Path(path)
    if base.suffix in {".json", ".npz"}:
        base = base.with_suffix("")
    base.parent.mkdir(parents=True, exist_ok=True)

    arrays: dict[str, np.ndarray] = {}
    scalars: dict[str, Any] = {}
    for k, v in payload.items():
        if isinstance(v, (np.ndarray, jax.Array)):
            arrays[k] = np.asarray(v)
        else:
            scalars[k] = v

    meta = scalars.setdefault("_meta", {})
    meta.setdefault("timestamp", datetime.datetime.now(datetime.timezone.utc).isoformat())
    meta.setdefault("jax_version", jax.__version__)
    meta.setdefault("device", str(jax.devices()[0]))
    meta.setdefault("x64", bool(jax.config.jax_enable_x64))
    meta.setdefault("git_commit", _git_commit())

    json_path = base.with_suffix(".json")
    npz_path = base.with_suffix(".npz")
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(scalars, f, indent=2, default=str)
    np.savez_compressed(npz_path, **arrays)
    return json_path, npz_path


def load_result(path: str | Path) -> dict[str, Any]:
    """Load a result pair saved by ``save_result``."""
    base = Path(path)
    if base.suffix in {".json", ".npz"}:
        base = base.with_suffix("")
    out: dict[str, Any] = {}
    json_path = base.with_suffix(".json")
    npz_path = base.with_suffix(".npz")
    if json_path.exists():
        with json_path.open("r", encoding="utf-8") as f:
            out.update(json.load(f))
    if npz_path.exists():
        with np.load(npz_path) as data:
            for k in data.files:
                out[k] = data[k]
    return out


def tabulate_md(rows: list[dict[str, Any]], columns: list[str] | None = None) -> str:
    """Render a list of row dicts as a GitHub-flavored Markdown table."""
    if not rows:
        return "_No data._"
    cols = columns or list(rows[0].keys())
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [header, sep]
    for r in rows:
        vals = []
        for c in cols:
            v = r.get(c, "")
            if isinstance(v, float):
                vals.append(f"{v:.4g}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)