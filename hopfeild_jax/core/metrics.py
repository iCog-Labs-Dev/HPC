"""Model-independent evaluation metrics for associative memory experiments."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np


def overlaps(S: jax.Array, Xi: jax.Array) -> jax.Array:
    """Normalized overlap matrix ``(B, K)`` in ``[-1, 1]``."""
    S2 = jnp.atleast_2d(jnp.asarray(S))
    Xi2 = jnp.atleast_2d(jnp.asarray(Xi))
    N = S2.shape[-1]
    return (S2 @ Xi2.T) / N


def best_match(S: jax.Array, Xi: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return ``(idx, signed_overlap, abs_overlap)`` for the closest memory per row (D3)."""
    ov = overlaps(S, Xi)
    abs_ov = jnp.abs(ov)
    idx = jnp.argmax(abs_ov, axis=-1)
    rows = jnp.arange(ov.shape[0])
    signed = ov[rows, idx]
    return idx, signed, abs_ov[rows, idx]


def recalled(
    S: jax.Array, Xi: jax.Array, target_idx: jax.Array, thresh: float = 0.95
) -> jax.Array:
    """Return ``(B,)`` bool mask where ``|overlap(target)| >= thresh``."""
    ov = overlaps(S, Xi)
    rows = jnp.arange(ov.shape[0])
    target_ov = jnp.abs(ov[rows, jnp.asarray(target_idx)])
    return target_ov >= thresh


def exact_recall(S: jax.Array, targets: jax.Array) -> jax.Array:
    """Return ``(B,)`` bool mask for exact match to ``targets`` or ``-targets``."""
    S2 = jnp.atleast_2d(jnp.asarray(S))
    T2 = jnp.atleast_2d(jnp.asarray(targets))
    return jnp.logical_or(jnp.all(S2 == T2, axis=-1), jnp.all(S2 == -T2, axis=-1))


def bit_error_fraction(
    S: jax.Array, targets: jax.Array, allow_complement: bool = True
) -> jax.Array:
    """Fraction of differing bits per row, optionally taking min over complement."""
    S2 = jnp.atleast_2d(jnp.asarray(S))
    T2 = jnp.atleast_2d(jnp.asarray(targets))
    err_pos = jnp.mean(S2 != T2, axis=-1)
    if not allow_complement:
        return err_pos
    err_neg = jnp.mean(S2 != -T2, axis=-1)
    return jnp.minimum(err_pos, err_neg)


def retrieval_success_rate(recalled_mask: jax.Array) -> float:
    """Mean of a boolean recall mask."""
    return float(jnp.mean(jnp.asarray(recalled_mask, dtype=jnp.float64)))


def spurious_fraction(
    S: jax.Array, Xi: jax.Array, converged: jax.Array, thresh: float = 0.95
) -> float:
    """Fraction of converged states not within ``thresh`` of any memory or complement."""
    conv = jnp.asarray(converged, dtype=jnp.bool_)
    n_conv = int(jnp.sum(conv))
    if n_conv == 0:
        return float("nan")
    _, _, abs_ov = best_match(S, Xi)
    is_spurious = jnp.logical_and(conv, abs_ov < thresh)
    return float(jnp.sum(is_spurious) / n_conv)


def stability_fraction(is_fixed_flags: jax.Array) -> float:
    """Fraction of stored memories that are exact fixed points."""
    return float(jnp.mean(jnp.asarray(is_fixed_flags, dtype=jnp.float64)))


def _crossing(x: np.ndarray, y: np.ndarray, level: float) -> float:
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    order = np.argsort(x_arr)
    x_arr, y_arr = x_arr[order], y_arr[order]
    for i in range(len(x_arr) - 1):
        y0, y1 = y_arr[i], y_arr[i + 1]
        if (y0 >= level >= y1) or (y0 <= level <= y1):
            if y1 == y0:
                return float(x_arr[i])
            frac = (level - y0) / (y1 - y0)
            return float(x_arr[i] + frac * (x_arr[i + 1] - x_arr[i]))
    return float("nan")


def capacity_stab(K_grid: jax.Array | np.ndarray, stab_frac: jax.Array | np.ndarray, level: float = 0.99) -> float:
    """Largest ``K`` with stability fraction >= ``level`` (linearly interpolated)."""
    k_arr = np.asarray(K_grid, dtype=np.float64)
    s_arr = np.asarray(stab_frac, dtype=np.float64)
    if np.all(s_arr < level):
        return float("nan")
    if np.all(s_arr >= level):
        return float(np.max(k_arr))
    return _crossing(k_arr, s_arr, level)


def capacity_half(K_grid: jax.Array | np.ndarray, success_frac: jax.Array | np.ndarray) -> float:
    """``K`` at which the retrieval success curve crosses 0.5."""
    return _crossing(np.asarray(K_grid), np.asarray(success_frac), 0.5)


def energy_gap(E_memory: jax.Array, E_other: jax.Array) -> float:
    """Mean energy difference ``E_other - E_memory``."""
    return float(jnp.mean(jnp.asarray(E_other) - jnp.asarray(E_memory)))


def basin_radius(
    dist_grid: jax.Array | np.ndarray,
    success_frac: jax.Array | np.ndarray,
    level: float = 0.5,
) -> float:
    """Largest corruption distance at which retrieval success >= ``level``."""
    return _crossing(np.asarray(dist_grid), np.asarray(success_frac), level)


def error_histogram(final_errors: jax.Array, N: int) -> jax.Array:
    """Integer error count histogram over bins ``0..N``."""
    errs = jnp.asarray(final_errors, dtype=jnp.int32)
    return jnp.bincount(errs, length=int(N) + 1)


def overlap_profile(ov: jax.Array) -> dict[str, float]:
    """Mean largest overlap, second-largest overlap, and their ratio (winner-take-all)."""
    arr = jnp.sort(jnp.abs(jnp.atleast_2d(jnp.asarray(ov))), axis=-1)
    top1 = arr[:, -1]
    top2 = arr[:, -2] if arr.shape[-1] >= 2 else jnp.zeros_like(top1)
    ratio = jnp.mean(top1 / jnp.maximum(top2, 1e-12))
    return {
        "top1": float(jnp.mean(top1)),
        "top2": float(jnp.mean(top2)),
        "ratio": float(ratio),
    }


def participation_ratio(weights: jax.Array) -> float:
    """Effective number of active memories ``(sum w)^2 / sum w^2``."""
    w = jnp.abs(jnp.asarray(weights, dtype=jnp.float64))
    denom = jnp.sum(w * w, axis=-1)
    num = jnp.sum(w, axis=-1) ** 2
    pr = jnp.where(denom > 0, num / jnp.maximum(denom, 1e-30), 0.0)
    return float(jnp.mean(pr))


def cost_to_solution(steps: jax.Array, cost_per_update: float, N: int) -> jax.Array:
    """Multiply-accumulates ``steps * N * cost_per_update`` in float64 (D11)."""
    return jnp.asarray(steps, dtype=jnp.float64) * float(N) * float(cost_per_update)