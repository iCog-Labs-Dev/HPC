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


def capacity_stab_ex(
    K_grid: jax.Array | np.ndarray, stab_frac: jax.Array | np.ndarray, level: float = 0.99
) -> tuple[float, str]:
    """Like :func:`capacity_stab` but also says whether the value is a real crossing.

    Status is ``"crossed"`` (a true capacity), ``"censored_high"`` (every grid point passed, so the value
    is only a lower bound equal to the grid maximum) or ``"never_stable"`` (no grid point passed, value NaN).
    Growth-law fits must use only ``"crossed"`` values.
    """
    k_arr = np.asarray(K_grid, dtype=np.float64)
    s_arr = np.asarray(stab_frac, dtype=np.float64)
    if np.all(s_arr < level):
        return float("nan"), "never_stable"
    if np.all(s_arr >= level):
        return float(np.max(k_arr)), "censored_high"
    v = _crossing(k_arr, s_arr, level)
    return v, ("crossed" if np.isfinite(v) else "never_stable")


def capacity_half_ex(K_grid: jax.Array | np.ndarray, success_frac: jax.Array | np.ndarray) -> tuple[float, str]:
    """Like :func:`capacity_half` with the same ``crossed`` / ``censored_high`` / ``never_stable`` status."""
    k_arr = np.asarray(K_grid, dtype=np.float64)
    s_arr = np.asarray(success_frac, dtype=np.float64)
    v = _crossing(k_arr, s_arr, 0.5)
    if np.isfinite(v):
        return v, "crossed"
    if np.all(s_arr >= 0.5):
        return float(np.max(k_arr)), "censored_high"
    return float("nan"), "never_stable"


def fixed_point_flags(model: object, patterns: jax.Array) -> jax.Array:
    """Per-pattern fixed-point flags; uses ``model.is_fixed_point_batch`` when available.

    The batch method exists for models whose per-pattern check is expensive (the official JKU layer makes
    one host callback per pattern under ``vmap``) or can be done as one matrix product.
    """
    batch = getattr(model, "is_fixed_point_batch", None)
    if batch is not None:
        return batch(patterns)
    return jax.vmap(model.is_fixed_point)(patterns)  # type: ignore[attr-defined]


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


def exact_all_units(out: jax.Array, targets: jax.Array) -> jax.Array:
    """Return ``(B,)`` bool mask where all ``N`` units match ``targets`` exactly (no complement)."""
    S2 = jnp.atleast_2d(jnp.asarray(out))
    T2 = jnp.atleast_2d(jnp.asarray(targets))
    return jnp.all(S2 == T2, axis=-1)


def all_fixed_fraction(flags: jax.Array) -> float:
    """Return 1.0 if every pattern in a draw is a fixed point, else 0.0 (or mean over draws)."""
    arr = jnp.asarray(flags, dtype=jnp.bool_)
    if arr.ndim == 1:
        return float(jnp.all(arr))
    return float(jnp.mean(jnp.all(arr, axis=-1)))


def log_capacity_rate(
    N_list: jax.Array | np.ndarray | list[float],
    K_star: jax.Array | np.ndarray | list[float],
) -> float:
    """Slope ``alpha_hat`` of ``ln K*`` against ``N`` (returns ``nan`` if < 2 valid points)."""
    x = np.asarray(N_list, dtype=np.float64)
    y = np.asarray(K_star, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y) & (y > 0.0)
    if int(np.sum(mask)) < 2:
        return float("nan")
    slope, _ = np.polyfit(x[mask], np.log(y[mask]), 1)
    return float(slope)


def separation_stats(patterns: jax.Array) -> dict[str, float]:
    """Summary statistics (min, median, mean) of Ramsauer separation ``Delta_i``."""
    X = jnp.asarray(patterns, dtype=jnp.float64)
    K = X.shape[0]
    if K <= 1:
        return {"min": float("inf"), "median": float("inf"), "mean": float("inf")}
    gram = X @ X.T
    self_dots = jnp.diag(gram)
    masked = gram.at[jnp.diag_indices(K)].set(-jnp.inf)
    deltas = np.asarray(self_dots - jnp.max(masked, axis=-1), dtype=np.float64)
    return {
        "min": float(np.min(deltas)),
        "median": float(np.median(deltas)),
        "mean": float(np.mean(deltas)),
    }


def one_step_error(out_continuous: jax.Array, targets: jax.Array) -> jax.Array:
    """Per-sample Euclidean error ``||o - target||_2`` for Ramsauer Theorem 5 bound checks."""
    O2 = jnp.atleast_2d(jnp.asarray(out_continuous, dtype=jnp.float64))
    T2 = jnp.atleast_2d(jnp.asarray(targets, dtype=jnp.float64))
    return jnp.linalg.norm(O2 - T2, axis=-1)
