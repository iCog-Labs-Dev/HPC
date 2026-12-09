"""Uncertainty quantification, paired comparisons, and curve fitting (NumPy/SciPy)."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from scipy import optimize


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score confidence interval for a binomial proportion ``k / n``."""
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return (max(0.0, float(center - half)), min(1.0, float(center + half)))


def bootstrap_ci(
    x: np.ndarray | list[float],
    stat: Callable[[np.ndarray], float] = np.mean,
    n_boot: int = 2000,
    alpha: float = 0.05,
    rng: np.random.Generator | None = None,
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for ``stat(x)``."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0:
        return (float("nan"), float("nan"))
    gen = rng if rng is not None else np.random.default_rng(0)
    idx = gen.integers(0, arr.size, size=(int(n_boot), arr.size))
    boots = np.array([stat(arr[row]) for row in idx], dtype=np.float64)
    lo = float(np.percentile(boots, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boots, 100.0 * (1.0 - alpha / 2.0)))
    return (lo, hi)


def mean_sem(x: np.ndarray | list[float]) -> tuple[float, float]:
    """Return ``(mean, sem)`` over samples."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0:
        return (float("nan"), float("nan"))
    mean = float(np.mean(arr))
    sem = float(np.std(arr, ddof=1) / np.sqrt(arr.size)) if arr.size > 1 else 0.0
    return (mean, sem)


def paired_difference(
    a: np.ndarray | list[float],
    b: np.ndarray | list[float],
    rng: np.random.Generator | None = None,
) -> dict[str, float]:
    """Paired bootstrap CI for ``mean(a - b)`` on identical inputs."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    m, s = mean_sem(diff)
    lo, hi = bootstrap_ci(diff, stat=np.mean, rng=rng)
    return {"mean": m, "sem": s, "ci_lo": lo, "ci_hi": hi}


def fit_power_law(
    x: np.ndarray | list[float], y: np.ndarray | list[float]
) -> tuple[float, float, float, float]:
    """Fit ``log y = log c + p log x``; returns ``(c, p, p_stderr, r2)``."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    mask = (x_arr > 0) & (y_arr > 0) & np.isfinite(x_arr) & np.isfinite(y_arr)
    lx, ly = np.log(x_arr[mask]), np.log(y_arr[mask])
    if lx.size < 2:
        return (float("nan"), float("nan"), float("nan"), float("nan"))
    p, log_c = np.polyfit(lx, ly, 1)
    pred = log_c + p * lx
    ss_res = float(np.sum((ly - pred) ** 2))
    ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    dof = max(1, lx.size - 2)
    sxx = float(np.sum((lx - np.mean(lx)) ** 2))
    p_stderr = float(np.sqrt((ss_res / dof) / sxx)) if sxx > 0 else float("nan")
    return (float(np.exp(log_c)), float(p), p_stderr, float(r2))


def fit_logistic(
    x: np.ndarray | list[float], y: np.ndarray | list[float]
) -> tuple[float, float]:
    """Fit ``1 / (1 + exp((x - x50) / w))``; returns ``(x50, width)``."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)

    def _model(xv, x50, w):
        return 1.0 / (1.0 + np.exp(np.clip((xv - x50) / max(w, 1e-6), -60, 60)))

    p0 = [float(np.median(x_arr)), max(float(np.std(x_arr)) * 0.25, 1e-3)]
    try:
        popt, _ = optimize.curve_fit(_model, x_arr, y_arr, p0=p0, maxfev=5000)
        return (float(popt[0]), float(popt[1]))
    except Exception:
        return (crossing_point(x_arr, y_arr, 0.5), float("nan"))


def crossing_point(
    x: np.ndarray | list[float], y: np.ndarray | list[float], level: float
) -> float:
    """Linearly interpolate where ``y(x)`` crosses ``level``."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    order = np.argsort(x_arr)
    x_arr, y_arr = x_arr[order], y_arr[order]
    for i in range(len(x_arr) - 1):
        y0, y1 = y_arr[i], y_arr[i + 1]
        if (y0 >= level >= y1) or (y0 <= level <= y1):
            if y1 == y0:
                return float(x_arr[i])
            return float(x_arr[i] + (level - y0) / (y1 - y0) * (x_arr[i + 1] - x_arr[i]))
    return float("nan")


def summarize(
    values_per_seed: np.ndarray | list[float], rng: np.random.Generator | None = None
) -> dict[str, Any]:
    """Return uniform summary dict ``{mean, sem, ci_lo, ci_hi, n}``."""
    arr = np.asarray(values_per_seed, dtype=np.float64)
    m, s = mean_sem(arr)
    lo, hi = bootstrap_ci(arr, stat=np.mean, rng=rng)
    return {"mean": m, "sem": s, "ci_lo": lo, "ci_hi": hi, "n": int(arr.size)}