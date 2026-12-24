"""Uncertainty quantification, paired comparisons, and curve fitting (NumPy/SciPy)."""

from __future__ import annotations

import math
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


def fit_exponential_law(
    x: np.ndarray | list[float], y: np.ndarray | list[float]
) -> tuple[float, float, float, float]:
    """Fit ``ln y = a + b * x``; returns ``(a, b, b_stderr, r2)``."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x_arr) & np.isfinite(y_arr) & (y_arr > 0.0)
    xv, ly = x_arr[mask], np.log(y_arr[mask])
    if xv.size < 2:
        return (float("nan"), float("nan"), float("nan"), float("nan"))
    b, a = np.polyfit(xv, ly, 1)
    pred = a + b * xv
    ss_res = float(np.sum((ly - pred) ** 2))
    ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 1.0
    dof = max(1, xv.size - 2)
    sxx = float(np.sum((xv - np.mean(xv)) ** 2))
    b_stderr = float(np.sqrt((ss_res / dof) / sxx)) if sxx > 0.0 else float("nan")
    return (float(a), float(b), b_stderr, float(r2))


def compare_growth_models(
    N: np.ndarray | list[float],
    K: np.ndarray | list[float],
    n_boot: int = 1000,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Compare exponential (``ln K = a + alpha N``) vs power law (``ln K = c + p ln N``) by AIC."""
    x = np.asarray(N, dtype=np.float64)
    y = np.asarray(K, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y) & (x > 0.0) & (y > 0.0)
    x, y = x[mask], y[mask]
    n_pts = int(x.size)
    if n_pts < 3:
        return {
            "preferred": "insufficient_data",
            "delta_aic_power_minus_exp": float("nan"),
            "alpha_hat": float("nan"),
            "alpha_ci": (float("nan"), float("nan")),
            "p_hat": float("nan"),
            "p_ci": (float("nan"), float("nan")),
            "r2_exp": float("nan"),
            "r2_power": float("nan"),
        }

    ly = np.log(y)
    lx = np.log(x)
    a_exp, alpha_hat, alpha_se, r2_exp = fit_exponential_law(x, y)
    c_pow, p_hat, p_se, r2_pow = fit_power_law(x, y)

    rss_exp = max(float(np.sum((ly - (a_exp + alpha_hat * x)) ** 2)), 1e-30)
    rss_pow = max(float(np.sum((ly - (np.log(max(c_pow, 1e-30)) + p_hat * lx)) ** 2)), 1e-30)
    # Same parameter count (k=2) on identical log-scale response ly -> AIC = n * ln(RSS/n) + 2k
    aic_exp = n_pts * np.log(rss_exp / n_pts) + 4.0
    aic_pow = n_pts * np.log(rss_pow / n_pts) + 4.0
    delta_aic = float(aic_pow - aic_exp)  # > 0 favors exponential; >= 4 is strong preference

    gen = rng if rng is not None else np.random.default_rng(0)
    alphas, ps = [], []
    for _ in range(int(n_boot)):
        idx = gen.integers(0, n_pts, size=n_pts)
        if np.unique(x[idx]).size < 2:
            continue
        _, ab, _, _ = fit_exponential_law(x[idx], y[idx])
        _, pb, _, _ = fit_power_law(x[idx], y[idx])
        if np.isfinite(ab):
            alphas.append(ab)
        if np.isfinite(pb):
            ps.append(pb)
    alpha_ci = (
        (float(np.percentile(alphas, 2.5)), float(np.percentile(alphas, 97.5)))
        if alphas
        else (float("nan"), float("nan"))
    )
    p_ci = (
        (float(np.percentile(ps, 2.5)), float(np.percentile(ps, 97.5)))
        if ps
        else (float("nan"), float("nan"))
    )
    if delta_aic >= 4.0:
        preferred = "exponential"
    elif delta_aic <= -4.0:
        preferred = "power"
    else:
        preferred = "indistinguishable"

    return {
        "preferred": preferred,
        "delta_aic_power_minus_exp": delta_aic,
        "aic_exp": float(aic_exp),
        "aic_power": float(aic_pow),
        "alpha_hat": float(alpha_hat),
        "alpha_stderr": float(alpha_se),
        "alpha_ci": alpha_ci,
        "p_hat": float(p_hat),
        "p_stderr": float(p_se),
        "p_ci": p_ci,
        "r2_exp": float(r2_exp),
        "r2_power": float(r2_pow),
    }


def censor_aware_growth_fit(
    N: list[float] | np.ndarray,
    K: list[float] | np.ndarray,
    censored: list[bool] | np.ndarray,
    n_boot: int = 1000,
    min_points: int = 4,
) -> dict[str, Any]:
    """Growth-law comparison that uses only uncensored capacity values.

    ``censored[i]`` is True when ``K[i]`` is not a real crossing (grid maximum reached, or no stable
    point). Fewer than ``min_points`` usable points gives ``preferred = "insufficient_uncensored_data"``
    so the caller records ``not_tested`` instead of a verdict biased by the grid cap.
    """
    x = np.asarray(N, dtype=np.float64)
    y = np.asarray(K, dtype=np.float64)
    c = np.asarray(censored, dtype=bool)
    keep = ~c & np.isfinite(y)
    out = compare_growth_models(x[keep], y[keep], n_boot=n_boot)
    out["n_used"] = int(keep.sum())
    out["n_censored"] = int((~keep).sum())
    if int(keep.sum()) < int(min_points):
        out["preferred"] = "insufficient_uncensored_data"
    return out


def decreasing_trend_test(
    x: list[float] | np.ndarray,
    fails: list[int] | np.ndarray,
    trials: list[int] | np.ndarray,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """One-sided Cochran-Armitage test that the failure proportion decreases with ``x``.

    Zero failures everywhere is the best possible outcome and counts as supported (``any_failures`` False);
    a logit-slope fit cannot represent it.
    """
    xs = np.asarray(x, dtype=np.float64)
    f = np.asarray(fails, dtype=np.float64)
    n = np.asarray(trials, dtype=np.float64)
    total_f, total_n = float(f.sum()), float(n.sum())
    if total_n <= 0:
        return {"any_failures": False, "z": float("nan"), "p_one_sided": float("nan"), "supported": False, "p_hat": float("nan")}
    p_hat = total_f / total_n
    if total_f == 0.0:
        return {"any_failures": False, "z": float("nan"), "p_one_sided": float("nan"), "supported": True, "p_hat": 0.0}
    xc = xs - float(np.sum(n * xs) / total_n)
    var = p_hat * (1.0 - p_hat) * float(np.sum(n * xc**2))
    if var <= 0.0:
        return {"any_failures": True, "z": float("nan"), "p_one_sided": float("nan"), "supported": False, "p_hat": p_hat}
    z = float(np.sum(xc * f) / np.sqrt(var))
    p_one = float(0.5 * math.erfc(-z / math.sqrt(2.0)))
    return {"any_failures": True, "z": z, "p_one_sided": p_one, "supported": bool(z < 0.0 and p_one < alpha), "p_hat": p_hat}


def mcnemar_exact(b01: int, b10: int) -> float:
    """Two-sided exact McNemar p-value for paired discordant counts ``(b01, b10)``."""
    from scipy import stats as scipy_stats

    n_disc = int(b01) + int(b10)
    if n_disc == 0:
        return 1.0
    k = min(int(b01), int(b10))
    return float(scipy_stats.binomtest(k, n_disc, 0.5, alternative="two-sided").pvalue)
