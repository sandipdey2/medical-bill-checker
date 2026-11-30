"""P2-style z-scores and robust (median / MAD) statistics against reference rates."""

from __future__ import annotations

import math

import numpy as np

from .rates import rates_for_code

MAD_TO_SIGMA = 1.4826  # consistent estimator of the std. dev. for a normal distribution


def z_score(value: float, values: list[float] | np.ndarray) -> float | None:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size < 2:
        return None
    mu = float(arr.mean())
    sd = float(arr.std(ddof=1))
    if sd <= 0:
        return 0.0
    return (float(value) - mu) / sd


def robust_z_score(value: float, values: list[float] | np.ndarray) -> float | None:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size < 2:
        return None
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    scale = MAD_TO_SIGMA * mad
    if scale <= 0:
        return 0.0
    return (float(value) - med) / scale


def welch_t(a: list[float] | np.ndarray, b: list[float] | np.ndarray) -> dict | None:
    """Two-sample Welch t-test. Returns t, df, and a two-sided p-value (regularized incomplete beta)."""
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    x, y = x[np.isfinite(x)], y[np.isfinite(y)]
    if x.size < 2 or y.size < 2:
        return None
    mx, my = float(x.mean()), float(y.mean())
    vx, vy = float(x.var(ddof=1)), float(y.var(ddof=1))
    nx, ny = x.size, y.size
    denom = math.sqrt(vx / nx + vy / ny)
    if denom <= 0:
        return {"t": 0.0, "df": float(nx + ny - 2), "p_value": 1.0, "mean_diff": mx - my}
    t = (mx - my) / denom
    df_num = (vx / nx + vy / ny) ** 2
    df_den = (vx / nx) ** 2 / (nx - 1) + (vy / ny) ** 2 / (ny - 1)
    df = df_num / df_den if df_den else float(nx + ny - 2)
    p = _student_t_sf_two_sided(abs(t), df)
    return {"t": t, "df": df, "p_value": p, "mean_diff": mx - my}


def _student_t_sf_two_sided(t: float, df: float) -> float:
    try:
        from scipy.stats import t as student_t

        return float(2 * student_t.sf(t, df))
    except Exception:
        # conservative fallback if scipy is unavailable
        return 1.0 if t < 1.96 else 0.05


def line_stats(code: str, billed: float, column: str = "medicare_avg_allowed") -> dict:
    """Z-score and robust z of a billed amount versus the sample reference column for that code."""
    table = rates_for_code(code)
    refs = table[column].astype(float).tolist() if column in table.columns else []
    submitted = table["medicare_avg_submitted"].astype(float).tolist() if "medicare_avg_submitted" in table.columns else []
    out = {
        "code": str(code).upper(),
        "billed": float(billed),
        "n_reference": len(refs),
        "reference_column": column,
        "reference_mean": float(np.mean(refs)) if refs else None,
        "reference_median": float(np.median(refs)) if refs else None,
        "z_score": z_score(billed, refs) if refs else None,
        "robust_z": robust_z_score(billed, refs) if refs else None,
        "z_score_vs_submitted": z_score(billed, submitted) if submitted else None,
        "robust_z_vs_submitted": robust_z_score(billed, submitted) if submitted else None,
    }
    return out


def ratio(billed: float, reference: float | None) -> float | None:
    if reference is None or float(reference) == 0:
        return None
    return float(billed) / float(reference)
