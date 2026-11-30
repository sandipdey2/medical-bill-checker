"""KS, PSI, and chi-square drift statistics with Benjamini-Hochberg adjustment.

A moderate PSI without a significant KS or chi-square test (BH-adjusted) is a watch, not an alert.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp

from billcheck.classifier import FEATURE_NAMES
from billcheck.config import params_section
from billcheck.paths import reports_dir


def psi(expected: np.ndarray, actual: np.ndarray, n_bins: int = 8, eps: float = 1e-4) -> float:
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    expected, actual = expected[np.isfinite(expected)], actual[np.isfinite(actual)]
    if expected.size == 0 or actual.size == 0:
        return 0.0
    qs = np.quantile(expected, np.linspace(0, 1, n_bins + 1))
    qs[0], qs[-1] = -np.inf, np.inf
    # unique edges
    edges = np.unique(qs[np.isfinite(qs)])
    if edges.size < 3:
        return 0.0
    e_counts = np.histogram(expected, bins=np.r_[-np.inf, edges[1:-1], np.inf])[0].astype(float)
    a_counts = np.histogram(actual, bins=np.r_[-np.inf, edges[1:-1], np.inf])[0].astype(float)
    e_p = e_counts / e_counts.sum() + eps
    a_p = a_counts / a_counts.sum() + eps
    e_p, a_p = e_p / e_p.sum(), a_p / a_p.sum()
    return float(np.sum((a_p - e_p) * np.log(a_p / e_p)))


def bh_adjust(pvals: list[float]) -> list[float]:
    n = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(n, dtype=float)
    running = 1.0
    for rank, idx in enumerate(order[::-1], start=0):
        k = n - rank
        running = min(running, pvals[idx] * n / k)
        adj[idx] = min(1.0, running)
    return adj.tolist()


def compare_numeric(ref: pd.DataFrame, cur: pd.DataFrame, columns: list[str], n_bins: int, eps: float, psi_stable: float, psi_major: float, alpha: float) -> dict:
    rows = []
    for col in columns:
        if col not in ref.columns or col not in cur.columns:
            continue
        a, b = ref[col].astype(float).to_numpy(), cur[col].astype(float).to_numpy()
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        if a.size < 5 or b.size < 5:
            continue
        ks_stat, ks_p = ks_2samp(a, b)
        val = psi(a, b, n_bins=n_bins, eps=eps)
        if val < psi_stable:
            band = "stable"
        elif val < psi_major:
            band = "watch"
        else:
            band = "alert"
        rows.append({"column": col, "ks_stat": float(ks_stat), "ks_p": float(ks_p), "psi": float(val), "psi_band": band})
    if rows:
        adj = bh_adjust([r["ks_p"] for r in rows])
        for r, p in zip(rows, adj):
            r["ks_p_bh"] = p
            r["ks_significant"] = p < alpha
            # With hundreds of thousands of CMS rows, KS can be significant for
            # tiny shifts. PSI is the practical effect-size; a stable PSI stays stable.
            if r["psi_band"] == "stable":
                r["decision"] = "stable"
            elif r["psi_band"] == "alert" and r["ks_significant"]:
                r["decision"] = "alert"
            else:
                r["decision"] = "watch"
    return {"numeric": rows}


def compare_categorical(ref: pd.Series, cur: pd.Series) -> dict:
    levels = sorted(set(ref.dropna().astype(str)) | set(cur.dropna().astype(str)))
    if len(levels) < 2:
        return {"chi2": None, "p_value": None, "levels": levels}
    table = np.array([[(ref.astype(str) == lv).sum(), (cur.astype(str) == lv).sum()] for lv in levels], dtype=float)
    # chi2_contingency wants rows as categories, cols as samples
    chi2, p, dof, _ = chi2_contingency(table)
    return {"chi2": float(chi2), "p_value": float(p), "dof": int(dof), "levels": levels}


def _yoy_frames():
    """Align 2023 and 2024 CMS rows on (state, code, place of service)."""
    from billcheck.cms_data import GEO_2023, GEO_2024
    from billcheck.paths import processed_dir as pdir

    p23 = pdir() / GEO_2023
    p24 = pdir() / GEO_2024
    if not (p23.is_file() and p24.is_file()):
        return None, None
    a = pd.read_parquet(p23)
    b = pd.read_parquet(p24)
    keys = ["geo_desc", "code", "place_of_service"]
    if "geo_lvl" in a.columns:
        a = a[a["geo_lvl"] == "State"] if "geo_lvl" in a.columns else a
    if "geo_lvl" in b.columns:
        b = b[b["geo_lvl"] == "State"]
    a = a.copy()
    b = b.copy()
    a["ratio"] = np.where(pd.to_numeric(a["medicare_avg_allowed"], errors="coerce") > 0,
                          pd.to_numeric(a["medicare_avg_submitted"], errors="coerce") / pd.to_numeric(a["medicare_avg_allowed"], errors="coerce"),
                          np.nan)
    b["ratio"] = np.where(pd.to_numeric(b["medicare_avg_allowed"], errors="coerce") > 0,
                          pd.to_numeric(b["medicare_avg_submitted"], errors="coerce") / pd.to_numeric(b["medicare_avg_allowed"], errors="coerce"),
                          np.nan)
    merged_index = a[keys].merge(b[keys], on=keys, how="inner")
    a = a.merge(merged_index, on=keys, how="inner")
    b = b.merge(merged_index, on=keys, how="inner")
    return a, b


def run() -> dict:
    from billcheck.mlops.common import processed_dir, write_json

    cfg = params_section("drift_stats")
    kwargs = dict(
        n_bins=int(cfg.get("n_bins") or 8),
        eps=float(cfg.get("epsilon") or 1e-4),
        psi_stable=float(cfg.get("psi_stable_max") or 0.10),
        psi_major=float(cfg.get("psi_major_min") or 0.25),
        alpha=float(cfg.get("alpha") or 0.05),
    )
    report: dict = {"comparison": "cms_geo_2023_vs_2024"}
    ref, cur = _yoy_frames()
    if ref is not None and cur is not None and len(ref) and len(cur):
        cols = [c for c in ("medicare_avg_submitted", "medicare_avg_allowed", "ratio", "tot_services") if c in ref.columns and c in cur.columns]
        report.update(compare_numeric(ref, cur, cols, **kwargs))
        report["n_reference"] = int(len(ref))
        report["n_current"] = int(len(cur))
        report["year_reference"] = 2023
        report["year_current"] = 2024
        report["keys"] = "geo_desc, code, place_of_service (state-level overlap)"
    else:
        # Fallback: compare the classifier train/test split (not year-over-year).
        ref = pd.read_parquet(processed_dir() / "train.parquet")
        cur = pd.read_parquet(processed_dir() / "test.parquet")
        report["comparison"] = "train_vs_test_fallback"
        report.update(compare_numeric(ref, cur, list(FEATURE_NAMES), **kwargs))
        report["code_chi2"] = compare_categorical(ref.get("code", pd.Series(dtype=str)), cur.get("code", pd.Series(dtype=str)))
        report["n_reference"] = int(len(ref))
        report["n_current"] = int(len(cur))
    write_json(reports_dir() / "drift_stats.json", report)
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
