"""Welch t-test of billed-to-reference price ratios for flagged vs unflagged lines.

This is the P2 Welch reuse: a descriptive comparison on the prepared feature table,
not a causal claim that flags cause higher ratios.
"""

from __future__ import annotations

import json

import pandas as pd

from billcheck.stats import welch_t

from .common import processed_dir, write_json


def compare_ratios(frame: pd.DataFrame, column: str = "billed_to_allowed") -> dict:
    if column not in frame.columns or "y" not in frame.columns:
        return {"column": column, "error": "missing columns"}
    flagged = pd.to_numeric(frame.loc[frame["y"] == 1, column], errors="coerce").dropna().tolist()
    unflagged = pd.to_numeric(frame.loc[frame["y"] == 0, column], errors="coerce").dropna().tolist()
    result = welch_t(flagged, unflagged)
    out = {
        "column": column,
        "n_flagged": len(flagged),
        "n_unflagged": len(unflagged),
        "mean_flagged": float(sum(flagged) / len(flagged)) if flagged else None,
        "mean_unflagged": float(sum(unflagged) / len(unflagged)) if unflagged else None,
    }
    if result is None:
        out["welch"] = None
        out["note"] = "Need at least two finite values in each group."
        return out
    out["welch"] = {
        "t": float(result["t"]),
        "df": float(result["df"]),
        "p_value": float(result["p_value"]),
        "mean_diff": float(result["mean_diff"]),
    }
    out["note"] = (
        "Two-sided Welch t-test of this column for markup-outlier (y=1) versus other rows. "
        "The classifier label is a submitted-to-allowed percentile, so this test is "
        "descriptive and is not a causal finding."
    )
    return out


def run() -> dict:
    dest = processed_dir()
    train = pd.read_parquet(dest / "train.parquet")
    test = pd.read_parquet(dest / "test.parquet")
    # Do not Welch-test the submitted-to-allowed ratio against y: the label is
    # defined from that ratio, so the test would be circular. Compare utilization.
    column = "log_tot_services" if "log_tot_services" in train.columns else "tot_services"
    report = {
        "train": compare_ratios(train, column),
        "test": compare_ratios(test, column),
        "column": column,
        "groups": "y=1 markup-outlier vs y=0",
        "note": (
            "Welch t-test of utilization (log services) for markup-outlier vs other "
            "CMS state-code-POS rows. The label itself is a submitted-to-allowed "
            "percentile, so a test of that ratio would not be an independent result."
        ),
    }
    write_json(dest.parent.parent / "reports" / "welch_stats.json", report)
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
