"""Evidently drift report when the package is installed; otherwise skip with a clear status."""

from __future__ import annotations

import json

import pandas as pd

from billcheck.classifier import FEATURE_NAMES

from .common import processed_dir, write_json


def run() -> dict:
    ref = pd.read_parquet(processed_dir() / "train.parquet")
    cur = pd.read_parquet(processed_dir() / "test.parquet")
    cols = list(FEATURE_NAMES)
    out_dir = processed_dir().parent.parent / "reports" / "drift"
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        from evidently import DataDefinition, Dataset, Report
        from evidently.presets import DataDriftPreset
    except ImportError:
        result = {"status": "skipped", "reason": "evidently is not installed (see requirements-mlops.txt)"}
        write_json(out_dir.parent / "drift_summary.json", result)
        return result
    # Evidently 0.7 API
    defn = DataDefinition(numerical_columns=cols)
    report = Report(metrics=[DataDriftPreset()])
    snapshot = report.run(
        current_data=Dataset.from_pandas(cur[cols], data_definition=defn),
        reference_data=Dataset.from_pandas(ref[cols], data_definition=defn),
    )
    html_path = out_dir / "data_drift.html"
    json_path = out_dir / "data_drift.json"
    try:
        snapshot.save_html(str(html_path))
    except Exception:
        html_path = None
    raw = snapshot.dict()
    json_path.write_text(json.dumps(raw, indent=2, default=str), encoding="utf-8")
    drifted, per_column = None, {}
    for m in raw.get("metrics") or []:
        mid = str(m.get("metric_id") or "")
        val = m.get("value")
        if mid.startswith("DriftedColumnsCount") and isinstance(val, dict):
            drifted = {"count": int(val.get("count") or 0), "share": float(val.get("share") or 0.0)}
        elif mid.startswith("ValueDrift(column=") and isinstance(val, (int, float)):
            per_column[mid[len("ValueDrift(column="):-1]] = float(val)
    root = out_dir.parent.parent
    result = {
        "status": "ok",
        "comparison": "train_states_vs_test_states (classifier features)",
        "evidently_version": _evidently_version(),
        "n_reference": int(len(ref)),
        "n_current": int(len(cur)),
        "drifted_columns": drifted,
        "column_drift_scores": per_column,
        "html": str(html_path.relative_to(root)) if html_path else None,
        "json": str(json_path.relative_to(root)),
        "note": "Scores come from Evidently's default per-column test (normed Wasserstein distance above 1000 rows, K-S p-value below). A column is drifted past its default threshold; the dataset is drifted when share >= 0.5.",
    }
    write_json(out_dir.parent / "drift_summary.json", result)
    return result


def _evidently_version() -> str | None:
    try:
        from importlib.metadata import version

        return version("evidently")
    except Exception:
        return None


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
