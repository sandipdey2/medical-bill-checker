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
    try:
        snapshot.save_html(str(html_path))
    except Exception:
        html_path = None
    result = {"status": "ok", "html": str(html_path) if html_path else None, "n_reference": int(len(ref)), "n_current": int(len(cur))}
    write_json(out_dir.parent / "drift_summary.json", result)
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
