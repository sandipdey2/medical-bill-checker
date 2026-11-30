"""Quality gate on held-out classifier metrics."""

from __future__ import annotations

import json

import pandas as pd
from sklearn.metrics import precision_score, recall_score, roc_auc_score

from billcheck.classifier import FEATURE_NAMES, load_model
from billcheck.config import params_section
from billcheck.paths import models_dir

from .common import processed_dir, write_json


class QualityGateError(RuntimeError):
    pass


def _threshold() -> float:
    train_cfg = params_section("train")
    threshold = float(train_cfg.get("threshold") or 0.5)
    meta = models_dir() / "flag_classifier_meta.json"
    if meta.is_file():
        threshold = float(json.loads(meta.read_text()).get("threshold") or threshold)
    return threshold


def run() -> dict:
    cfg = params_section("evaluate")
    threshold = _threshold()
    test = pd.read_parquet(processed_dir() / "test.parquet")
    pipe = load_model()
    if pipe is None:
        raise QualityGateError("trained model missing")
    proba = pipe.predict_proba(test[list(FEATURE_NAMES)].to_numpy())[:, 1]
    pred = (proba >= threshold).astype(int)
    y = test["y"].to_numpy()
    metrics = {
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, proba)),
        "threshold": threshold,
        "passed": True,
        "failures": [],
    }
    checks = {
        "min_precision": (metrics["precision"], float(cfg.get("min_precision") or 0.7)),
        "min_recall": (metrics["recall"], float(cfg.get("min_recall") or 0.8)),
        "min_roc_auc": (metrics["roc_auc"], float(cfg.get("min_roc_auc") or 0.8)),
    }
    for name, (value, floor) in checks.items():
        if value < floor:
            metrics["failures"].append(f"{name}: {value:.3f} < {floor}")
    metrics["passed"] = not metrics["failures"]
    write_json(processed_dir().parent.parent / "reports" / "quality.json", metrics)
    return metrics


if __name__ == "__main__":
    metrics = run()
    print(json.dumps(metrics, indent=2))
    if not metrics.get("passed"):
        raise SystemExit("quality gate failed: " + "; ".join(metrics.get("failures") or []))
