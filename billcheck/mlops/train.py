"""Train StandardScaler + LogisticRegression and, when MLflow is installed, compare C values."""

from __future__ import annotations

import json

import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, precision_score, recall_score, roc_auc_score

from billcheck.classifier import FEATURE_NAMES, save, train
from billcheck.config import params_section
from billcheck.paths import models_dir

from .common import processed_dir, write_json


def _metrics(y_true, proba, threshold: float = 0.5) -> dict:
    pred = (proba >= threshold).astype(int)
    prec = float(precision_score(y_true, pred, zero_division=0))
    rec = float(recall_score(y_true, pred, zero_division=0))
    f1 = 0.0 if (prec + rec) == 0 else 2 * prec * rec / (prec + rec)
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "average_precision": float(average_precision_score(y_true, proba)),
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "accuracy": float(accuracy_score(y_true, pred)),
        "threshold": float(threshold),
        "n": int(len(y_true)),
    }


def _choose_threshold(y_true, proba, min_recall: float = 0.8) -> float:
    """Pick a threshold on the training set: highest F1 among those with recall >= min_recall, else max F1."""
    import numpy as np

    candidates = np.unique(np.quantile(proba, np.linspace(0.05, 0.95, 19)))
    scored = []
    for t in candidates:
        m = _metrics(y_true, proba, float(t))
        scored.append((m, float(t)))
    ok = [s for s in scored if s[0]["recall"] >= min_recall]
    pool = ok or scored
    m, t = max(pool, key=lambda s: (s[0]["f1"], s[0]["recall"], -s[0]["threshold"]))
    return t


def run() -> dict:
    cfg = params_section("train")
    default_threshold = float(cfg.get("threshold") or 0.5)
    min_recall = float(params_section("evaluate").get("min_recall") or 0.8)
    dest = processed_dir()
    train_df = pd.read_parquet(dest / "train.parquet")
    test_df = pd.read_parquet(dest / "test.parquet")
    X_train, y_train = train_df[list(FEATURE_NAMES)].to_numpy(), train_df["y"].to_numpy()
    X_test, y_test = test_df[list(FEATURE_NAMES)].to_numpy(), test_df["y"].to_numpy()
    grid = cfg.get("C_grid") or [cfg.get("C", 1.0)]
    results = []
    best = None
    use_mlflow = True
    try:
        import mlflow
    except ImportError:
        use_mlflow = False
        mlflow = None
    experiment = cfg.get("experiment") or "billcheck-flag-classifier"
    if use_mlflow:
        mlflow.set_experiment(experiment)
    ctx = mlflow.start_run(run_name="compare-C") if use_mlflow else None
    try:
        for C in grid:
            inner = mlflow.start_run(run_name=f"C={C}", nested=True) if use_mlflow else None
            try:
                pipe = train(X_train, y_train, C=float(C))
                train_proba = pipe.predict_proba(X_train)[:, 1]
                threshold = _choose_threshold(y_train, train_proba, min_recall=min_recall) if len(set(y_train)) > 1 else default_threshold
                proba = pipe.predict_proba(X_test)[:, 1]
                metrics = _metrics(y_test, proba, threshold)
                metrics["C"] = float(C)
                results.append((metrics, pipe))
                if use_mlflow:
                    mlflow.log_param("C", float(C))
                    mlflow.log_param("threshold", threshold)
                    mlflow.log_metrics({k: v for k, v in metrics.items() if k not in {"C"}})
            finally:
                if inner is not None:
                    mlflow.end_run()
        best_metrics, best_pipe = max(results, key=lambda t: (t[0].get("f1", 0), t[0]["recall"], t[0]["roc_auc"]))
        model_path = save(best_pipe, models_dir() / "flag_classifier.joblib")
        write_json(models_dir() / "flag_classifier_meta.json", {"threshold": best_metrics["threshold"], "C": best_metrics["C"]})
        best = {**best_metrics, "model_path": str(model_path), "mlflow": use_mlflow, "compared": [m for m, _ in results]}
        if use_mlflow:
            mlflow.log_metrics({f"best_{k}": v for k, v in best_metrics.items() if isinstance(v, (int, float))})
            mlflow.log_param("winner_C", best_metrics["C"])
    finally:
        if ctx is not None:
            mlflow.end_run()
    write_json(processed_dir().parent.parent / "reports" / "train_metrics.json", best)
    return best


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, default=str))
