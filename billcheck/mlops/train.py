"""Train StandardScaler + LogisticRegression. C is chosen by CV on training bills only."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, average_precision_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from billcheck.classifier import FEATURE_NAMES, save, train
from billcheck.config import load_params, params_section
from billcheck.paths import models_dir

from .common import mlflow_tracking_uri, processed_dir, write_json


def _metrics(y_true, proba, threshold: float = 0.5) -> dict:
    pred = (proba >= threshold).astype(int)
    prec = float(precision_score(y_true, pred, zero_division=0))
    rec = float(recall_score(y_true, pred, zero_division=0))
    f1 = 0.0 if (prec + rec) == 0 else 2 * prec * rec / (prec + rec)
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)) if len(set(y_true)) > 1 else 0.0,
        "average_precision": float(average_precision_score(y_true, proba)) if len(set(y_true)) > 1 else 0.0,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "accuracy": float(accuracy_score(y_true, pred)),
        "threshold": float(threshold),
        "n": int(len(y_true)),
    }


def _choose_threshold(y_true, proba, min_recall: float = 0.8) -> float:
    """Pick a threshold on the training set: highest F1 among those with recall >= min_recall, else max F1."""
    candidates = np.unique(np.quantile(proba, np.linspace(0.05, 0.95, 19)))
    scored = []
    for t in candidates:
        m = _metrics(y_true, proba, float(t))
        scored.append((m, float(t)))
    ok = [s for s in scored if s[0]["recall"] >= min_recall]
    pool = ok or scored
    m, t = max(pool, key=lambda s: (s[0]["f1"], s[0]["recall"], -s[0]["threshold"]))
    return t


def _cv_auc(X, y, groups, C: float, n_splits: int = 5) -> float:
    """Mean ROC-AUC of GroupKFold over training bills. Does not look at the test set."""
    uniq = np.unique(groups)
    splits = min(int(n_splits), int(len(uniq)))
    if splits < 2 or len(set(y)) < 2:
        pipe = train(X, y, C=C)
        if len(set(y)) < 2:
            return 0.0
        return float(roc_auc_score(y, pipe.predict_proba(X)[:, 1]))
    gkf = GroupKFold(n_splits=splits)
    scores: list[float] = []
    for tr, va in gkf.split(X, y, groups):
        if len(set(y[tr])) < 2 or len(set(y[va])) < 2:
            continue
        pipe = train(X[tr], y[tr], C=C)
        proba = pipe.predict_proba(X[va])[:, 1]
        scores.append(float(roc_auc_score(y[va], proba)))
    return float(np.mean(scores)) if scores else 0.0


def run() -> dict:
    cfg = params_section("train")
    default_threshold = float(cfg.get("threshold") or 0.5)
    min_recall = float(params_section("evaluate").get("min_recall") or 0.8)
    dest = processed_dir()
    train_df = pd.read_parquet(dest / "train.parquet")
    test_df = pd.read_parquet(dest / "test.parquet")
    X_train, y_train = train_df[list(FEATURE_NAMES)].to_numpy(), train_df["y"].to_numpy()
    X_test, y_test = test_df[list(FEATURE_NAMES)].to_numpy(), test_df["y"].to_numpy()
    if "geo_desc" in train_df.columns:
        groups = train_df["geo_desc"].to_numpy()
    elif "bill_id" in train_df.columns:
        groups = train_df["bill_id"].to_numpy()
    else:
        groups = np.arange(len(train_df))
    grid = cfg.get("C_grid") or [cfg.get("C", 1.0)]
    n_splits = int(cfg.get("cv_splits") or 5)
    compared = []
    use_mlflow = True
    try:
        import mlflow
    except ImportError:
        use_mlflow = False
        mlflow = None
    experiment = cfg.get("experiment") or "billcheck-flag-classifier"
    if use_mlflow:
        mlflow.set_tracking_uri(mlflow_tracking_uri())
        mlflow.set_experiment(experiment)
    ctx = mlflow.start_run(run_name="compare-C") if use_mlflow else None
    try:
        if use_mlflow:
            mlflow.log_params(
                {
                    "C_grid": json.dumps([float(c) for c in grid]),
                    "cv_splits": n_splits,
                    "max_iter": int(cfg.get("max_iter") or 1000),
                    "class_weight": str(cfg.get("class_weight", "balanced")),
                    "seed": int(load_params().get("seed") or 42),
                    "min_recall_for_threshold": min_recall,
                    "n_train_rows": int(len(train_df)),
                    "n_test_rows": int(len(test_df)),
                    "n_features": len(FEATURE_NAMES),
                }
            )
            mlflow.set_tags({"stage": "train", "model": "logistic_regression", "split": "by_state"})
        for C in grid:
            inner = mlflow.start_run(run_name=f"C={C}", nested=True) if use_mlflow else None
            try:
                cv_auc = _cv_auc(X_train, y_train, groups, C=float(C), n_splits=n_splits)
                row = {"C": float(C), "cv_roc_auc": cv_auc, "n_cv_splits": n_splits}
                compared.append(row)
                if use_mlflow:
                    mlflow.log_param("C", float(C))
                    mlflow.log_param("cv_splits", n_splits)
                    mlflow.log_metric("cv_roc_auc", cv_auc)
            finally:
                if inner is not None:
                    mlflow.end_run()
        best_C = max(compared, key=lambda r: (r["cv_roc_auc"], -r["C"]))["C"]
        pipe = train(X_train, y_train, C=float(best_C))
        train_proba = pipe.predict_proba(X_train)[:, 1]
        threshold = (
            _choose_threshold(y_train, train_proba, min_recall=min_recall)
            if len(set(y_train)) > 1
            else default_threshold
        )
        test_proba = pipe.predict_proba(X_test)[:, 1]
        best_metrics = _metrics(y_test, test_proba, threshold)
        best_metrics["C"] = float(best_C)
        best_metrics["cv_roc_auc"] = next(r["cv_roc_auc"] for r in compared if r["C"] == float(best_C))
        best_metrics["selection"] = "groupkfold_cv_roc_auc_on_train_states"
        model_path = save(pipe, models_dir() / "flag_classifier.joblib")
        write_json(
            models_dir() / "flag_classifier_meta.json",
            {
                "threshold": best_metrics["threshold"],
                "C": best_metrics["C"],
                "feature_names": list(FEATURE_NAMES),
                "n_features": len(FEATURE_NAMES),
                "sklearn_version": sklearn.__version__,
            },
        )
        best = {**best_metrics, "model_path": "models/" + model_path.name, "mlflow": use_mlflow, "compared": compared}
        if use_mlflow:
            mlflow.log_metrics({f"heldout_{k}": v for k, v in best_metrics.items() if isinstance(v, (int, float))})
            mlflow.log_param("winner_C", best_metrics["C"])
            mlflow.log_artifact(str(models_dir() / "flag_classifier_meta.json"))
            try:
                import mlflow.sklearn

                mlflow.sklearn.log_model(pipe, name="model", input_example=X_test[:2])
            except Exception as exc:  # model logging is optional; metrics are the point
                mlflow.set_tag("model_logging_error", type(exc).__name__)
    finally:
        if ctx is not None:
            mlflow.end_run()
    write_json(processed_dir().parent.parent / "reports" / "train_metrics.json", best)
    return best


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, default=str))
