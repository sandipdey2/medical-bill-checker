"""Confusion-matrix and calibration statistics for the flag classifier (Wilson, bootstrap)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve, precision_recall_curve, average_precision_score

from billcheck.classifier import FEATURE_NAMES, load_model
from billcheck.config import params_section
from billcheck.paths import reports_dir


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    p = successes / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    margin = z * np.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / den
    return (max(0.0, float(center - margin)), min(1.0, float(center + margin)))


def expected_calibration_error(y_true: np.ndarray, proba: np.ndarray, n_bins: int = 8) -> float:
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (proba >= lo) & ((proba < hi) if hi < 1 else (proba <= hi))
        if not mask.any():
            continue
        ece += mask.mean() * abs(y_true[mask].mean() - proba[mask].mean())
    return float(ece)


def bootstrap_metric(y_true, proba, fn, n_resamples: int, seed: int, threshold: float = 0.5) -> dict:
    rng = np.random.default_rng(seed)
    values = []
    n = len(y_true)
    for _ in range(n_resamples):
        idx = rng.integers(0, n, n)
        values.append(fn(y_true[idx], proba[idx], threshold))
    arr = np.asarray(values, dtype=float)
    return {"mean": float(arr.mean()), "low": float(np.quantile(arr, 0.025)), "high": float(np.quantile(arr, 0.975))}


def _pr(y, p, threshold):
    pred = p >= threshold
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    return tp / (tp + fp) if (tp + fp) else 0.0


def _rc(y, p, threshold):
    pred = p >= threshold
    tp = int(((pred == 1) & (y == 1)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    return tp / (tp + fn) if (tp + fn) else 0.0


def analyze(y_true, proba, threshold: float = 0.5, n_boot: int = 1000, seed: int = 42, n_bins: int = 8) -> dict:
    y = np.asarray(y_true).astype(int)
    p = np.asarray(proba).astype(float)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    out = {
        "n": int(len(y)),
        "threshold": threshold,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "precision": prec,
        "recall": rec,
        "specificity": spec,
        "precision_wilson": list(wilson_interval(tp, tp + fp)),
        "recall_wilson": list(wilson_interval(tp, tp + fn)),
        "roc_auc": float(roc_auc_score(y, p)) if len(set(y)) > 1 else None,
        "average_precision": float(average_precision_score(y, p)) if len(set(y)) > 1 else None,
        "ece": expected_calibration_error(y, p, n_bins=n_bins),
        "bootstrap": {
            "precision": bootstrap_metric(y, p, _pr, n_boot, seed, threshold),
            "recall": bootstrap_metric(y, p, _rc, n_boot, seed, threshold),
        },
    }
    return out


def maybe_plots(y_true, proba, dest: Path, threshold: float = 0.5, n_bins: int = 8) -> list[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.calibration import calibration_curve
    except ImportError:
        return []
    y = np.asarray(y_true).astype(int)
    p = np.asarray(proba).astype(float)
    written = []
    dest.mkdir(parents=True, exist_ok=True)
    # confusion — use the same cutoff as analyze() / flag_classifier_meta.json
    tn, fp, fn, tp = confusion_matrix(y, (p >= threshold).astype(int), labels=[0, 1]).ravel()
    fig, ax = plt.subplots(figsize=(4, 3.5))
    ax.imshow(np.array([[tn, fp], [fn, tp]]), cmap="Blues")
    for (i, j, val) in ((0, 0, tn), (0, 1, fp), (1, 0, fn), (1, 1, tp)):
        ax.text(j, i, str(val), ha="center", va="center")
    ax.set_xticks([0, 1], ["pred 0", "pred 1"])
    ax.set_yticks([0, 1], ["true 0", "true 1"])
    ax.set_title(f"Confusion matrix (threshold={threshold:.4f})")
    fig.tight_layout()
    path = dest / "confusion_matrix.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    written.append(str(path))
    if len(set(y)) > 1:
        fpr, tpr, _ = roc_curve(y, p)
        fig, ax = plt.subplots(figsize=(4, 3.5))
        ax.plot(fpr, tpr, label=f"AUC={roc_auc_score(y, p):.3f}")
        ax.plot([0, 1], [0, 1], "--", color="gray")
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.legend()
        fig.tight_layout()
        path = dest / "roc_curve.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        written.append(str(path))
        prec, rec, _ = precision_recall_curve(y, p)
        fig, ax = plt.subplots(figsize=(4, 3.5))
        ax.plot(rec, prec, label=f"AP={average_precision_score(y, p):.3f}")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.legend()
        fig.tight_layout()
        path = dest / "pr_curve.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        written.append(str(path))
        frac, meanp = calibration_curve(y, p, n_bins=n_bins, strategy="quantile")
        fig, ax = plt.subplots(figsize=(4, 3.5))
        ax.plot(meanp, frac, marker="o")
        ax.plot([0, 1], [0, 1], "--", color="gray")
        ax.set_xlabel("Predicted probability")
        ax.set_ylabel("Observed frequency")
        ax.set_title("Calibration")
        fig.tight_layout()
        path = dest / "calibration_curve.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        written.append(str(path))
    return written


def run() -> dict:
    import pandas as pd

    from billcheck.mlops.common import processed_dir, write_json

    cfg = params_section("cm_analysis")
    train_cfg = params_section("train")
    test = pd.read_parquet(processed_dir() / "test.parquet")
    pipe = load_model()
    if pipe is None:
        raise SystemExit("No trained model at models/flag_classifier.joblib")
    proba = pipe.predict_proba(test[list(FEATURE_NAMES)].to_numpy())[:, 1]
    threshold = float(train_cfg.get("threshold") or 0.5)
    meta = reports_dir().parent / "models" / "flag_classifier_meta.json"
    if meta.is_file():
        threshold = float(json.loads(meta.read_text()).get("threshold") or threshold)
    report = analyze(
        test["y"].to_numpy(),
        proba,
        threshold=threshold,
        n_boot=int(cfg.get("bootstrap_resamples") or 1000),
        seed=int(cfg.get("seed") or 42),
        n_bins=int(cfg.get("n_calibration_bins") or 8),
    )
    n_bins = int(cfg.get("n_calibration_bins") or 8)
    plots = maybe_plots(test["y"].to_numpy(), proba, reports_dir(), threshold=threshold, n_bins=n_bins)
    root = reports_dir().parent
    report["plots"] = [str(Path(pth).resolve().relative_to(root.resolve())) for pth in plots]
    write_json(reports_dir() / "confusion_matrix_analysis.json", report)
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
