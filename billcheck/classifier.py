"""P3-style StandardScaler + LogisticRegression that predicts whether a line would be flagged.

The displayed flag in the app is still the rule engine result. This model is a secondary score
and an evaluation baseline, trained on synthetic labeled lines.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from joblib import dump, load
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import SEED, params_section
from .paths import models_dir

FEATURE_NAMES = (
    "billed_to_allowed",
    "billed_to_cash",
    "robust_z",
    "units",
    "mue_ratio",
    "ptp_hit",
    "duplicate_hit",
)

MODEL_NAME = "flag_classifier.joblib"


def _C() -> float:
    return float(params_section("train").get("C", 1.0))


def build_pipeline(C: float | None = None) -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=_C() if C is None else C,
                    max_iter=1000,
                    random_state=SEED,
                    class_weight="balanced",
                ),
            ),
        ]
    )


def features_from_rule_row(row: dict, ptp_ids: set[str] | None = None,
                           mue_map: dict[str, float] | None = None,
                           dup_ids: set[str] | None = None) -> list[float]:
    ratios = row.get("ratios") or {}
    stats = row.get("stats") or {}
    billed_to_allowed = ratios.get("billed_to_allowed") or 0.0
    billed_to_cash = ratios.get("billed_to_cash") or 0.0
    robust_z = stats.get("robust_z_vs_submitted") or stats.get("robust_z") or 0.0
    units = float(row.get("units") or 1.0)
    cap = None
    if mue_map is not None:
        cap = mue_map.get(str(row.get("code") or "").upper())
    mue_ratio = (units / cap) if cap else 0.0
    line_id = row.get("line_id")
    ptp_hit = 1.0 if (ptp_ids and line_id in ptp_ids) or "PTP" in (row.get("flags") or []) else 0.0
    dup_hit = 1.0 if (dup_ids and line_id in dup_ids) or "DUPLICATE" in (row.get("flags") or []) else 0.0
    return [
        float(billed_to_allowed),
        float(billed_to_cash),
        float(robust_z),
        float(units),
        float(mue_ratio),
        float(ptp_hit),
        float(dup_hit),
    ]


def default_model_path() -> Path:
    return models_dir() / MODEL_NAME


def train(X, y, C: float | None = None) -> Pipeline:
    pipe = build_pipeline(C=C)
    pipe.fit(np.asarray(X, dtype=float), np.asarray(y, dtype=int))
    return pipe


def save(pipe: Pipeline, path: Path | None = None) -> Path:
    path = path or default_model_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    dump(pipe, path)
    return path


def load_model(path: Path | None = None) -> Pipeline | None:
    path = path or default_model_path()
    if not path.is_file():
        return None
    return load(path)


def predict_proba(pipe: Pipeline, X) -> np.ndarray:
    return pipe.predict_proba(np.asarray(X, dtype=float))[:, 1]


def score_rows(rule_result: dict, pipe: Pipeline | None = None) -> list[dict]:
    """Add a flag_probability to each line result. Trains a tiny fallback model if none is saved."""
    pipe = pipe or load_model()
    rows = rule_result.get("line_results") or []
    if not rows:
        return []
    ptp_ids = {h["line_id"] for h in rule_result.get("ptp") or []}
    dup_ids = {h["line_id"] for h in rule_result.get("duplicates") or []}
    from .rules import load_mue

    mue_map = {str(r["code"]): float(r["mue"]) for _, r in load_mue().iterrows()}
    X = np.asarray([features_from_rule_row(r, ptp_ids, mue_map, dup_ids) for r in rows], dtype=float)
    if pipe is None:
        # last-resort: a model trained on a tiny synthetic set so the app never crashes
        from .synth import make_classifier_training_set

        Xt, yt = make_classifier_training_set(n=200, seed=SEED)
        pipe = train(Xt, yt)
    proba = predict_proba(pipe, X)
    out = []
    for row, p in zip(rows, proba):
        item = dict(row)
        item["flag_probability"] = float(p)
        out.append(item)
    return out
