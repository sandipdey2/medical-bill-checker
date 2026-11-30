"""P3-style StandardScaler + LogisticRegression for a real-data markup-outlier task.

The label is whether a 2024 CMS (state, code, place-of-service) row has a
submitted-to-allowed ratio above the train-state 90th percentile for that code.
Features come from the prior year (2023): utilization, setting, and the 2023
submitted-to-allowed ratio (`lag_ratio`). `lag_ratio` is last year's markup, not
the 2024 label. Features never include 2024 submitted, allowed, paid, or ratio
values, so they do not trivially encode the label. The displayed bill-line flag
in the app is still the rule-engine result; this model may attach a secondary
probability when a prior-year row exists for the code and state.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from joblib import dump, load
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import SEED, load_params, params_section
from .paths import models_dir

FEATURE_NAMES = (
    "log_tot_services",
    "log_tot_providers",
    "log_tot_benes",
    "bene_day_share",
    "place_facility",
    "drug_flag",
    "is_hcpcs_ii",
    "log_national_services",
    "lag_ratio",
)

MODEL_NAME = "flag_classifier.joblib"
META_NAME = "flag_classifier_meta.json"


def _C() -> float:
    return float(params_section("train").get("C", 1.0))


def _class_weight(raw):
    if raw is None:
        return "balanced"
    if isinstance(raw, str) and raw.strip().lower() in {"none", "null", ""}:
        return None
    return raw


def build_pipeline(C: float | None = None) -> Pipeline:
    """Scaler + logistic regression; C, max_iter, class_weight and seed come from params.yaml."""
    cfg = params_section("train")
    seed = load_params().get("seed")
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=_C() if C is None else C,
                    max_iter=int(cfg.get("max_iter") or 1000),
                    random_state=int(seed) if seed is not None else SEED,
                    class_weight=_class_weight(cfg.get("class_weight", "balanced")),
                ),
            ),
        ]
    )


def features_from_cms_row(row: dict, national_services: float | None = None) -> list[float]:
    """Prior-year utilization, setting, and explicit lag_ratio.

    `lag_ratio` is read only from the `lag_ratio` field. Contemporaneous
    submitted/allowed columns are ignored so a same-year rate row cannot
    leak the label into the features.
    """
    import math

    def _log1p(v):
        try:
            x = float(v)
        except (TypeError, ValueError):
            return 0.0
        if x < 0 or x != x:  # NaN
            return 0.0
        return math.log1p(x)

    def _lag_ratio(row):
        if "lag_ratio" not in row or row.get("lag_ratio") is None:
            return 0.0
        try:
            x = float(row["lag_ratio"])
            return x if x == x and x >= 0 else 0.0
        except (TypeError, ValueError):
            return 0.0

    tot_s = row.get("tot_services")
    tot_b = row.get("tot_benes")
    tot_p = row.get("tot_providers")
    day = row.get("tot_bene_day_services")
    try:
        share = float(day) / float(tot_s) if tot_s and float(tot_s) else 0.0
    except (TypeError, ValueError, ZeroDivisionError):
        share = 0.0
    pos = str(row.get("place_of_service") or "").upper()
    drug = 1.0 if str(row.get("drug_ind") or "").upper() in {"Y", "1", "TRUE"} else 0.0
    code = str(row.get("code") or "")
    is_hcpcs = 1.0 if code[:1].isalpha() else 0.0
    return [
        _log1p(tot_s),
        _log1p(tot_p),
        _log1p(tot_b),
        float(share) if share == share else 0.0,
        1.0 if pos == "F" else 0.0,
        drug,
        is_hcpcs,
        _log1p(national_services if national_services is not None else row.get("national_tot_services")),
        _lag_ratio(row),
    ]


# Backward-compatible alias used by older tests/helpers.
def features_from_rule_row(row: dict, *args, **kwargs) -> list[float]:
    return features_from_cms_row(row)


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


def load_meta(path: Path | None = None) -> dict:
    import json

    path = path or (models_dir() / META_NAME)
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def model_mismatch_reason(pipe, meta: dict | None = None) -> str | None:
    """Return why a saved model cannot score the current feature vector, or None if it can.

    Guards against a stale or mixed deploy (e.g. a pickled model trained on a
    different feature set than the code now builds), which otherwise raises a
    sklearn n_features ValueError deep inside predict_proba.
    """
    expected = len(FEATURE_NAMES)
    n_in = getattr(pipe, "n_features_in_", None)
    if n_in is not None and int(n_in) != expected:
        return f"saved model expects {int(n_in)} features but the code builds {expected}"
    names = (meta or {}).get("feature_names")
    if names is not None and tuple(names) != FEATURE_NAMES:
        return "saved model feature names differ from the code's FEATURE_NAMES"
    return None


def predict_proba(pipe: Pipeline, X) -> np.ndarray:
    return pipe.predict_proba(np.asarray(X, dtype=float))[:, 1]


def _prior_year_feature_row(geo23, code: str, state: str) -> dict | None:
    """Build a 2023 feature row, including lag_ratio from 2023 charges only."""
    from .rates import normalize_state

    sub = geo23[geo23["code"] == code]
    if sub.empty:
        return None
    state_name = normalize_state(state) if state else ""
    row = None
    if state_name:
        hit = sub[sub["geo_desc"] == state_name]
        if not hit.empty:
            row = hit.sort_values("tot_services", ascending=False).iloc[0]
    if row is None:
        nat = sub[sub["geo_lvl"] == "National"]
        if nat.empty:
            return None
        row = nat.sort_values("tot_services", ascending=False).iloc[0]
    lag = 0.0
    try:
        allowed = float(row["medicare_avg_allowed"])
        submitted = float(row["medicare_avg_submitted"])
        if allowed > 0:
            lag = submitted / allowed
    except (TypeError, ValueError, KeyError):
        lag = 0.0
    nat = geo23[(geo23["code"] == code) & (geo23["geo_lvl"] == "National")]
    pos = str(row.get("place_of_service") or "")
    if pos and not nat.empty:
        npos = nat[nat["place_of_service"] == pos]
        if not npos.empty:
            nat = npos
    nat_svc = None
    if not nat.empty and "tot_services" in nat.columns:
        try:
            nat_svc = float(nat.iloc[0]["tot_services"])
        except (TypeError, ValueError):
            nat_svc = None
    return {
        "code": code,
        "tot_services": row.get("tot_services"),
        "tot_providers": row.get("tot_providers"),
        "tot_benes": row.get("tot_benes"),
        "tot_bene_day_services": row.get("tot_bene_day_services"),
        "drug_ind": row.get("drug_ind"),
        "place_of_service": row.get("place_of_service"),
        "national_tot_services": nat_svc,
        "lag_ratio": lag,
    }


def score_rows(rule_result: dict, pipe: Pipeline | None = None, state: str = "", notes: list | None = None) -> list[dict]:
    """Attach flag_probability from the 2023-feature / 2024-label model when a prior-year row exists.

    Never raises on a model/feature mismatch: scores become None and a note is
    appended to `notes` so the review still completes on rules alone.
    """
    from .cms_data import extract_available, load_geo

    pipe = pipe or load_model()
    rows = rule_result.get("line_results") or []
    if not rows:
        return []
    if pipe is None or not extract_available():
        return [dict(r, flag_probability=None) for r in rows]

    reason = model_mismatch_reason(pipe, load_meta())
    if reason:
        if notes is not None:
            notes.append(f"Classifier scores skipped: {reason}. Retrain with `python -m billcheck.mlops.train`.")
        return [dict(r, flag_probability=None) for r in rows]

    geo23 = load_geo(year=2023)
    out = []
    for row in rows:
        item = dict(row)
        code = str(row.get("code") or "")
        feat_row = _prior_year_feature_row(geo23, code, state)
        if feat_row is None:
            item["flag_probability"] = None
        else:
            feats = features_from_cms_row(feat_row)
            try:
                item["flag_probability"] = float(predict_proba(pipe, [feats])[0])
            except ValueError as exc:
                item["flag_probability"] = None
                if notes is not None and not any("Classifier scores skipped" in n for n in notes):
                    notes.append(f"Classifier scores skipped: {type(exc).__name__} while scoring.")
        out.append(item)
    return out
