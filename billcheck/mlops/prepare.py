"""Build train/test tables for the CMS markup-outlier classifier.

Unit of observation: a 2024 CMS (state, code, place-of-service) row.
Label: submitted-to-allowed ratio above the *training-state* 90th percentile
for that code (optionally by place of service when enough states exist).

The split is by state (not by row or by line) so that no state's rows appear
in both train and test. The percentile threshold is computed on training
states only, then applied to the held-out states.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from billcheck.classifier import FEATURE_NAMES, features_from_cms_row
from billcheck.cms_data import load_geo
from billcheck.config import load_params, params_section

from .common import processed_dir, write_json

# Census regions used only to stratify the state holdout, not as a model feature.
CENSUS_REGION = {
    "Connecticut": "Northeast", "Maine": "Northeast", "Massachusetts": "Northeast",
    "New Hampshire": "Northeast", "Rhode Island": "Northeast", "Vermont": "Northeast",
    "New Jersey": "Northeast", "New York": "Northeast", "Pennsylvania": "Northeast",
    "Illinois": "Midwest", "Indiana": "Midwest", "Michigan": "Midwest", "Ohio": "Midwest",
    "Wisconsin": "Midwest", "Iowa": "Midwest", "Kansas": "Midwest", "Minnesota": "Midwest",
    "Missouri": "Midwest", "Nebraska": "Midwest", "North Dakota": "Midwest", "South Dakota": "Midwest",
    "Delaware": "South", "District of Columbia": "South", "Florida": "South", "Georgia": "South",
    "Maryland": "South", "North Carolina": "South", "South Carolina": "South", "Virginia": "South",
    "West Virginia": "South", "Alabama": "South", "Kentucky": "South", "Mississippi": "South",
    "Tennessee": "South", "Arkansas": "South", "Louisiana": "South", "Oklahoma": "South", "Texas": "South",
    "Arizona": "West", "Colorado": "West", "Idaho": "West", "Montana": "West", "Nevada": "West",
    "New Mexico": "West", "Utah": "West", "Wyoming": "West", "Alaska": "West", "California": "West",
    "Hawaii": "West", "Oregon": "West", "Washington": "West",
}


def _national_services(geo: pd.DataFrame) -> pd.Series:
    nat = geo[geo["geo_lvl"] == "National"]
    key = nat.groupby(["code", "place_of_service"], observed=False)["tot_services"].sum()
    return key


def _valid_states(geo: pd.DataFrame) -> pd.DataFrame:
    states = geo[geo["geo_lvl"] == "State"].copy()
    states = states[states["geo_desc"].notna()]
    states["geo_desc"] = states["geo_desc"].astype(str).str.strip()
    states = states[~states["geo_desc"].str.lower().isin({"", "nan", "none", "unknown"})]
    from billcheck.rates import STATE_NAMES
    allowed = set(STATE_NAMES.values()) | {"Puerto Rico"}
    return states[states["geo_desc"].isin(allowed)]


def _with_ratio(df: pd.DataFrame, col: str = "ratio") -> pd.DataFrame:
    out = df.copy()
    out[col] = np.where(
        pd.to_numeric(out["medicare_avg_allowed"], errors="coerce") > 0,
        pd.to_numeric(out["medicare_avg_submitted"], errors="coerce")
        / pd.to_numeric(out["medicare_avg_allowed"], errors="coerce"),
        np.nan,
    )
    return out[out[col].notna() & np.isfinite(out[col])]


def build_frame(year: int = 2024) -> pd.DataFrame:
    """`year` labels joined to `year - 1` (lagged) utilization and lag_ratio features."""
    geo24 = load_geo(year=year)
    geo23 = load_geo(year=year - 1)
    y24 = _with_ratio(_valid_states(geo24), "ratio")
    y23 = _with_ratio(_valid_states(geo23), "lag_ratio")
    keys = ["geo_desc", "code", "place_of_service"]
    lag_cols = keys + [
        "tot_services", "tot_providers", "tot_benes", "tot_bene_day_services",
        "drug_ind", "lag_ratio",
    ]
    # national 2023 services for the lag feature
    nat23 = _national_services(geo23).rename("national_tot_services").reset_index()
    y23 = y23.merge(nat23, on=["code", "place_of_service"], how="left")
    lag_cols = lag_cols + ["national_tot_services"]
    present = [c for c in lag_cols if c in y23.columns]
    lagged = y23[present].rename(columns={c: c for c in present})
    # 2024 keeps label ratio and identifiers; features come from 2023
    keep24 = keys + ["ratio"]
    frame = y24[keep24].merge(lagged, on=keys, how="inner")
    return frame.reset_index(drop=True)


def _split_by_state(frame: pd.DataFrame, test_size: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    states = frame["geo_desc"].drop_duplicates()
    regions = states.map(lambda s: CENSUS_REGION.get(s, "Other"))
    stratify = regions if regions.nunique() > 1 and regions.value_counts().min() >= 2 else None
    train_states, test_states = train_test_split(
        states.to_numpy(),
        test_size=test_size,
        random_state=seed,
        stratify=None if stratify is None else stratify.to_numpy(),
    )
    train = frame[frame["geo_desc"].isin(set(train_states))].reset_index(drop=True)
    test = frame[frame["geo_desc"].isin(set(test_states))].reset_index(drop=True)
    return train, test


def _p90_by_code(train: pd.DataFrame, min_states: int, percentile: float) -> pd.Series:
    stats = train.groupby("code").agg(n_states=("geo_desc", "nunique"), p90=("ratio", lambda s: np.nanpercentile(s, percentile)))
    stats = stats[stats["n_states"] >= min_states]
    return stats["p90"]


def _attach_label_and_features(part: pd.DataFrame, thresholds: pd.Series) -> pd.DataFrame:
    part = part[part["code"].isin(thresholds.index)].copy()
    part["threshold"] = part["code"].map(thresholds)
    part["y"] = (part["ratio"] > part["threshold"]).astype(int)
    feats = part.apply(
        lambda r: features_from_cms_row(r.to_dict(), national_services=r.get("national_tot_services")),
        axis=1,
        result_type="expand",
    )
    feats.columns = list(FEATURE_NAMES)
    part = part.reset_index(drop=True)
    overlap = [c for c in feats.columns if c in part.columns]
    if overlap:
        part = part.drop(columns=overlap)
    out = pd.concat([part, feats.reset_index(drop=True)], axis=1)
    return out


def _write_parquet_if_changed(frame: pd.DataFrame, path) -> bool:
    """Rewrite only when the table content changed.

    Parquet bytes embed the writer's pyarrow/pandas versions, so a byte-level rewrite of an
    identical table would make git and `dvc status` report a change on every machine.
    """
    if path.is_file():
        try:
            old = pd.read_parquet(path)
            pd.testing.assert_frame_equal(old, frame)
            return False
        except (AssertionError, ValueError, OSError):
            pass
    frame.to_parquet(path)
    return True


def run() -> dict:
    cfg = params_section("prepare")
    seed = int((load_params().get("seed") or cfg.get("seed") or 42))
    year = int(cfg.get("year") or 2024)
    test_size = float(cfg.get("test_size") or 0.25)
    min_states = int(cfg.get("min_states_for_p90") or 10)
    percentile = float(cfg.get("outlier_percentile") or 90)
    split = str(cfg.get("split") or "by_state")
    if split != "by_state":
        raise ValueError(f"prepare.split={split!r} is not supported; only 'by_state' avoids geographic leakage")
    if year not in (2024,):
        raise ValueError(f"prepare.year={year} needs CMS geo extracts for {year} and {year - 1}; only 2024 (with 2023 lag) is committed")
    frame = build_frame(year=year)
    train_raw, test_raw = _split_by_state(frame, test_size=test_size, seed=seed)
    thresholds = _p90_by_code(train_raw, min_states=min_states, percentile=percentile)
    train = _attach_label_and_features(train_raw, thresholds)
    test = _attach_label_and_features(test_raw, thresholds)
    dest = processed_dir()
    train_path, test_path = dest / "train.parquet", dest / "test.parquet"
    # Do not write raw charge amounts into a second copy unnecessarily; keep them
    # for the welch/descriptive report but they are not model features.
    _write_parquet_if_changed(train, train_path)
    _write_parquet_if_changed(test, test_path)
    summary = {
        "source": "cms_physician_geo_2023_features_to_2024_labels",
        "unit": "state_code_place_of_service",
        "label": f"{year} submitted_to_allowed > train-state p{percentile:.0f} by code",
        "features_year": year - 1,
        "label_year": year,
        "lag_ratio": f"{year - 1} submitted/allowed (lagged; not the {year} label)",
        "split": split,
        "seed": seed,
        "test_size": test_size,
        "outlier_percentile": percentile,
        "split_justification": (
            "Holding out entire states tests whether utilization/setting patterns "
            "generalize to geographies the model has not seen. The p90 label "
            "threshold is computed on training states only to avoid leakage."
        ),
        "features": list(FEATURE_NAMES),
        "features_exclude": [
            "medicare_avg_submitted",
            "medicare_avg_allowed",
            "medicare_avg_paid",
            "ratio",
        ],
        "year": year,
        "n_train_states": int(train["geo_desc"].nunique()),
        "n_test_states": int(test["geo_desc"].nunique()),
        "n_train_rows": int(len(train)),
        "n_test_rows": int(len(test)),
        "train_positive_rate": float(train["y"].mean()) if len(train) else None,
        "test_positive_rate": float(test["y"].mean()) if len(test) else None,
        "n_codes_with_threshold": int(thresholds.shape[0]),
        "min_states_for_p90": min_states,
        "train_states": sorted(train["geo_desc"].unique().tolist()),
        "test_states": sorted(test["geo_desc"].unique().tolist()),
        "train_path": "data/processed/" + train_path.name,
        "test_path": "data/processed/" + test_path.name,
    }
    write_json(dest / "prepare_summary.json", summary)
    return summary


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
