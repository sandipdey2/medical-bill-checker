"""Look up sample reference rates by code number only (no CPT descriptors)."""

from __future__ import annotations

from functools import lru_cache

import pandas as pd

from .paths import samples_dir


def _read_csv(name: str, comment: str | None = None) -> pd.DataFrame:
    path = samples_dir() / name
    if comment:
        return pd.read_csv(path, comment=comment)
    return pd.read_csv(path)


@lru_cache(maxsize=1)
def load_rates() -> pd.DataFrame:
    df = _read_csv("rates.csv")
    df["code"] = df["code"].astype(str).str.strip().str.upper()
    return df


@lru_cache(maxsize=1)
def load_hcpcs_ii() -> pd.DataFrame:
    df = _read_csv("hcpcs_level2_sample.csv")
    df["code"] = df["code"].astype(str).str.strip().str.upper()
    return df


@lru_cache(maxsize=1)
def load_icd10() -> pd.DataFrame:
    df = _read_csv("icd10cm_sample.csv")
    df["code"] = df["code"].astype(str).str.strip().str.upper()
    return df


def public_description(code: str) -> str | None:
    """Official descriptions only for public HCPCS Level II and ICD-10-CM sample rows."""
    c = str(code).strip().upper()
    for table in (load_hcpcs_ii(), load_icd10()):
        hit = table[table["code"] == c]
        if not hit.empty:
            return str(hit.iloc[0]["short_description"])
    return None


def match_hospital(name: str, rates: pd.DataFrame | None = None) -> str | None:
    if not name:
        return None
    rates = load_rates() if rates is None else rates
    needle = name.strip().lower()
    names = rates[["hospital_id", "hospital_name"]].drop_duplicates()
    for _, row in names.iterrows():
        if needle == str(row["hospital_name"]).lower() or needle in str(row["hospital_name"]).lower():
            return str(row["hospital_id"])
        if needle == str(row["hospital_id"]).lower():
            return str(row["hospital_id"])
    return None


def lookup_rate(code: str, hospital_name: str = "", hospital_id: str | None = None) -> dict | None:
    """Return one rate row for a code. Prefers a hospital match; otherwise the median sample row."""
    rates = load_rates()
    c = str(code).strip().upper()
    subset = rates[rates["code"] == c]
    if subset.empty:
        return None
    hid = hospital_id or match_hospital(hospital_name, rates)
    if hid:
        local = subset[subset["hospital_id"] == hid]
        if not local.empty:
            return local.iloc[0].to_dict()
    # median-like: middle row after sorting by hospital_id for stability
    subset = subset.sort_values("hospital_id")
    mid = subset.iloc[len(subset) // 2]
    return mid.to_dict()


def rates_for_code(code: str) -> pd.DataFrame:
    rates = load_rates()
    return rates[rates["code"] == str(code).strip().upper()].copy()
