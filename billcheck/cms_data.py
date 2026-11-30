"""Load the committed CMS geography and NCCI extracts (no CPT descriptors)."""

from __future__ import annotations

from functools import lru_cache

import pandas as pd

from .paths import processed_dir

GEO_2024 = "cms_geo_rates_2024.parquet"
GEO_2023 = "cms_geo_rates_2023.parquet"
PTP_NAME = "ncci_ptp.parquet"
MUE_NAME = "ncci_mue.parquet"


def extract_available() -> bool:
    return (processed_dir() / GEO_2024).is_file()


@lru_cache(maxsize=4)
def load_geo(year: int = 2024) -> pd.DataFrame:
    name = GEO_2024 if int(year) >= 2024 else GEO_2023
    path = processed_dir() / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}; run scripts/build_cms_extract.py")
    df = pd.read_parquet(path)
    df["code"] = df["code"].astype(str).str.strip().str.upper()
    return df


@lru_cache(maxsize=1)
def load_ptp() -> pd.DataFrame:
    path = processed_dir() / PTP_NAME
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}")
    df = pd.read_parquet(path)
    df["column_one"] = df["column_one"].astype(str).str.strip().str.upper()
    df["column_two"] = df["column_two"].astype(str).str.strip().str.upper()
    return df


@lru_cache(maxsize=1)
def load_mue() -> pd.DataFrame:
    path = processed_dir() / MUE_NAME
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}")
    df = pd.read_parquet(path)
    df["code"] = df["code"].astype(str).str.strip().str.upper()
    return df


@lru_cache(maxsize=1)
def ptp_index() -> dict[str, list[tuple[str, int | None]]]:
    """column_one -> list of (column_two, modifier_indicator)."""
    idx: dict[str, list[tuple[str, int | None]]] = {}
    for row in load_ptp().itertuples(index=False):
        key = row.column_one
        mod = None if pd.isna(row.modifier_indicator) else int(row.modifier_indicator)
        idx.setdefault(key, []).append((row.column_two, mod))
    return idx


@lru_cache(maxsize=1)
def mue_map() -> dict[str, float]:
    return {str(r.code): float(r.mue) for r in load_mue().itertuples(index=False)}
