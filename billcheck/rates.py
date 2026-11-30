"""Look up CMS Physician-by-Geography reference rates by code number only (no CPT descriptors).

The runtime table is the committed 2024 extract of the official CMS
Medicare Physician & Other Practitioners by Geography and Service PUF.
Lookups prefer a state-level row when a state is known, otherwise National.
"""

from __future__ import annotations

from functools import lru_cache

import pandas as pd

from .cms_data import extract_available, load_geo
from .paths import samples_dir

# USPS abbreviation -> CMS geo_desc (state name as published).
STATE_NAMES = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California",
    "CO": "Colorado", "CT": "Connecticut", "DC": "District of Columbia", "DE": "Delaware",
    "FL": "Florida", "GA": "Georgia", "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois",
    "IN": "Indiana", "IA": "Iowa", "KS": "Kansas", "KY": "Kentucky", "LA": "Louisiana",
    "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts", "MI": "Michigan", "MN": "Minnesota",
    "MS": "Mississippi", "MO": "Missouri", "MT": "Montana", "NE": "Nebraska", "NV": "Nevada",
    "NH": "New Hampshire", "NJ": "New Jersey", "NM": "New Mexico", "NY": "New York",
    "NC": "North Carolina", "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma", "OR": "Oregon",
    "PA": "Pennsylvania", "RI": "Rhode Island", "SC": "South Carolina", "SD": "South Dakota",
    "TN": "Tennessee", "TX": "Texas", "UT": "Utah", "VT": "Vermont", "VA": "Virginia",
    "WA": "Washington", "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming",
    "PR": "Puerto Rico", "VI": "Virgin Islands", "GU": "Guam",
}


def normalize_state(value: str | None) -> str | None:
    if not value:
        return None
    s = str(value).strip()
    if not s:
        return None
    up = s.upper()
    if up in STATE_NAMES:
        return STATE_NAMES[up]
    # Already a name?
    for name in STATE_NAMES.values():
        if s.lower() == name.lower():
            return name
    return s


@lru_cache(maxsize=1)
def load_rates(year: int = 2024) -> pd.DataFrame:
    """Primary rate table: CMS 2024 geography-and-service extract, or the sample fallback."""
    if extract_available():
        return load_geo(year=year)
    path = samples_dir() / "rates.csv"
    df = pd.read_csv(path)
    df["code"] = df["code"].astype(str).str.strip().str.upper()
    return df


@lru_cache(maxsize=1)
def load_hcpcs_ii() -> pd.DataFrame:
    df = pd.read_csv(samples_dir() / "hcpcs_level2_sample.csv")
    df["code"] = df["code"].astype(str).str.strip().str.upper()
    return df


@lru_cache(maxsize=1)
def load_icd10() -> pd.DataFrame:
    df = pd.read_csv(samples_dir() / "icd10cm_sample.csv")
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


def _row_to_rate(row: pd.Series) -> dict:
    d = row.to_dict()
    # Compatibility aliases used by rules / locked table / writer.
    d.setdefault("cash", None)
    d.setdefault("gross", None)
    d.setdefault("min_negotiated", None)
    d.setdefault("max_negotiated", None)
    d["hospital_name"] = None
    d["hospital_id"] = None
    d["geography"] = d.get("geo_desc") or d.get("geography")
    d["year"] = int(d["year"]) if d.get("year") is not None and not pd.isna(d.get("year")) else 2024
    d["source"] = d.get("source") or "cms_physician_geo"
    return d


def lookup_rate(
    code: str,
    hospital_name: str = "",
    state: str = "",
    place_of_service: str = "",
) -> dict | None:
    """Return one CMS (or sample) rate row for a code number.

    Prefers a state-level row when `state` is provided, otherwise National.
    When several places of service exist, prefers a matching POS, then the
    row with the most services.
    """
    rates = load_rates()
    c = str(code).strip().upper()
    if "code" not in rates.columns:
        return None
    subset = rates[rates["code"] == c]
    if subset.empty:
        return None
    # Sample-table fallback (synthetic hospital rates).
    if "hospital_id" in subset.columns and "geo_lvl" not in subset.columns:
        needle = (hospital_name or "").strip().lower()
        if needle:
            local = subset[subset["hospital_name"].astype(str).str.lower() == needle]
            if not local.empty:
                return local.iloc[0].to_dict()
        subset = subset.sort_values("hospital_id")
        return subset.iloc[len(subset) // 2].to_dict()

    geo = subset
    st = normalize_state(state)
    if st and "geo_desc" in geo.columns:
        local = geo[(geo["geo_lvl"] == "State") & (geo["geo_desc"].str.lower() == st.lower())]
        if not local.empty:
            geo = local
        else:
            geo = geo[geo["geo_lvl"] == "National"] if "geo_lvl" in geo.columns else geo
    elif "geo_lvl" in geo.columns:
        nat = geo[geo["geo_lvl"] == "National"]
        geo = nat if not nat.empty else geo
    if geo.empty:
        return None
    pos = (place_of_service or "").strip().upper()
    if pos and "place_of_service" in geo.columns:
        at_pos = geo[geo["place_of_service"] == pos]
        if not at_pos.empty:
            geo = at_pos
    if "tot_services" in geo.columns:
        geo = geo.sort_values("tot_services", ascending=False)
    return _row_to_rate(geo.iloc[0])


def rates_for_code(code: str, year: int = 2024) -> pd.DataFrame:
    """State-level rows for a code (the distribution used by z / robust z)."""
    rates = load_rates(year=year)
    c = str(code).strip().upper()
    subset = rates[rates["code"] == c].copy()
    if "geo_lvl" in subset.columns:
        states = subset[subset["geo_lvl"] == "State"]
        if not states.empty:
            return states
    return subset
