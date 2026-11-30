#!/usr/bin/env python3
"""Build the committed CMS / NCCI extracts from official files in data/raw/.

Drops HCPCS/CPT descriptors and NCCI rationale text. Output is under
data/processed/ and is what the app and the classifier load.

    python scripts/download_data.py --physician-geo --ncci-practitioner
    python scripts/build_cms_extract.py
"""

from __future__ import annotations

import json
import re
import sys
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from billcheck.paths import processed_dir, raw_dir  # noqa: E402

GEO_FILES = {
    2023: raw_dir() / "MUP_PHY_R25_P05_V20_D23_Geo.csv",
    2024: raw_dir() / "MUP_PHY_R26_P05_V10_D24_Geo.csv",
}
NCCI_DIR = raw_dir() / "ncci"
PTP_ZIPS = [
    NCCI_DIR / f"medicare-ncci-2026q4-practitioner-ptp-edits-ccipra-v323r0-f{n}.zip"
    for n in (1, 2, 3, 4)
]
MUE_ZIP = NCCI_DIR / "medicare-ncci-2026-q4-practitioner-services-mue-table.zip"

CODE_RE = re.compile(r"^[A-Z0-9]{3,5}[A-Z]?$", re.I)
# Files are current as of the 2026 Q4 NCCI release (effective 2026-10-01).
ACTIVE_ON = 20261001

GEO_KEEP = {
    "Rndrng_Prvdr_Geo_Lvl": "geo_lvl",
    "Rndrng_Prvdr_Geo_Desc": "geo_desc",
    "HCPCS_Cd": "code",
    "HCPCS_Drug_Ind": "drug_ind",
    "Place_Of_Srvc": "place_of_service",
    "Tot_Rndrng_Prvdrs": "tot_providers",
    "Tot_Benes": "tot_benes",
    "Tot_Srvcs": "tot_services",
    "Tot_Bene_Day_Srvcs": "tot_bene_day_services",
    "Avg_Sbmtd_Chrg": "medicare_avg_submitted",
    "Avg_Mdcr_Alowd_Amt": "medicare_avg_allowed",
    "Avg_Mdcr_Pymt_Amt": "medicare_avg_paid",
}


def _drop_descriptor_columns(df: pd.DataFrame) -> pd.DataFrame:
    drop = [c for c in df.columns if re.search(r"desc|rationale|narrative|name", str(c), re.I)]
    # Keep geo_desc (state name / National), not a CPT descriptor.
    drop = [c for c in drop if str(c).lower() not in {"geo_desc", "rndrng_prvdr_geo_desc"}]
    return df.drop(columns=drop, errors="ignore")


def build_geo() -> pd.DataFrame:
    frames = []
    for year, path in GEO_FILES.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}; run scripts/download_data.py --physician-geo")
        df = pd.read_csv(path, low_memory=False)
        if "HCPCS_Desc" in df.columns:
            df = df.drop(columns=["HCPCS_Desc"])
        df = _drop_descriptor_columns(df)
        missing = [c for c in GEO_KEEP if c not in df.columns]
        if missing:
            raise ValueError(f"{path.name} missing columns {missing}")
        out = df[list(GEO_KEEP)].rename(columns=GEO_KEEP)
        out["year"] = int(year)
        out["code"] = out["code"].astype(str).str.strip().str.upper()
        out["geo_lvl"] = out["geo_lvl"].astype(str).str.strip()
        out["geo_desc"] = out["geo_desc"].astype(str).str.strip()
        out["place_of_service"] = out["place_of_service"].astype(str).str.strip().str.upper()
        out["drug_ind"] = out["drug_ind"].astype(str).str.strip().str.upper()
        frames.append(out)
    geo = pd.concat(frames, ignore_index=True)
    return geo


def _is_code(val: str) -> bool:
    return bool(CODE_RE.match(str(val).strip()))


def _parse_yyyymmdd(val) -> int | None:
    s = str(val or "").strip()
    if not s or s in {"*", "=", ""}:
        return None
    digits = re.sub(r"\D", "", s)
    if len(digits) >= 8 and digits[:8].isdigit():
        return int(digits[:8])
    return None


def _read_ptp_txt(raw: bytes) -> pd.DataFrame:
    text = raw.decode("latin-1")
    rows = []
    for line in text.splitlines():
        parts = line.split("\t")
        if len(parts) < 6:
            continue
        c1, c2 = parts[0].strip(), parts[1].strip()
        if not (_is_code(c1) and _is_code(c2)):
            continue
        deletion = _parse_yyyymmdd(parts[4] if len(parts) > 4 else "")
        if deletion is not None and deletion < ACTIVE_ON:
            continue  # historical / already deleted edit
        try:
            modifier = int(str(parts[5]).strip()[0]) if str(parts[5]).strip()[:1].isdigit() else None
        except ValueError:
            modifier = None
        rows.append(
            {
                "column_one": c1.upper(),
                "column_two": c2.upper(),
                "modifier_indicator": modifier,
                "effective": _parse_yyyymmdd(parts[3] if len(parts) > 3 else ""),
            }
        )
    return pd.DataFrame(rows)


def build_ptp() -> pd.DataFrame:
    frames = []
    for path in PTP_ZIPS:
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}; run scripts/download_data.py --ncci-practitioner")
        with zipfile.ZipFile(path) as zf:
            names = [n for n in zf.namelist() if n.lower().endswith(".txt")]
            if not names:
                raise ValueError(f"No .TXT member in {path.name}")
            frames.append(_read_ptp_txt(zf.read(names[0])))
    ptp = pd.concat(frames, ignore_index=True)
    ptp = ptp.drop_duplicates(subset=["column_one", "column_two"], keep="last")
    return ptp


def build_mue() -> pd.DataFrame:
    if not MUE_ZIP.is_file():
        raise FileNotFoundError(f"Missing {MUE_ZIP}; run scripts/download_data.py --ncci-practitioner")
    with zipfile.ZipFile(MUE_ZIP) as zf:
        names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not names:
            raise ValueError(f"No .csv member in {MUE_ZIP.name}")
        raw = zf.read(names[0]).decode("latin-1")
    rows = []
    for line in raw.splitlines():
        # Do not keep rationale / descriptor fields (4th column).
        # CSV is simple 4-col after the header: code, mue, MAI, rationale.
        if line.count(",") < 2:
            continue
        # Use a conservative split: first field is the code.
        parts = [p.strip().strip('"') for p in line.split(",")]
        if not parts or not _is_code(parts[0]):
            continue
        try:
            mue = float(parts[1])
        except (ValueError, IndexError):
            continue
        mai = parts[2].strip()[0] if len(parts) > 2 and parts[2].strip()[:1].isdigit() else None
        rows.append({"code": parts[0].upper(), "mue": mue, "mai": int(mai) if mai is not None else None})
    return pd.DataFrame(rows).drop_duplicates(subset=["code"], keep="last")


def _compact_geo(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ("geo_lvl", "geo_desc", "place_of_service", "drug_ind", "code"):
        if col in out.columns:
            out[col] = out[col].astype(str).astype("category")
    for col in ("tot_providers", "tot_benes", "tot_bene_day_services", "year"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("Int32")
    for col in ("tot_services", "medicare_avg_submitted", "medicare_avg_allowed", "medicare_avg_paid"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float32")
    return out


def _write_geo_year(dest: Path, geo: pd.DataFrame, year: int) -> Path:
    part = _compact_geo(geo[geo["year"] == year].copy())
    path = dest / f"cms_geo_rates_{year}.parquet"
    part.to_parquet(path, index=False, compression="zstd")
    return path


def main() -> int:
    dest = processed_dir()
    dest.mkdir(parents=True, exist_ok=True)
    geo = build_geo()
    paths = {year: _write_geo_year(dest, geo, year) for year in sorted(int(y) for y in geo["year"].unique())}
    # Do not commit a combined file; year-split extracts stay smaller for Cloud.
    combined = dest / "cms_geo_rates.parquet"
    if combined.is_file():
        combined.unlink()

    ptp = build_ptp()
    ptp_path = dest / "ncci_ptp.parquet"
    ptp.to_parquet(ptp_path, index=False, compression="zstd")

    mue = build_mue()
    mue_path = dest / "ncci_mue.parquet"
    mue.to_parquet(mue_path, index=False, compression="zstd")

    def _year_info(year: int) -> dict:
        path = paths[year]
        part = geo[geo["year"] == year]
        return {
            "path": str(path.relative_to(ROOT)),
            "bytes": path.stat().st_size,
            "rows": int(len(part)),
            "n_codes": int(part["code"].nunique()),
            "n_geo": int(part["geo_desc"].nunique()),
            "geo_lvl": part["geo_lvl"].value_counts().to_dict(),
            "source_file": GEO_FILES[year].name,
        }

    p24 = paths[2024]
    p23 = paths.get(2023)
    app_load = p24.stat().st_size + ptp_path.stat().st_size + mue_path.stat().st_size
    total = app_load + (p23.stat().st_size if p23 is not None else 0)
    summary = {
        "geo_2024": _year_info(2024),
        "geo_2023": _year_info(2023) if 2023 in paths else None,
        "geo": {
            "years": sorted(paths),
            "descriptors_dropped": ["HCPCS_Desc"],
            "source_page": "https://data.cms.gov/provider-summary-by-type-of-service/medicare-physician-other-practitioners/medicare-physician-other-practitioners-by-geography-and-service",
            "source_urls": {
                "2024": "https://data.cms.gov/sites/default/files/2026-05/e534c74b-79b8-4892-8a95-5a17e2dfec9f/MUP_PHY_R26_P05_V10_D24_Geo.csv",
                "2023": "https://data.cms.gov/sites/default/files/2025-04/3b718a11-a28d-4c38-a13b-2c6eeb649980/MUP_PHY_R25_P05_V20_D23_Geo.csv",
            },
            "note": "The app and rate lookup load 2024. The 2023 file is used for lagged classifier features and year-over-year drift.",
        },
        "ncci_ptp": {
            "path": str(ptp_path.relative_to(ROOT)),
            "bytes": ptp_path.stat().st_size,
            "rows": int(len(ptp)),
            "source": "CMS practitioner PTP v323r0, effective 2026-10-01",
            "source_urls": [
                f"https://www.cms.gov/files/zip/medicare-ncci-2026q4-practitioner-ptp-edits-ccipra-v323r0-f{n}.zip"
                for n in (1, 2, 3, 4)
            ],
            "kept_columns": ["column_one", "column_two", "modifier_indicator", "effective"],
            "dropped": ["PTP Edit Rationale", "deleted edits before 2026-10-01"],
        },
        "ncci_mue": {
            "path": str(mue_path.relative_to(ROOT)),
            "bytes": mue_path.stat().st_size,
            "rows": int(len(mue)),
            "source": "CMS practitioner MUE table, effective 2026-10-01",
            "source_url": "https://www.cms.gov/files/zip/medicare-ncci-2026-q4-practitioner-services-mue-table.zip",
            "kept_columns": ["code", "mue", "mai"],
            "dropped": ["MUE Rationale"],
        },
        "app_load_bytes_2024_plus_ncci": app_load,
        "committed_extract_bytes": total,
    }
    (dest / "cms_extract_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"app_load_bytes={app_load} ({app_load/1e6:.1f} MB)")
    print(f"committed_extract_bytes={total} ({total/1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
