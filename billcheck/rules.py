"""Deterministic review flags: CMS practitioner NCCI PTP/MUE checks (sample tables as fallback) and price rules."""

from __future__ import annotations

from functools import lru_cache

import pandas as pd

from .config import DEFAULT_RATIO_FLAG, DEFAULT_ROBUST_Z_FLAG, params_section
from .extract import Bill, LineItem
from .paths import samples_dir
from .rates import lookup_rate
from .stats import line_stats, ratio


def _ncci_source() -> str:
    """Which edit tables the PTP/MUE checks used: the committed CMS extract or the sample CSVs."""
    from .cms_data import extract_available

    processed = samples_dir().parent / "processed"
    if extract_available() and (processed / "ncci_ptp.parquet").is_file() and (processed / "ncci_mue.parquet").is_file():
        return "cms_ncci_practitioner"
    return "sample_tables"


@lru_cache(maxsize=1)
def load_ptp() -> pd.DataFrame:
    from .cms_data import extract_available, load_ptp as load_cms_ptp

    if extract_available() and (samples_dir().parent / "processed" / "ncci_ptp.parquet").is_file():
        return load_cms_ptp()
    path = samples_dir() / "ncci_ptp_sample.csv"
    df = pd.read_csv(path, comment="#")
    df["column_one"] = df["column_one"].astype(str).str.strip().str.upper()
    df["column_two"] = df["column_two"].astype(str).str.strip().str.upper()
    df["modifier_indicator"] = df["modifier_indicator"].astype(int)
    return df


@lru_cache(maxsize=1)
def load_mue() -> pd.DataFrame:
    from .cms_data import extract_available, load_mue as load_cms_mue

    if extract_available() and (samples_dir().parent / "processed" / "ncci_mue.parquet").is_file():
        return load_cms_mue()
    path = samples_dir() / "ncci_mue_sample.csv"
    df = pd.read_csv(path, comment="#")
    df["code"] = df["code"].astype(str).str.strip().str.upper()
    df["mue"] = df["mue"].astype(float)
    return df


def _thresholds() -> tuple[float, float]:
    cfg = params_section("flags")
    return float(cfg.get("ratio_flag", DEFAULT_RATIO_FLAG)), float(cfg.get("robust_z_flag", DEFAULT_ROBUST_Z_FLAG))


def _ptp_hits(bill: Bill) -> list[dict]:
    from .cms_data import extract_available, ptp_index

    codes = {ln.code: ln for ln in bill.lines}
    hits = []
    if extract_available():
        idx = ptp_index()
        seen = set()
        for one, ln_one in codes.items():
            for two, modifier in idx.get(one, []):
                if two not in codes:
                    continue
                key = (one, two)
                if key in seen:
                    continue
                seen.add(key)
                ln = codes[two]
                allowed = modifier == 1 and bool(ln.modifiers)
                if not allowed:
                    hits.append(
                        {
                            "rule_id": "PTP",
                            "column_one": one,
                            "column_two": two,
                            "modifier_indicator": modifier,
                            "line_id": ln.line_id,
                            "note": "CMS practitioner PTP (code numbers only)",
                        }
                    )
        return hits
    table = load_ptp()
    for _, row in table.iterrows():
        one, two = row["column_one"], row["column_two"]
        if one in codes and two in codes:
            ln = codes[two]
            allowed = int(row["modifier_indicator"]) == 1 and bool(ln.modifiers)
            if not allowed:
                hits.append(
                    {
                        "rule_id": "PTP",
                        "column_one": one,
                        "column_two": two,
                        "modifier_indicator": int(row["modifier_indicator"]),
                        "line_id": ln.line_id,
                        "note": str(row.get("note") or "illustrative sample pair"),
                    }
                )
    return hits


def _mue_hits(bill: Bill) -> list[dict]:
    table = load_mue()
    caps = {str(r["code"]): float(r["mue"]) for _, r in table.iterrows()}
    hits = []
    for ln in bill.lines:
        cap = caps.get(ln.code)
        if cap is None:
            continue
        if ln.units > cap:
            hits.append(
                {
                    "rule_id": "MUE",
                    "code": ln.code,
                    "units": ln.units,
                    "mue": cap,
                    "line_id": ln.line_id,
                }
            )
    return hits


def _duplicate_hits(bill: Bill) -> list[dict]:
    seen: dict[tuple, LineItem] = {}
    hits = []
    for ln in bill.lines:
        key = (ln.code, round(ln.units, 4), round(ln.charge, 2), tuple(ln.modifiers))
        if key in seen:
            hits.append(
                {
                    "rule_id": "DUPLICATE",
                    "code": ln.code,
                    "line_id": ln.line_id,
                    "other_line_id": seen[key].line_id,
                }
            )
        else:
            seen[key] = ln
    return hits


def evaluate_line(line: LineItem, hospital_name: str = "", state: str = "") -> dict:
    ratio_flag, z_flag = _thresholds()
    rate = lookup_rate(line.code, hospital_name=hospital_name, state=state)
    stats = line_stats(line.code, line.charge)
    flags: list[str] = []
    details: dict = {
        "line_id": line.line_id,
        "code": line.code,
        "units": line.units,
        "billed": line.charge,
        "rate": None,
        "stats": stats,
        "ratios": {},
        "flags": flags,
    }
    if rate:
        details["rate"] = {
            "hospital_id": rate.get("hospital_id"),
            "hospital_name": rate.get("hospital_name"),
            "gross": _num(rate.get("gross")),
            "cash": _num(rate.get("cash")),
            "min_negotiated": _num(rate.get("min_negotiated")),
            "max_negotiated": _num(rate.get("max_negotiated")),
            "medicare_avg_submitted": _num(rate.get("medicare_avg_submitted")),
            "medicare_avg_allowed": _num(rate.get("medicare_avg_allowed")),
            "medicare_avg_paid": _num(rate.get("medicare_avg_paid")),
            "geography": rate.get("geography"),
            "year": rate.get("year"),
            "source": rate.get("source"),
        }
        r = details["ratios"]
        r["billed_to_allowed"] = ratio(line.charge, details["rate"]["medicare_avg_allowed"])
        r["billed_to_cash"] = ratio(line.charge, details["rate"]["cash"])
        r["billed_to_max_negotiated"] = ratio(line.charge, details["rate"]["max_negotiated"])
        if details["rate"]["max_negotiated"] is not None and line.charge > details["rate"]["max_negotiated"]:
            flags.append("ABOVE_MAX_NEGOTIATED")
        if details["rate"]["cash"] is not None and line.charge > details["rate"]["cash"]:
            flags.append("ABOVE_CASH")
        if r["billed_to_allowed"] is not None and r["billed_to_allowed"] >= ratio_flag:
            flags.append("HIGH_ALLOWED_RATIO")
    rz = stats.get("robust_z_vs_submitted") or stats.get("robust_z")
    if rz is not None and abs(float(rz)) >= z_flag and float(rz) > 0:
        flags.append("HIGH_ROBUST_Z")
    details["flagged"] = bool(flags)
    return details


def _num(v) -> float | None:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def evaluate_bill(bill: Bill) -> dict:
    """Run all deterministic rules. The displayed flags come from this function, not the classifier."""
    ptp = _ptp_hits(bill)
    mue = _mue_hits(bill)
    dups = _duplicate_hits(bill)
    line_results = [evaluate_line(ln, hospital_name=bill.hospital_name, state=getattr(bill, 'state', '') or '') for ln in bill.lines]
    ptp_ids = {h["line_id"] for h in ptp}
    mue_ids = {h["line_id"] for h in mue}
    dup_ids = {h["line_id"] for h in dups}
    for row in line_results:
        if row["line_id"] in ptp_ids:
            row["flags"].append("PTP")
            row["flagged"] = True
        if row["line_id"] in mue_ids:
            row["flags"].append("MUE")
            row["flagged"] = True
        if row["line_id"] in dup_ids:
            row["flags"].append("DUPLICATE")
            row["flagged"] = True
    gfe_flag = None
    total = sum(ln.charge for ln in bill.lines)
    if bill.good_faith_estimate is not None and total >= bill.good_faith_estimate + 400:
        gfe_flag = {
            "rule_id": "PPDR_THRESHOLD",
            "billed_total": total,
            "good_faith_estimate": bill.good_faith_estimate,
            "difference": round(total - bill.good_faith_estimate, 2),
            "note": "Numerical $400 threshold only; not a legal eligibility decision.",
        }
    any_flags = any(r["flagged"] for r in line_results) or bool(gfe_flag)
    return {
        "line_results": line_results,
        "ptp": ptp,
        "mue": mue,
        "duplicates": dups,
        "gfe": gfe_flag,
        "billed_total": round(total, 2),
        "any_flagged": any_flags,
        "source": _ncci_source(),
    }
