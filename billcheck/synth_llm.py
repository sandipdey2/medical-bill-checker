"""LLM-written synthetic test bills (LLM feature 15) for the adversarial part of llm_eval.

gpt-4o-mini (ChatPromptTemplate | with_structured_output(SyntheticBillSpec)) writes realistic, tricky
synthetic bills with ONE planted issue (high price, NCCI PTP pair, MUE overflow, duplicate, or clean),
constrained to code numbers that exist in the sample rate table and to PTP pairs / MUE caps computed
from the rule engine's own NCCI data. Every generated bill is then labeled by the deterministic rules
(did the planted issue fire?) and by an extraction round trip, so a bad generation is visible instead
of silently polluting the eval. No real patient data; code numbers only (no CPT descriptors).

Offline the template generator in billcheck.synth is used, with the same output shape.
"""

from __future__ import annotations

import json
from functools import lru_cache
from itertools import cycle
from typing import Any

from langchain_core.prompts import ChatPromptTemplate

from .extract import Bill, LineItem, classify_code, extract_regex
from .schemas import SyntheticBillSpec
from .synth import _desc  # neutral "as billed" phrases: LLM-written descriptions are discarded (no CPT descriptors)

ISSUES = ("high_price", "ptp", "mue", "duplicate", "clean")
EXTRA_CODES = ("82040", "82947", "84132", "85025")

PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You write SYNTHETIC itemized hospital bills to test a bill-review tool. Use only code numbers from "
            "ALLOWED CODES, 2-6 lines, realistic charges near the sample cash price unless the planted issue needs "
            "otherwise. Plant exactly the requested issue: high_price = one line charged 4-10x its Medicare allowed "
            "amount; ptp = include both codes of one listed PTP pair; mue = one line whose units exceed its listed MUE "
            "cap; duplicate = the same code, units and charge on two lines; clean = nothing unusual. Make it tricky "
            "but fair (e.g. near-duplicate lines that differ in units, a modifier, unusual ordering) and say what the "
            "trick is. List the planted code(s). Descriptions must be short 'as billed' phrases, never official CPT "
            "descriptors. Invent provider names (no real patients).",
        ),
        ("human", "PLANTED ISSUE: {issue}\nVARIANT: {variant}\n\nALLOWED CODES (code, sample cash, Medicare allowed):\n{codes}\n\nPTP PAIRS:\n{ptp}\n\nMUE CAPS:\n{mue}"),
    ]
)


@lru_cache(maxsize=1)
def context() -> dict[str, Any]:
    """Codes with sample prices, and PTP pairs / MUE caps among them from the rule engine's NCCI data."""
    import pandas as pd

    from .paths import samples_dir
    from .tools import check_ncci

    rates = pd.read_csv(samples_dir() / "rates.csv", comment="#")
    rates["code"] = rates["code"].astype(str).str.upper()
    first = rates.groupby("code").first().reset_index()
    codes = {r.code: {"cash": float(r.cash), "allowed": float(r.medicare_avg_allowed)} for r in first.itertuples()}
    for c in EXTRA_CODES:
        codes.setdefault(c, {"cash": 30.0, "allowed": 8.0})
    all_codes = sorted(codes)
    ptp = check_ncci.invoke({"codes": all_codes}).get("ptp") or []
    pairs = sorted({(str(h.get("column_one")), str(h.get("column_two"))) for h in ptp if h.get("column_one") and h.get("column_two")})
    mue = check_ncci.invoke({"codes": all_codes, "units": {c: 9999 for c in all_codes}}).get("mue") or []
    caps = {str(h.get("code")): h.get("mue") for h in mue if h.get("code")}
    return {"codes": codes, "ptp_pairs": pairs, "mue_caps": caps}


def spec_chain(structured_llm=None, seed: int = 42):
    from .llm import structured_model

    return PROMPT | (structured_llm or structured_model(SyntheticBillSpec, temperature=0.8, seed=seed))


def spec_to_bill(spec: SyntheticBillSpec, bill_id: str, allowed_codes: set[str]) -> Bill:
    lines = []
    for ln in spec.lines:
        code = str(ln.code).strip().upper()
        if code not in allowed_codes:
            continue
        lines.append(LineItem(line_id=f"L{len(lines) + 1}", code=code, code_system=classify_code(code),
                              units=max(float(ln.units), 1.0), charge=round(max(float(ln.charge), 0.01), 2),
                              description_as_billed=_desc(code)))
    return Bill(bill_id=bill_id, hospital_name=spec.hospital_name[:80], service_date=spec.service_date[:20],
                payer_name=spec.payer_name[:60] or "Sample Health Plan", lines=lines, extract_method="synthetic_llm")


def render(bill: Bill) -> str:
    from .vision import bill_to_text

    return bill_to_text(bill)


def detected(issue: str, bill: Bill) -> bool:
    from .rules import evaluate_bill

    res = evaluate_bill(bill)
    flags = {f for r in res.get("line_results") or [] for f in r.get("flags") or []}
    return {
        "high_price": bool(flags & {"HIGH_ALLOWED_RATIO", "HIGH_ROBUST_Z", "ABOVE_CASH", "ABOVE_MAX_NEGOTIATED"}),
        "ptp": bool(res.get("ptp")),
        "mue": bool(res.get("mue")),
        "duplicate": bool(res.get("duplicates")),
        "clean": not flags and not res.get("ptp") and not res.get("mue") and not res.get("duplicates"),
    }[issue]


def _row(bill: Bill, issue: str, source: str, trick: str = "", planted_codes: list[str] | None = None) -> dict[str, Any]:
    from .extract import diff_bills

    text = render(bill)
    return {"bill_id": bill.bill_id, "issue": issue, "planted_codes": planted_codes or [], "trick": trick, "text": text,
            "source": source, "n_lines": len(bill.lines), "rule_detected": detected(issue, bill),
            "regex_round_trip": not diff_bills(bill, extract_regex(text))}


def generate(n: int = 4, seed: int = 42, *, use_llm: bool = False, structured_llm=None) -> list[dict[str, Any]]:
    from .llm import run_config, use_feature
    from .synth import generate_bills

    if not use_feature("synth_llm_bills", use_llm, structured_llm):
        return [_row(Bill.model_validate(b.bill), b.issue, "template") for b in generate_bills(n=n, seed=seed)]
    ctx = context()
    codes_txt = "\n".join(f"{c}, {v['cash']:.2f}, {v['allowed']:.2f}" for c, v in sorted(ctx["codes"].items()))
    ptp_txt = "\n".join(f"{a} + {b}" for a, b in ctx["ptp_pairs"][:20]) or "(none)"
    mue_txt = "\n".join(f"{c}: {m}" for c, m in sorted(ctx["mue_caps"].items())) or "(none)"
    out = []
    for i, issue in zip(range(n), cycle(ISSUES)):
        bill_id = f"SYN-LLM-{seed}-{i:03d}-{issue}"
        try:
            spec = spec_chain(structured_llm, seed=seed + i).invoke(
                {"issue": issue, "variant": i, "codes": codes_txt, "ptp": ptp_txt, "mue": mue_txt}, config=run_config("synth_llm"))
            bill = spec_to_bill(spec, bill_id, set(ctx["codes"]))
            if not bill.lines:
                raise ValueError("no allowed codes in the generated bill")
            out.append(_row(bill, issue, "llm", spec.trick, [str(c) for c in spec.planted_codes]))
        except Exception as exc:
            from .llm_errors import describe_llm_error
            from .synth import generate_one

            b = generate_one(issue if issue in ISSUES else "clean", seed, i)
            out.append({**_row(Bill.model_validate(b.bill), issue, "template_fallback"), "error": describe_llm_error(exc)})
    return out


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by: dict[str, list[bool]] = {}
    for r in rows:
        by.setdefault(r["issue"], []).append(bool(r["rule_detected"]))
    sources: dict[str, int] = {}
    for r in rows:
        sources[r["source"]] = sources.get(r["source"], 0) + 1
    return {
        "n": len(rows),
        "sources": sources,
        "planted_issue_detected_rate": round(sum(bool(r["rule_detected"]) for r in rows) / max(len(rows), 1), 3),
        "by_issue": {k: round(sum(v) / len(v), 3) for k, v in sorted(by.items())},
        "regex_round_trip_rate": round(sum(bool(r["regex_round_trip"]) for r in rows) / max(len(rows), 1), 3),
        "n_with_trick": sum(1 for r in rows if r.get("trick")),
    }


if __name__ == "__main__":
    from .config import llm_configured

    rows = generate(4, use_llm=llm_configured())
    print(json.dumps(summarize(rows), indent=2))
