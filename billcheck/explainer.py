"""Grounded flag-explanation agent (LangChain LCEL + @tool evidence + structured output).

For the highest-priority flagged lines (router queue order, capped at MAX_LINES so cost stays bounded)
it gathers evidence with the LangChain tools in billcheck.tools (lookup_price, search_policy) plus the
NCCI PTP/MUE/duplicate hits already in the locked table, then runs

    ChatPromptTemplate | ChatOpenAI(gpt-4o-mini).with_structured_output(ExplanationSet)

to write a 1-3 sentence plain-language explanation per (line, flag). Every LLM explanation is checked
before it is kept: the pair must exist, no forbidden phrase (e.g. "overcharged"), and every dollar
amount must already be in the locked table. A failing item is replaced by the deterministic template
explanation, which is also the whole output when the LLM is off.
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.prompts import ChatPromptTemplate

from .config import FORBIDDEN_PHRASES
from .reviewer import _amounts_in_text, allowed_amount_strings, format_usd
from .schemas import ExplanationSet, FlagExplanation

MAX_LINES = 6

PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You explain medical-bill review flags to a patient in plain language. Use ONLY the evidence given. "
            "Write 1-3 short sentences per (line_id, flag) pair in PAIRS and list the evidence ids you used. "
            "Copy any dollar amount exactly from the evidence; never compute or invent numbers. A flag means "
            "'ask the provider to review this line', not an error or fraud finding. Never say the patient was "
            "overcharged, never give legal or medical advice, and do not invent official CPT descriptors.",
        ),
        ("human", "PAIRS:\n{pairs}\n\nEVIDENCE:\n{evidence}"),
    ]
)


def _money(v) -> str | None:
    try:
        return format_usd(float(v)) if v is not None else None
    except (TypeError, ValueError):
        return None


def template_explanation(row: dict, flag: str, locked: dict) -> FlagExplanation:
    lid, code = str(row.get("line_id")), str(row.get("code") or "")
    billed = _money(row.get("billed")) or "the billed amount"
    allowed = _money(row.get("medicare_avg_allowed"))
    where = " ".join(str(x) for x in (row.get("year"), row.get("geography")) if x)
    if flag == "HIGH_ALLOWED_RATIO" and allowed:
        text = (f"Line {lid} (code {code}) was billed at {billed}, well above the {where} CMS Medicare allowed amount "
                f"of {allowed}. That gap is past the review threshold, so it is reasonable to ask how the charge was set.")
        ev = [f"CMS rate {code} {where}".strip()]
    elif flag == "HIGH_ROBUST_Z":
        text = (f"Line {lid} (code {code}) at {billed} is an outlier compared with what providers typically submit "
                "to Medicare for this code (robust z-score above the threshold).")
        ev = [f"robust_z {code}"]
    elif flag in ("ABOVE_CASH", "ABOVE_MAX_NEGOTIATED"):
        ref = _money(row.get("cash") if flag == "ABOVE_CASH" else row.get("max_negotiated"))
        label = "sample cash price" if flag == "ABOVE_CASH" else "highest sample negotiated rate"
        text = f"Line {lid} (code {code}) at {billed} is above the {label}" + (f" of {ref}." if ref else ".") + " The sample is illustrative, so ask for the provider's own published rate."
        ev = [f"sample rate {code}"]
    elif flag == "PTP":
        pair = next((h for h in locked.get("ptp") or [] if h.get("line_id") == lid), {})
        text = (f"Codes {pair.get('column_one', '?')} and {pair.get('column_two', code)} are a CMS NCCI procedure-to-procedure pair: "
                "they are usually not billed together on the same day without a supporting modifier, so ask whether line "
                f"{lid} should be bundled.")
        ev = [f"PTP {pair.get('column_one', '?')}/{pair.get('column_two', code)}"]
    elif flag == "MUE":
        hit = next((h for h in locked.get("mue") or [] if h.get("line_id") == lid), {})
        text = (f"Line {lid} bills {hit.get('units', row.get('units'))} units of code {code}, above the CMS medically unlikely "
                f"edit cap of {hit.get('mue', '?')} units per day. Ask the provider to confirm the unit count.")
        ev = [f"MUE {code} cap {hit.get('mue', '?')}"]
    elif flag == "DUPLICATE":
        hit = next((h for h in locked.get("duplicates") or [] if h.get("line_id") == lid), {})
        text = f"Line {lid} repeats code {code} with the same units and charge as line {hit.get('other_line_id', '?')}. Ask whether both services were actually provided."
        ev = [f"DUPLICATE {code}"]
    else:
        text = f"Line {lid} (code {code}) was flagged ({flag}) for review."
        ev = [flag]
    return FlagExplanation(line_id=lid, flag=flag, explanation=text, evidence=ev)


def _pairs_in_priority(locked: dict, routing: dict) -> list[tuple[str, str]]:
    order = [q.get("line_id") for q in (routing or {}).get("queue") or []]
    rows = {str(r.get("line_id")): r for r in locked.get("lines") or [] if r.get("flags")}
    ids = [i for i in order if i in rows] + [i for i in rows if i not in order]
    return [(lid, str(f)) for lid in ids[:MAX_LINES] for f in rows[lid].get("flags") or []]


def gather_evidence(locked: dict, pairs: list[tuple[str, str]], state: str = "") -> dict[str, Any]:
    """Evidence for the prompt, collected through the LangChain tools."""
    from .tools import lookup_price, search_policy

    rows = {str(r.get("line_id")): r for r in locked.get("lines") or []}
    lines = []
    for lid in dict.fromkeys(lid for lid, _ in pairs):
        r = rows[lid]
        price = lookup_price.invoke({"code": str(r.get("code") or ""), "state": state})
        lines.append({
            "line_id": lid, "code": r.get("code"), "units": r.get("units"), "billed": r.get("billed"), "flags": r.get("flags"),
            "locked_reference": {k: r.get(k) for k in ("cash", "max_negotiated", "medicare_avg_allowed", "year", "geography", "robust_z", "flag_probability")},
            "cms_rate_tool": price.get("rate"),
        })
    flags = sorted({f for _, f in pairs})
    policy = search_policy.invoke({"query": " ".join(flags) + " review", "k": 2})
    return {
        "lines": lines,
        "ptp": locked.get("ptp") or [],
        "mue": locked.get("mue") or [],
        "duplicates": locked.get("duplicates") or [],
        "policy": [{"rule_id": p.get("rule_id"), "passage": str(p.get("passage"))[:400]} for p in policy],
    }


def validate(item: FlagExplanation, pairs: set[tuple[str, str]], locked: dict) -> str:
    """'' when the LLM explanation is safe to keep, else the reason it was replaced."""
    if (item.line_id, item.flag) not in pairs:
        return "unknown_pair"
    low = item.explanation.lower()
    if any(p in low for p in FORBIDDEN_PHRASES) or "overcharg" in low:
        return "forbidden_phrase"
    if _amounts_in_text(item.explanation) - allowed_amount_strings(locked):
        return "unexpected_amount"
    return ""


def explain(locked: dict, routing: dict | None = None, *, use_llm: bool = False, structured_llm=None, state: str = "") -> dict:
    """Return {"items": [...], "source": "llm"|"template"|"template_fallback", "replaced": n, "error": ""}."""
    from .config import llm_configured

    pairs = _pairs_in_priority(locked, routing or {})
    rows = {str(r.get("line_id")): r for r in locked.get("lines") or []}
    templates = {p: template_explanation(rows[p[0]], p[1], locked) for p in pairs}
    out = {"items": [t.model_dump() for t in templates.values()], "source": "template", "replaced": 0, "error": "", "max_lines": MAX_LINES}
    if not pairs or not (structured_llm is not None or (use_llm and llm_configured())):
        return out
    try:
        from .llm import structured_model

        chain = PROMPT | (structured_llm or structured_model(ExplanationSet))
        result = chain.invoke({"pairs": json.dumps(pairs), "evidence": json.dumps(gather_evidence(locked, pairs, state), default=str)[:12000]})
        result = result if isinstance(result, ExplanationSet) else ExplanationSet.model_validate(result)
        allowed, kept, replaced = set(pairs), {}, 0
        for item in result.items:
            if validate(item, allowed, locked) == "" and (item.line_id, item.flag) not in kept:
                kept[(item.line_id, item.flag)] = item
        items = []
        for p in pairs:
            if p in kept:
                items.append(kept[p].model_dump())
            else:
                replaced += 1
                items.append(templates[p].model_dump())
        return {**out, "items": items, "source": "llm", "replaced": replaced}
    except Exception as exc:
        from .llm_errors import describe_llm_error

        return {**out, "source": "template_fallback", "error": describe_llm_error(exc)}
