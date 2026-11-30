"""Rule-based reviewer: disclaimer, citations, exact dollar figures, forbidden phrases.

The writer cannot override these checks. An optional LLM-as-judge score is attached when a
key is configured; it never replaces the rule verdict.
"""

from __future__ import annotations

import re

from .config import DISCLAIMER, FORBIDDEN_PHRASES, grounding_floor, llm_configured
from .rag import grounding_score


# Accept $1200.00 and $1,200.00 as the same amount. The first alternative must
# come first so a thousands-separated figure is not parsed as the tail only
# (e.g. "$1,200.00" must not become "200.00").
_MONEY_RE = re.compile(
    r"\$?\s*([0-9]{1,3}(?:,[0-9]{3})+\.\d{2}|[0-9]+\.\d{2})"
)


def _normalize_amount(token: str) -> str:
    return f"{float(str(token).replace(',', '')):.2f}"


def _amounts_in_text(text: str) -> set[str]:
    found = _MONEY_RE.findall(text or "")
    return {_normalize_amount(x) for x in found}


def format_usd(value) -> str:
    """Canonical dollar string with two cents and no thousands separators."""
    return f"${float(value):.2f}"


def required_amount_strings(locked: dict) -> list[str]:
    """Centicimal amounts the letter must include (without a $ prefix)."""
    required: list[str] = []
    for row in locked.get("lines") or []:
        if row.get("billed") is not None:
            required.append(_normalize_amount(f"{float(row['billed']):.2f}"))
    if locked.get("billed_total") is not None:
        required.append(_normalize_amount(f"{float(locked['billed_total']):.2f}"))
    return required


_MONEY_KEYS = {
    "billed",
    "billed_total",
    "cash",
    "gross",
    "min_negotiated",
    "max_negotiated",
    "medicare_avg_allowed",
    "medicare_avg_submitted",
    "medicare_avg_paid",
    "good_faith_estimate",
    "difference",
    "charge",
    "amount",
}


def allowed_amount_strings(locked: dict) -> set[str]:
    """Dollar amounts the letter may mention: billed figures and computed reference rates."""
    allowed: set[str] = set(required_amount_strings(locked))

    def walk(obj, key: str | None = None):
        if isinstance(obj, dict):
            for k, v in obj.items():
                walk(v, str(k))
        elif isinstance(obj, list):
            for v in obj:
                walk(v, key)
        elif key in _MONEY_KEYS and isinstance(obj, (int, float)) and not isinstance(obj, bool):
            allowed.add(_normalize_amount(f"{float(obj):.2f}"))
        elif key in _MONEY_KEYS and isinstance(obj, str):
            try:
                allowed.add(_normalize_amount(f"{float(obj.replace(',', '').replace('$', '')):.2f}"))
            except ValueError:
                return

    walk(locked)
    gfe = locked.get("gfe")
    if isinstance(gfe, dict):
        walk(gfe)
    return allowed


def locked_amount_strings(locked: dict) -> list[str]:
    vals: list[str] = []

    def walk(obj):
        if isinstance(obj, dict):
            for v in obj.values():
                walk(v)
        elif isinstance(obj, list):
            for v in obj:
                walk(v)
        elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
            # dollar-like values (skip pure z-scores and small unit counts already handled)
            if abs(float(obj)) >= 1:
                vals.append(f"{float(obj):.2f}")

    walk(locked)
    # unique, keep billed amounts first if present
    seen = []
    for v in vals:
        if v not in seen:
            seen.append(v)
    return seen


def rule_review(letter: str, locked: dict, passages: list[dict] | None = None) -> dict:
    letter = letter or ""
    low = letter.lower()
    issues: list[str] = []
    if "educational tool" not in low and "does not determine what is owed" not in low and DISCLAIMER.lower()[:40] not in low:
        # require at least a compact form of the disclaimer
        if "not legal" not in low and "does not provide legal" not in low:
            issues.append("missing_disclaimer")
        elif "educational" not in low:
            issues.append("missing_disclaimer")

    forbidden_hits = [p for p in FORBIDDEN_PHRASES if p in low]
    if forbidden_hits:
        issues.append("forbidden_phrase:" + ",".join(forbidden_hits))

    required_amounts = required_amount_strings(locked)
    present = _amounts_in_text(letter)
    missing = [a for a in required_amounts if a not in present]
    if missing:
        issues.append("missing_amounts:" + ",".join(missing[:8]))
    allowed = allowed_amount_strings(locked)
    unexpected = sorted(a for a in present if a not in allowed)
    if unexpected:
        issues.append("unexpected_amounts:" + ",".join(unexpected[:8]))

    passages = passages or locked.get("passages") or []
    ground = grounding_score(letter, passages)
    cited = False
    for p in passages:
        url = str(p.get("source_url") or "")
        rid = str(p.get("rule_id") or "")
        if url and url in letter:
            cited = True
        if rid and rid in letter:
            cited = True
    if passages and not cited:
        issues.append("missing_citations")
    if passages and ground < grounding_floor():
        issues.append(f"low_grounding:{ground:.2f}")

    return {
        "passed": not issues,
        "issues": issues,
        "forbidden_hits": forbidden_hits,
        "grounding_score": ground,
        "missing_amounts": missing,
        "unexpected_amounts": unexpected,
        "source": "rules",
    }


def llm_judge(letter: str, locked: dict) -> dict | None:
    """Optional faithfulness judge. Returns None when no API key is configured."""
    if not llm_configured():
        return None
    try:
        from langchain_openai import ChatOpenAI
        import json

        from .config import model_name, openai_api_key, openai_base_url

        llm = ChatOpenAI(
            model=model_name(),
            temperature=0,
            api_key=openai_api_key(),
            base_url=openai_base_url(),
        )
        prompt = (
            "Score this inquiry letter. Reply with JSON only: "
            '{"faithfulness": 0-1, "coverage": 0-1, "has_disclaimer": true/false, "notes": "..."} . '
            "Faithfulness is 0 if any dollar amount disagrees with the locked table. "
            "This is an educational letter; it must not say the patient was overcharged.\n\n"
            f"LOCKED:\n{json.dumps(locked, default=str)[:4000]}\n\nLETTER:\n{letter[:4000]}"
        )
        resp = llm.invoke(prompt)
        content = resp.content if isinstance(resp.content, str) else str(resp.content)
        content = content.strip()
        if content.startswith("```"):
            import re as _re

            content = _re.sub(r"^```(?:json)?\s*|\s*```$", "", content).strip()
        data = json.loads(content)
        return {
            "faithfulness": float(data.get("faithfulness", 0)),
            "coverage": float(data.get("coverage", 0)),
            "has_disclaimer": bool(data.get("has_disclaimer", False)),
            "notes": str(data.get("notes") or ""),
            "source": "llm_judge",
        }
    except Exception as exc:
        return {"source": "llm_judge_error", "error_type": type(exc).__name__}


def review(letter: str, locked: dict, passages: list[dict] | None = None, use_judge: bool = True) -> dict:
    result = rule_review(letter, locked, passages)
    if use_judge:
        judged = llm_judge(letter, locked)
        if judged is not None:
            result["llm_judge"] = judged
            if judged.get("faithfulness") is not None and float(judged["faithfulness"]) < 0.8:
                result["issues"] = list(result["issues"]) + ["llm_judge_faithfulness"]
                result["passed"] = False
    return result
