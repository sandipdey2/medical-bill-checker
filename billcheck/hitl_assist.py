"""LLM feature 11: suggestions for the human-in-the-loop reviewer (LangChain structured output).

At the flags gate the LLM proposes which flagged lines look like false positives (with a short note);
at the letter gate it proposes a reviewer note on how to fix the letter. Suggestions are put in the
interrupt payload and shown in the UI / API next to the decision form. They are never applied
automatically: the human still makes the decision (automation-bias risk is called out in the UI).

Every suggested line id is checked against the paused queue; offline, a deterministic suggestion
(dismiss only lines the critic marked weak_evidence) is used.
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.prompts import ChatPromptTemplate

from .config import FORBIDDEN_PHRASES
from .schemas import HumanSuggestion

FLAGS_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You assist a human reviewer of medical-bill review flags. For each queued line you see the flags, "
            "priority, dollar impact, the critic agent's verdicts and plain-language explanations. Suggest which "
            "line ids look like false positives the reviewer may want to dismiss (only lines whose evidence is weak), "
            "and a one-sentence note for the audit trail. Be conservative: coding edits (PTP, MUE) and duplicates "
            "with clear evidence should NOT be dismissed. Never say the patient was overcharged.",
        ),
        ("human", "QUEUE:\n{items}"),
    ]
)

LETTER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "A draft inquiry letter failed automated checks and is waiting for a human. Using the rule-review "
            "issues and the judge's rubric, write a short suggested_note (max 3 sentences) telling the human what "
            "to fix (missing amounts, citations, disclaimer, tone). Leave suggested_dismiss_line_ids empty.",
        ),
        ("human", "ISSUES:\n{issues}\n\nJUDGE:\n{judge}\n\nLETTER (first 2000 chars):\n{letter}"),
    ]
)


def _clean(text: str) -> bool:
    low = (text or "").lower()
    return not (any(p in low for p in FORBIDDEN_PHRASES) or "overcharg" in low)


def deterministic_flags_suggestion(items: list[dict]) -> dict[str, Any]:
    weak = []
    for it in items:
        verdicts = [c for c in it.get("critic") or [] if c]
        if verdicts and all(c.get("verdict") == "weak_evidence" for c in verdicts):
            weak.append(str(it.get("line_id")))
    note = (f"Critic marked {', '.join(weak)} as weak evidence; consider dismissing after checking the bill." if weak
            else "All queued flags have supporting evidence; review the top-priority lines first.")
    return {"suggested_dismiss_line_ids": weak, "suggested_note": note, "rationale": "deterministic: critic weak_evidence only", "source": "rules"}


def suggest_flags_decision(items: list[dict], *, use_llm: bool = False, structured_llm=None) -> dict[str, Any]:
    from .llm import run_config, structured_model, use_feature

    base = deterministic_flags_suggestion(items)
    if not items or not use_feature("hitl_suggestion", use_llm, structured_llm):
        return base
    valid = {str(it.get("line_id")) for it in items}
    slim = [
        {k: it.get(k) for k in ("line_id", "code", "flags", "priority", "dollar_impact", "repeat_hits")}
        | {"critic": [(c or {}).get("verdict") for c in it.get("critic") or []], "explanations": it.get("explanations")}
        for it in items[:12]
    ]
    try:
        chain = FLAGS_PROMPT | (structured_llm or structured_model(HumanSuggestion))
        res: HumanSuggestion = chain.invoke({"items": json.dumps(slim, default=str)}, config=run_config("hitl_suggestion"))
    except Exception as exc:
        from .llm_errors import describe_llm_error

        return {**base, "source": "rules_fallback", "error": describe_llm_error(exc)}
    ids = [i for i in dict.fromkeys(str(x) for x in res.suggested_dismiss_line_ids) if i in valid]
    if not _clean(res.suggested_note + " " + res.rationale):
        return {**base, "source": "rules_fallback", "error": "forbidden_phrase"}
    return {"suggested_dismiss_line_ids": ids, "suggested_note": res.suggested_note, "rationale": res.rationale,
            "source": "llm", "dropped_unknown_ids": len(res.suggested_dismiss_line_ids) - len(ids)}


def suggest_letter_note(letter: str, issues: list[str], judge: dict | None, *, use_llm: bool = False, structured_llm=None) -> dict[str, Any]:
    from .llm import run_config, structured_model, use_feature

    base = {"suggested_dismiss_line_ids": [], "suggested_note": ("Fix: " + "; ".join(issues[:6])) if issues else "Check tone, amounts and citations.",
            "rationale": "deterministic: rule-review issues", "source": "rules"}
    if not use_feature("hitl_suggestion", use_llm, structured_llm):
        return base
    try:
        chain = LETTER_PROMPT | (structured_llm or structured_model(HumanSuggestion))
        res: HumanSuggestion = chain.invoke(
            {"issues": json.dumps(issues), "judge": json.dumps({k: (judge or {}).get(k) for k in ("scores", "rationales", "mean")}, default=str),
             "letter": (letter or "")[:2000]},
            config=run_config("hitl_letter_suggestion"),
        )
    except Exception as exc:
        from .llm_errors import describe_llm_error

        return {**base, "source": "rules_fallback", "error": describe_llm_error(exc)}
    if not _clean(res.suggested_note):
        return {**base, "source": "rules_fallback", "error": "forbidden_phrase"}
    return {"suggested_dismiss_line_ids": [], "suggested_note": res.suggested_note, "rationale": res.rationale, "source": "llm"}
