"""Router: content-based lanes plus priority-based escalation.

Runs after the parallel specialists (pricing, rules, classifier, rag) fan in. It decides:

1. Path (content-based). A bill with no flags takes the fast path straight to the writer, so no
   critic/explainer LLM calls are spent on a clean bill. A flagged bill goes to the critic.
2. Lanes (content-based, by flag type). Each flagged line is routed to the review lanes its flags
   belong to: pricing_review (price ratios / robust z), coding_edit_review (NCCI PTP / MUE),
   duplicate_review, and gfe_review for the No Surprises Act $400 threshold.
3. Priority (priority-based). Each flagged line gets a score from the most severe flag, the number
   of independent flags, the dollar impact and how often long-term memory has seen the same
   (provider, code, flag) before. The queue is sorted by that score: the explainer works through
   it top-down (it is capped, so high-impact lines get the LLM first) and the human gate pauses
   for high/critical lines.

Weights and thresholds are plain constants (overridable in params.yaml under "router").
"""

from __future__ import annotations

import math

from .config import params_section
from .schemas import PRIORITY_ORDER, LineRoute, RouteDecision

SEVERITY: dict[str, int] = {
    "DUPLICATE": 5,
    "PTP": 4,
    "MUE": 4,
    "HIGH_ALLOWED_RATIO": 3,
    "HIGH_ROBUST_Z": 2,
    "ABOVE_MAX_NEGOTIATED": 2,
    "ABOVE_CASH": 1,
}
LANES: dict[str, str] = {
    "DUPLICATE": "duplicate_review",
    "PTP": "coding_edit_review",
    "MUE": "coding_edit_review",
    "HIGH_ALLOWED_RATIO": "pricing_review",
    "HIGH_ROBUST_Z": "pricing_review",
    "ABOVE_MAX_NEGOTIATED": "pricing_review",
    "ABOVE_CASH": "pricing_review",
}
# priority_score cut points: < low_max -> low, < medium_max -> medium, < high_max -> high, else critical
DEFAULTS = {"low_max": 3.0, "medium_max": 5.0, "high_max": 7.0, "human_min_priority": "high", "human_min_dollars": 1000.0}


def _cfg() -> dict:
    return {**DEFAULTS, **params_section("router")}


def _num(v) -> float | None:
    try:
        return None if v is None else float(v)
    except (TypeError, ValueError):
        return None


def _reference(row: dict) -> float | None:
    """Best available comparison rate: sample cash price, else max negotiated, else Medicare allowed."""
    for key in ("cash", "max_negotiated", "medicare_avg_allowed"):
        val = _num(row.get(key))
        if val is not None and val > 0:
            return val
    return None


def dollar_impact(row: dict, locked: dict) -> float:
    """Dollars at stake on a line (largest single reason, so flags are not double-counted)."""
    billed = _num(row.get("billed")) or 0.0
    flags = set(row.get("flags") or [])
    impacts = [0.0]
    if flags & {"DUPLICATE", "PTP"}:
        impacts.append(billed)  # the whole duplicated / bundled line is in question
    if "MUE" in flags:
        for hit in locked.get("mue") or []:
            if hit.get("line_id") == row.get("line_id"):
                units = _num(hit.get("units")) or 0.0
                cap = _num(hit.get("mue")) or 0.0
                if units > 0:
                    impacts.append(billed * max(units - cap, 0.0) / units)
    if flags & {"HIGH_ALLOWED_RATIO", "HIGH_ROBUST_Z", "ABOVE_MAX_NEGOTIATED", "ABOVE_CASH"}:
        ref = _reference(row)
        if ref is not None:
            impacts.append(max(billed - ref, 0.0))
    return round(max(impacts), 2)


def priority_level(score: float, cfg: dict | None = None) -> str:
    cfg = cfg or _cfg()
    if score <= 0:
        return "none"
    if score < float(cfg["low_max"]):
        return "low"
    if score < float(cfg["medium_max"]):
        return "medium"
    if score < float(cfg["high_max"]):
        return "high"
    return "critical"


def _at_least(level: str, floor: str) -> bool:
    return PRIORITY_ORDER.index(level) >= PRIORITY_ORDER.index(floor)


def route(locked: dict, recall: dict | None = None) -> RouteDecision:
    cfg = _cfg()
    repeats: dict[tuple[str, str], int] = {}
    for hit in (recall or {}).get("hits") or []:
        repeats[(str(hit.get("code")), str(hit.get("flag")))] = int(hit.get("occurrences") or 0)

    queue: list[LineRoute] = []
    for row in locked.get("lines") or []:
        flags = [str(f) for f in row.get("flags") or []]
        if not flags:
            continue
        severity = max(SEVERITY.get(f, 1) for f in flags)
        impact = dollar_impact(row, locked)
        repeat = max((repeats.get((str(row.get("code")), f), 0) for f in flags), default=0)
        score = severity + 0.5 * min(len(flags) - 1, 2) + math.log10(1.0 + impact) + 0.5 * min(repeat, 3)
        queue.append(
            LineRoute(
                line_id=str(row.get("line_id")),
                code=str(row.get("code") or ""),
                flags=flags,
                lanes=sorted({LANES.get(f, "pricing_review") for f in flags}),
                severity=severity,
                dollar_impact=impact,
                repeat_hits=repeat,
                priority_score=round(score, 3),
                priority=priority_level(score, cfg),  # type: ignore[arg-type]
            )
        )
    queue.sort(key=lambda q: (-q.priority_score, q.line_id))
    lanes = sorted({lane for q in queue for lane in q.lanes} | ({"gfe_review"} if locked.get("gfe") else set()))
    bill_priority = max((q.priority for q in queue), key=PRIORITY_ORDER.index, default="none")
    if locked.get("gfe") and not _at_least(bill_priority, "medium"):
        bill_priority = "medium"
    total = round(sum(q.dollar_impact for q in queue), 2)

    reasons: list[str] = []
    if _at_least(bill_priority, str(cfg["human_min_priority"])) and bill_priority != "none":
        reasons.append(f"bill priority {bill_priority}")
    if total >= float(cfg["human_min_dollars"]):
        reasons.append(f"dollar impact {total:.2f} >= {float(cfg['human_min_dollars']):.2f}")
    if any(q.repeat_hits for q in queue):
        reasons.append("pattern seen before at this provider (long-term memory)")
    return RouteDecision(
        path="flagged" if (queue or locked.get("gfe")) else "clean",
        lanes=lanes,
        queue=queue,
        bill_priority=bill_priority,  # type: ignore[arg-type]
        dollar_impact_total=total,
        requires_human=any(not r.startswith("pattern") for r in reasons),
        reasons=reasons,
    )



# ---------------------------------------------------------------------------------------------
# LLM feature 16: LLM-assisted triage (case brief; may only RAISE priority) + round-robin assignment
# ---------------------------------------------------------------------------------------------

BRIEF_SYSTEM = (
    "You are the triage lead of a medical-bill review team. You get the router's deterministic queue "
    "(flags, lanes, priority, dollar impact, long-term-memory repeats) and the extraction self-check. "
    "Write a 2-4 sentence case brief for the human reviewer and up to 3 questions they should check. "
    "You may set priority_adjustment='raise' ONLY when the evidence shows a risk the score misses "
    "(e.g. several independent coding edits on one bill, an extraction disagreement, or a repeated "
    "pattern); otherwise 'keep'. You can never lower priority. Never say the patient was overcharged; "
    "do not compute new dollar amounts."
)


def brief_chain(structured_llm=None):
    """LCEL: ChatPromptTemplate | ChatOpenAI(gpt-4o-mini).with_structured_output(TriageBrief)."""
    from langchain_core.prompts import ChatPromptTemplate

    from .llm import structured_model
    from .schemas import TriageBrief

    prompt = ChatPromptTemplate.from_messages([("system", BRIEF_SYSTEM), ("human", "ROUTER DECISION:\n{decision}\n\nEXTRACTION CHECK:\n{checks}")])
    return prompt | (structured_llm or structured_model(TriageBrief))


def deterministic_brief(decision: RouteDecision, checks: dict | None = None) -> dict:
    top = decision.queue[:3]
    parts = [f"{len(decision.queue)} flagged line(s), bill priority {decision.bill_priority}, dollar impact {decision.dollar_impact_total:.2f}."]
    if top:
        parts.append("Top: " + "; ".join(f"{q.line_id} {q.code} {'/'.join(q.flags)} ({q.priority})" for q in top) + ".")
    if checks and checks.get("agree") is False:
        parts.append("The two extraction samples disagree; confirm the line items against the bill.")
    return {"summary": " ".join(parts), "priority_adjustment": "keep", "rationale": "", "questions_for_reviewer": [], "source": "rules"}


def _raise_one(level: str) -> str:
    i = PRIORITY_ORDER.index(level)
    return PRIORITY_ORDER[min(i + 1, len(PRIORITY_ORDER) - 1)] if level != "none" else level


def llm_triage(decision: RouteDecision, checks: dict | None = None, *, use_llm: bool = False, structured_llm=None) -> tuple[RouteDecision, dict]:
    """Attach a case brief. With the LLM it may raise the bill priority by one level (never lower it);
    the deterministic score stays the floor. The result is recorded in reasons and llm_brief."""
    import json

    from .config import FORBIDDEN_PHRASES
    from .llm import run_config, use_feature

    out = decision.model_copy(deep=True)
    brief = deterministic_brief(decision, checks)
    if decision.path == "flagged" and use_feature("triage_brief", use_llm, structured_llm):
        try:
            payload = decision.model_dump(exclude={"reasons"})
            res = brief_chain(structured_llm).invoke(
                {"decision": json.dumps(payload, default=str)[:6000], "checks": json.dumps(checks or {}, default=str)[:1500]},
                config=run_config("triage_brief"),
            )
            text = (res.summary + " " + res.rationale).lower()
            if any(p in text for p in FORBIDDEN_PHRASES) or "overcharg" in text:
                brief = {**brief, "source": "rules_fallback", "error": "forbidden_phrase"}
            else:
                brief = {**res.model_dump(), "source": "llm"}
        except Exception as exc:
            from .llm_errors import describe_llm_error

            brief = {**brief, "source": "rules_fallback", "error": describe_llm_error(exc)}
    if brief.get("priority_adjustment") == "raise" and out.bill_priority != "none":
        raised = _raise_one(out.bill_priority)
        if raised != out.bill_priority:
            out.reasons.append(f"llm triage raised priority {out.bill_priority} -> {raised}: {str(brief.get('rationale') or '')[:160]}")
            out.bill_priority = raised  # type: ignore[assignment]
            if _at_least(raised, str(_cfg()["human_min_priority"])):
                out.requires_human = True
    out_dict = out.model_dump()
    return RouteDecision.model_validate(out_dict), brief


def reviewers() -> list[str]:
    names = _cfg().get("reviewers") or ["reviewer-a", "reviewer-b"]
    return [str(n)[:64] for n in names] or ["reviewer-a"]


def assign_reviewer(decision: RouteDecision) -> str | None:
    """Round-robin assignment of escalated cases across the reviewer pool (params.yaml router.reviewers).
    The cursor is a persisted counter (store.next_counter), so assignments rotate across restarts."""
    if not decision.requires_human:
        return None
    from . import store

    pool = reviewers()
    return pool[store.next_counter("hitl_round_robin") % len(pool)]
