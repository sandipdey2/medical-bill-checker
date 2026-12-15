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
