"""Critic / supervisor agent (Pydantic AI). Reviews the specialists' findings before any letter is written.

The pricing, rules, classifier and rag agents each produce evidence independently. The critic reads
all of it together (plus long-term memory) and, for every (line, flag) pair, says whether the evidence
supports the flag ("confirm"), is thin ("weak_evidence", e.g. the classifier disagrees with a price
flag or the reference rate is a sample) or should be looked at by a person ("needs_human", e.g. a
possible duplicate that may be a legitimate repeat service).

* LLM path: a pydantic_ai.Agent on gpt-4o-mini (OpenAI-compatible base URL) with output_type=CriticOutput.
  An output validator rejects line ids / flags that are not in the locked table and asks the model
  to retry (ModelRetry), so the critic can never invent a finding. Pairs the model skips are filled
  from the deterministic critic.
* Fallback: the deterministic critic below (no key, use_llm off, or any LLM error).

The critic cannot add, remove or change flags or numbers; it only grades them. Its needs_human
verdicts feed the human-in-the-loop gate.
"""

from __future__ import annotations

import json
from typing import Any

from .schemas import CriticOutput, CriticReport, FlagAssessment

SYSTEM_PROMPT = (
    "You are the supervising critic in a multi-agent medical bill review. Deterministic agents have "
    "already flagged bill lines using CMS Medicare reference rates, CMS NCCI procedure-to-procedure (PTP) "
    "edits, medically unlikely edit (MUE) unit caps, duplicate detection and a logistic-regression "
    "classifier. For EVERY (line_id, flag) pair in PAIRS return one assessment: verdict 'confirm' when the "
    "evidence clearly supports the flag, 'weak_evidence' when it is thin or contradicted (for example the "
    "classifier probability is low for a price flag, or the only reference is a sample rate), or "
    "'needs_human' when a person should decide (for example a duplicate that may be a legitimate repeat "
    "service). Give a confidence between 0 and 1 and a one or two sentence rationale that cites the "
    "evidence. Use only line ids and flags from PAIRS. Do not add flags, change numbers, give legal or "
    "medical advice, or say the patient was overcharged. Set needs_human true if any pair needs a human."
)


def flag_pairs(locked: dict) -> list[tuple[str, str]]:
    return [(str(r.get("line_id")), str(f)) for r in locked.get("lines") or [] for f in r.get("flags") or []]


def _evidence(locked: dict, routing: dict, recall: dict) -> dict[str, Any]:
    keep = ("line_id", "code", "units", "billed", "flags", "cash", "max_negotiated", "medicare_avg_allowed",
            "medicare_avg_submitted", "year", "geography", "robust_z", "flag_probability")
    return {
        "lines": [{k: r.get(k) for k in keep} for r in locked.get("lines") or [] if r.get("flags")],
        "ptp": locked.get("ptp") or [],
        "mue": locked.get("mue") or [],
        "duplicates": locked.get("duplicates") or [],
        "gfe": locked.get("gfe"),
        "priority_queue": [{k: q.get(k) for k in ("line_id", "priority", "dollar_impact", "repeat_hits")} for q in routing.get("queue") or []],
        "long_term_memory": (recall or {}).get("hits") or [],
        "references": [p.get("rule_id") for p in locked.get("passages") or []],
    }


def _num(v):
    try:
        return None if v is None else float(v)
    except (TypeError, ValueError):
        return None


def deterministic_assessment(row: dict, flag: str, repeat_hits: int = 0) -> FlagAssessment:
    prob = _num(row.get("flag_probability"))
    z = _num(row.get("robust_z"))
    lid = str(row.get("line_id"))
    if flag in ("PTP", "MUE"):
        return FlagAssessment(line_id=lid, flag=flag, verdict="confirm", confidence=0.9,
                              rationale=f"Official CMS practitioner NCCI {flag} edit matched on code numbers.")
    if flag == "DUPLICATE":
        return FlagAssessment(line_id=lid, flag=flag, verdict="needs_human", confidence=0.7,
                              rationale="Identical code, units and charge appear twice; a person should confirm it is not a legitimate repeat service.")
    if flag == "HIGH_ALLOWED_RATIO":
        if row.get("medicare_avg_allowed") is None:
            return FlagAssessment(line_id=lid, flag=flag, verdict="weak_evidence", confidence=0.4, rationale="No Medicare allowed amount on the locked row.")
        conf = 0.85 if (z is not None and z >= 3) else 0.7
        if prob is not None and prob < 0.2:
            return FlagAssessment(line_id=lid, flag=flag, verdict="weak_evidence", confidence=0.5,
                                  rationale=f"Billed-to-allowed ratio is high but the classifier gives P(flag)={prob:.2f}.")
        return FlagAssessment(line_id=lid, flag=flag, verdict="confirm", confidence=conf,
                              rationale="Billed amount is at least the ratio threshold above the CMS Medicare allowed amount" + (" and the robust z agrees." if conf > 0.8 else "."))
    if flag == "HIGH_ROBUST_Z":
        if prob is not None and prob < 0.2:
            return FlagAssessment(line_id=lid, flag=flag, verdict="weak_evidence", confidence=0.5,
                                  rationale=f"Robust z is high but the classifier gives P(flag)={prob:.2f}.")
        return FlagAssessment(line_id=lid, flag=flag, verdict="confirm", confidence=0.75, rationale="Charge is an outlier versus the CMS submitted-charge distribution (robust z).")
    # ABOVE_CASH / ABOVE_MAX_NEGOTIATED: illustrative sample rate table only
    return FlagAssessment(line_id=lid, flag=flag, verdict="weak_evidence" if repeat_hits == 0 else "confirm", confidence=0.55 if repeat_hits == 0 else 0.7,
                          rationale="Compared with an illustrative sample rate, not the provider's own published rate." + (" Seen before at this provider." if repeat_hits else ""))


def deterministic_critique(locked: dict, routing: dict | None = None, recall: dict | None = None) -> CriticReport:
    routing = routing or {}
    repeats = {q.get("line_id"): int(q.get("repeat_hits") or 0) for q in routing.get("queue") or []}
    rows = {str(r.get("line_id")): r for r in locked.get("lines") or []}
    out = [deterministic_assessment(rows[lid], flag, repeats.get(lid, 0)) for lid, flag in flag_pairs(locked)]
    needs = any(a.verdict == "needs_human" for a in out) or routing.get("bill_priority") == "critical"
    n_conf = sum(a.verdict == "confirm" for a in out)
    return CriticReport(
        assessments=out,
        summary=f"{n_conf} of {len(out)} flag(s) confirmed by the evidence; {len(out) - n_conf} weak or need a person.",
        needs_human=needs,
        source="rules",
    )


def build_agent(model=None):
    """The Pydantic AI critic agent. Pass a test model (pydantic_ai.models.test.TestModel) in tests."""
    from pydantic_ai import Agent, ModelRetry, RunContext

    from .llm import pydantic_ai_model

    agent = Agent(
        model if model is not None else pydantic_ai_model(),
        output_type=CriticOutput,
        system_prompt=SYSTEM_PROMPT,
        deps_type=dict,
        retries=2,
        name="billcheck-critic",
        model_settings={"temperature": 0.0},
    )

    @agent.output_validator
    def _only_known_pairs(ctx: RunContext[dict], output: CriticOutput) -> CriticOutput:
        allowed = set(map(tuple, ctx.deps["pairs"]))
        bad = [(a.line_id, a.flag) for a in output.assessments if (a.line_id, a.flag) not in allowed]
        if bad:
            raise ModelRetry(f"These (line_id, flag) pairs are not in PAIRS: {bad}. Use only pairs from PAIRS.")
        return output

    return agent


def critique(locked: dict, routing: dict | None = None, recall: dict | None = None, *, use_llm: bool = False, model=None) -> dict:
    """Return a CriticReport dict. LLM (Pydantic AI) when enabled, deterministic otherwise or on error."""
    from .config import llm_configured

    base = deterministic_critique(locked, routing, recall)
    pairs = flag_pairs(locked)
    if not pairs or not (model is not None or (use_llm and llm_configured())):
        return base.model_dump()
    try:
        from .llm import run_agent_sync

        prompt = "PAIRS:\n" + json.dumps(pairs) + "\n\nEVIDENCE:\n" + json.dumps(_evidence(locked, routing or {}, recall or {}), default=str)[:12000]
        result = run_agent_sync(build_agent(model), prompt, deps={"pairs": pairs})
        out: CriticOutput = result.output
        got = {(a.line_id, a.flag): a for a in out.assessments}
        merged = [got.get(pair) or b for pair, b in zip(pairs, base.assessments)]
        report = CriticReport(
            assessments=merged,
            summary=out.summary,
            needs_human=bool(out.needs_human or any(a.verdict == "needs_human" for a in merged) or (routing or {}).get("bill_priority") == "critical"),
            source="pydantic_ai",
        )
        return report.model_dump()
    except Exception as exc:
        from .llm_errors import describe_llm_error

        return {**base.model_dump(), "source": "rules_fallback", "error": describe_llm_error(exc)}
