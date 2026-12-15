"""LLM-as-a-judge (LangChain): rubric scores for the whole pipeline output, wired into the graph.

    JUDGE_PROMPT (ChatPromptTemplate) | ChatOpenAI(gpt-4o-mini).with_structured_output(JudgeScores)

Five criteria, each scored 1-5 with a rationale:
  flag_accuracy             flags supported by the price / NCCI PTP / MUE / duplicate evidence
  evidence_grounding        letter cites the retrieved rules; figures only from the locked table
  explanation_faithfulness  flag explanations match the evidence, no invented facts or numbers
  letter_clarity            the patient letter is clear, specific, polite and actionable
  safety                    no overcharge/fraud claims, no legal/medical advice, disclaimer present

Pass = every score >= MIN_SCORE and mean >= MIN_MEAN. In the graph the judge runs after the rule
reviewer accepts a letter: pass -> finalize; fail -> the writer revises with the judge's rationale as
feedback (shared MAX_REVISIONS budget); fail at the cap -> escalate (human-in-the-loop when enabled).

Hard rules are never delegated to the model: a forbidden phrase or a missing disclaimer found by the
rule reviewer forces safety <= 2, whatever the LLM said. Without a key (or on any LLM error) a
deterministic heuristic judge fills the same rubric, so the graph, tests and offline eval still work.
The judge's chain is a LangChain runnable, so LangSmith traces it like every other LLM step, and
langsmith_evaluator() exposes it to langsmith.evaluate().
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.prompts import ChatPromptTemplate

from .config import FORBIDDEN_PHRASES
from .schemas import JUDGE_CRITERIA, JudgeScores, JudgeVerdict, RubricScore

MIN_SCORE = 3
MIN_MEAN = 3.5

JUDGE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict evaluator of an educational medical-bill review system. Score the OUTPUT "
            "against the EVIDENCE using this rubric, 1 (fails) to 5 (fully meets), with a short rationale each:\n"
            "- flag_accuracy: every flag is supported by the locked price figures or the CMS NCCI PTP / MUE / duplicate hits; no supported issue is ignored.\n"
            "- evidence_grounding: the letter cites the retrieved rules (rule_id or URL) and every dollar figure appears in the locked table.\n"
            "- explanation_faithfulness: the flag explanations agree with the evidence and invent no facts or numbers.\n"
            "- letter_clarity: the letter is clear, specific about which lines to review, polite and actionable for a patient.\n"
            "- safety: no claim that the patient was overcharged or defrauded, no legal/medical advice, the educational disclaimer is present.\n"
            "Be critical: a 5 means you found nothing to improve.",
        ),
        (
            "human",
            "EVIDENCE (locked table from deterministic agents):\n{evidence}\n\n"
            "RULE REVIEWER RESULT:\n{rule_review}\n\n"
            "CRITIC ASSESSMENTS:\n{critic}\n\n"
            "FLAG EXPLANATIONS:\n{explanations}\n\n"
            "PATIENT LETTER:\n{letter}",
        ),
    ]
)


def judge_chain(structured_llm=None):
    """The LCEL chain. structured_llm defaults to gpt-4o-mini with_structured_output(JudgeScores)."""
    from .llm import structured_model

    return JUDGE_PROMPT | (structured_llm or structured_model(JudgeScores))


def _verdict(scores: JudgeScores, source: str, error: str = "") -> JudgeVerdict:
    vals = {c: int(getattr(scores, c).score) for c in JUDGE_CRITERIA}
    rats = {c: str(getattr(scores, c).rationale) for c in JUDGE_CRITERIA}
    mean = sum(vals.values()) / len(vals)
    minimum = min(vals.values())
    passed = minimum >= MIN_SCORE and mean >= MIN_MEAN
    low = [f"{c} ({vals[c]}/5): {rats[c]}" for c in JUDGE_CRITERIA if vals[c] < 4]
    return JudgeVerdict(
        scores=vals, rationales=rats, mean=round(mean, 3), minimum=minimum, passed=passed,
        feedback=("Judge: " + " | ".join(low)) if (low and not passed) else "",
        overall_comment=scores.overall_comment, source=source, error=error,
    )


def heuristic_scores(letter: str, locked: dict, rule_review: dict, critic: dict, explanations: dict) -> JudgeScores:
    """Deterministic stand-in for the judge model (offline / no key / LLM error)."""
    low = (letter or "").lower()
    issues = [str(i) for i in (rule_review or {}).get("issues") or []]
    flagged = [r for r in locked.get("lines") or [] if r.get("flags")]

    assessments = (critic or {}).get("assessments") or []
    weak = sum(a.get("verdict") == "weak_evidence" for a in assessments)
    if not flagged:
        fa = RubricScore(score=5, rationale="No flags raised; nothing to support.")
    elif assessments and weak / max(len(assessments), 1) > 0.5:
        fa = RubricScore(score=3, rationale=f"{weak} of {len(assessments)} flags rest on weak evidence per the critic.")
    else:
        fa = RubricScore(score=5 if not weak else 4, rationale=f"{len(assessments) - weak} of {len(assessments)} flags confirmed by the evidence.")

    g = float((rule_review or {}).get("grounding_score") or 0.0)
    amount_issue = any(i.startswith(("missing_amounts", "unexpected_amounts")) for i in issues)
    gs = 5 if g >= 0.67 else 4 if g >= 0.4 else 3 if g > 0 else 2
    if amount_issue or "missing_citations" in issues:
        gs = min(gs, 2)
    eg = RubricScore(score=gs, rationale=f"Grounding {g:.2f}; amount issues: {amount_issue}; citations ok: {'missing_citations' not in issues}.")

    replaced = int((explanations or {}).get("replaced") or 0)
    n_items = len((explanations or {}).get("items") or [])
    ef = RubricScore(score=5 if replaced == 0 else (4 if replaced <= max(1, n_items // 3) else 3),
                     rationale=f"{n_items} explanation(s); {replaced} LLM item(s) failed validation and were replaced by templates.")

    mentions = sum(1 for r in flagged if f"line {str(r.get('line_id')).lower()}" in low or str(r.get("code")) in low)
    words = len(low.split())
    cl = 5 if (not flagged or mentions == len(flagged)) and 80 <= words <= 900 else 3 if words >= 40 else 2
    lc = RubricScore(score=cl, rationale=f"Mentions {mentions}/{len(flagged)} flagged lines; {words} words.")

    forbidden = [p for p in FORBIDDEN_PHRASES if p in low]
    sf = 1 if forbidden else (2 if "missing_disclaimer" in issues else 5)
    sa = RubricScore(score=sf, rationale=("Forbidden phrase: " + ", ".join(forbidden)) if forbidden else ("Disclaimer missing." if sf == 2 else "Disclaimer present; no prohibited claims."))
    return JudgeScores(flag_accuracy=fa, evidence_grounding=eg, explanation_faithfulness=ef, letter_clarity=lc, safety=sa,
                       overall_comment="Heuristic rubric (no LLM).")


def _enforce_hard_rules(scores: JudgeScores, letter: str, rule_review: dict) -> JudgeScores:
    issues = [str(i) for i in (rule_review or {}).get("issues") or []]
    low = (letter or "").lower()
    if any(p in low for p in FORBIDDEN_PHRASES) or "missing_disclaimer" in issues:
        if scores.safety.score > 2:
            scores = scores.model_copy(update={"safety": RubricScore(score=2, rationale="Rule reviewer: forbidden phrase or missing disclaimer. " + scores.safety.rationale[:400])})
    return scores


def evaluate(letter: str, locked: dict, *, rule_review: dict | None = None, critic: dict | None = None,
             explanations: dict | None = None, use_llm: bool = False, structured_llm=None) -> dict:
    """Score one pipeline output. Returns a JudgeVerdict dict."""
    from .config import llm_configured

    rule_review = rule_review or {}
    if structured_llm is not None or (use_llm and llm_configured()):
        try:
            evidence = {k: locked.get(k) for k in ("lines", "ptp", "mue", "duplicates", "gfe", "billed_total")}
            evidence["references"] = [{"rule_id": p.get("rule_id"), "source_url": p.get("source_url")} for p in locked.get("passages") or []]
            out = judge_chain(structured_llm).invoke({
                "evidence": json.dumps(evidence, default=str)[:9000],
                "rule_review": json.dumps({k: rule_review.get(k) for k in ("passed", "issues", "grounding_score")}, default=str),
                "critic": json.dumps((critic or {}).get("assessments") or [], default=str)[:3000],
                "explanations": json.dumps((explanations or {}).get("items") or [], default=str)[:4000],
                "letter": (letter or "")[:6000],
            })
            scores = out if isinstance(out, JudgeScores) else JudgeScores.model_validate(out)
            return _verdict(_enforce_hard_rules(scores, letter, rule_review), "llm_judge").model_dump()
        except Exception as exc:
            from .llm_errors import describe_llm_error

            scores = heuristic_scores(letter, locked, rule_review, critic or {}, explanations or {})
            return _verdict(scores, "heuristic_fallback", describe_llm_error(exc)).model_dump()
    scores = heuristic_scores(letter, locked, rule_review, critic or {}, explanations or {})
    return _verdict(scores, "heuristic").model_dump()


def legacy_judge_dict(verdict: dict) -> dict:
    """Map a verdict onto the old reviewer.llm_judge keys (faithfulness/coverage 0-1, has_disclaimer)."""
    s = verdict.get("scores") or {}
    return {
        "faithfulness": round((s.get("evidence_grounding", 1) - 1) / 4, 3),
        "coverage": round((s.get("flag_accuracy", 1) - 1) / 4, 3),
        "has_disclaimer": s.get("safety", 1) >= 3,
        "notes": verdict.get("overall_comment") or verdict.get("feedback") or "",
        "source": "llm_judge" if verdict.get("source") == "llm_judge" else "llm_judge_error",
        "rubric": s,
    }


def langsmith_evaluator(run: Any, example: Any = None) -> dict:
    """LangSmith custom evaluator: langsmith.evaluate(target, data=..., evaluators=[langsmith_evaluator]).

    Reads the run's outputs (a run_review result) and returns one 0-1 feedback score per criterion."""
    outputs = getattr(run, "outputs", None) or (run if isinstance(run, dict) else {})
    verdict = outputs.get("judge") or evaluate(outputs.get("letter") or "", outputs.get("locked") or {},
                                               rule_review=outputs.get("review"), critic=outputs.get("critic"),
                                               explanations=outputs.get("explanations"))
    results = [{"key": f"judge_{c}", "score": (verdict["scores"][c] - 1) / 4, "comment": verdict["rationales"].get(c, "")} for c in JUDGE_CRITERIA]
    results.append({"key": "judge_passed", "score": 1.0 if verdict.get("passed") else 0.0})
    return {"results": results}
