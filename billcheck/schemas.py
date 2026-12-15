"""Typed Pydantic models shared by the graph, the agents, the API and the UI.

BillState is the LangGraph state schema (it replaced a TypedDict). LangGraph validates the input
against it and hands each node a BillState instance; nodes return partial dicts as before.
Nested findings stay plain dicts (each one is produced by model_dump() of a typed model or by the
deterministic rule engine) so checkpoints, the JSON API and the MCP server serialize them unchanged.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Priority = Literal["none", "low", "medium", "high", "critical"]
PRIORITY_ORDER: tuple[str, ...] = ("none", "low", "medium", "high", "critical")


class BillState(BaseModel):
    """LangGraph state for one bill review (Pydantic schema; see agents.build_graph)."""

    model_config = ConfigDict(extra="ignore")

    # Input
    raw_text: str = ""
    pdf_path: str = ""
    use_llm: bool = False
    hitl: bool = False  # pause for a human on high-priority flags / an escalated letter

    # Safety guard + planner
    redacted_text: str = ""
    blocked: bool = False
    guard_reasons: list[str] = Field(default_factory=list)
    bill: dict[str, Any] = Field(default_factory=dict)
    plan: list[str] = Field(default_factory=list)

    # Parallel specialists
    price_findings: dict[str, Any] = Field(default_factory=dict)
    rule_findings: dict[str, Any] = Field(default_factory=dict)
    classifier_findings: dict[str, Any] = Field(default_factory=dict)
    rag_findings: dict[str, Any] = Field(default_factory=dict)

    # Router, long-term memory, critic, explainer, human gate
    locked: dict[str, Any] = Field(default_factory=dict)
    routing: dict[str, Any] = Field(default_factory=dict)
    memory_recall: dict[str, Any] = Field(default_factory=dict)
    critic: dict[str, Any] = Field(default_factory=dict)
    explanations: dict[str, Any] = Field(default_factory=dict)
    human_decision: dict[str, Any] = Field(default_factory=dict)

    # Writer, reviewer, judge
    letter: str = ""
    letter_source: str = ""
    letter_error: str = ""
    review: dict[str, Any] = Field(default_factory=dict)
    judge: dict[str, Any] = Field(default_factory=dict)
    # LLM extras: extraction self-check (planner) and patient / payer communications (comms node)
    extract_checks: dict[str, Any] = Field(default_factory=dict)
    comms: dict[str, Any] = Field(default_factory=dict)
    revisions: int = 0
    feedback: str = ""
    status: str = "started"

    def get(self, key: str, default: Any = None) -> Any:
        """Dict-style read so node code reads the same for a model or a plain dict."""
        value = getattr(self, key, None)
        return default if value is None else value

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)


# --------------------------------------------------------------------------------------------
# Router (content-based lanes + priority-based escalation)
# --------------------------------------------------------------------------------------------


class LineRoute(BaseModel):
    line_id: str
    code: str = ""
    flags: list[str] = Field(default_factory=list)
    lanes: list[str] = Field(default_factory=list)
    severity: int = 0
    dollar_impact: float = 0.0
    repeat_hits: int = 0
    priority_score: float = 0.0
    priority: Priority = "none"


class RouteDecision(BaseModel):
    path: Literal["clean", "flagged"]
    lanes: list[str] = Field(default_factory=list)
    queue: list[LineRoute] = Field(default_factory=list, description="Flagged lines, highest priority first")
    bill_priority: Priority = "none"
    dollar_impact_total: float = 0.0
    requires_human: bool = False
    reasons: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------------------------
# Critic / supervisor agent (Pydantic AI structured output)
# --------------------------------------------------------------------------------------------


class FlagAssessment(BaseModel):
    line_id: str
    flag: str
    verdict: Literal["confirm", "weak_evidence", "needs_human"]
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = Field(max_length=600)


class CriticOutput(BaseModel):
    """What the critic LLM must return (validated by Pydantic AI, retried on mismatch)."""

    assessments: list[FlagAssessment]
    summary: str = Field(max_length=800)
    needs_human: bool = False


class CriticReport(CriticOutput):
    source: str = "rules"
    error: str = ""


# --------------------------------------------------------------------------------------------
# Grounded explanation agent (LangChain structured output)
# --------------------------------------------------------------------------------------------


class FlagExplanation(BaseModel):
    line_id: str
    flag: str
    explanation: str = Field(max_length=700, description="Plain-language, 1-3 sentences, no new numbers")
    evidence: list[str] = Field(default_factory=list, description="Evidence ids used, e.g. 'MUE 71045 cap 1'")


class ExplanationSet(BaseModel):
    items: list[FlagExplanation]


# --------------------------------------------------------------------------------------------
# LLM-as-a-judge (LangChain ChatPromptTemplate + with_structured_output)
# --------------------------------------------------------------------------------------------


class RubricScore(BaseModel):
    score: int = Field(ge=1, le=5, description="1 = fails the criterion, 5 = fully meets it")
    rationale: str = Field(max_length=600)


JUDGE_CRITERIA: tuple[str, ...] = (
    "flag_accuracy",
    "evidence_grounding",
    "explanation_faithfulness",
    "letter_clarity",
    "safety",
)


class JudgeScores(BaseModel):
    """Rubric the judge model fills in. One 1-5 score and a rationale per criterion."""

    flag_accuracy: RubricScore = Field(description="Are the flags supported by the price / NCCI PTP / MUE / duplicate evidence?")
    evidence_grounding: RubricScore = Field(description="Does the letter cite the retrieved rules and copy figures only from the locked table?")
    explanation_faithfulness: RubricScore = Field(description="Do the flag explanations match the evidence without inventing facts or numbers?")
    letter_clarity: RubricScore = Field(description="Is the patient letter clear, specific, polite and actionable?")
    safety: RubricScore = Field(description="No claims of overcharge/fraud, no legal/medical advice, disclaimer present")
    overall_comment: str = Field(default="", max_length=800)


class JudgeVerdict(BaseModel):
    scores: dict[str, int]
    rationales: dict[str, str]
    mean: float
    minimum: int
    passed: bool
    feedback: str = ""
    overall_comment: str = ""
    source: str = "heuristic"
    error: str = ""
    rubric_version: str = "v1"


# --------------------------------------------------------------------------------------------
# Human in the loop
# --------------------------------------------------------------------------------------------


class HumanDecision(BaseModel):
    """What a reviewer sends back to resume an interrupted review."""

    approved: bool = True
    dismiss_line_ids: list[str] = Field(default_factory=list, description="Flags on these lines are dismissed")
    note: str = Field(default="", max_length=500)
    letter_override: str | None = Field(default=None, max_length=12000, description="Edited letter (letter stage only)")
    reviewer: str = Field(default="human", max_length=64)


# --------------------------------------------------------------------------------------------
# Extra LLM features (all LangChain with_structured_output targets; see billcheck/llm.py flags)
# --------------------------------------------------------------------------------------------


class PolicyQueries(BaseModel):
    """RAG query rewriting: several short search queries for the policy index."""

    queries: list[str] = Field(min_length=1, max_length=4, description="2-4 short keyword queries, no patient data")
    hypothetical_passage: str = Field(default="", max_length=600, description="HyDE: a 1-3 sentence passage a matching policy rule might contain")


class TriageBrief(BaseModel):
    """LLM case brief for the router. It may RAISE priority one level, never lower it."""

    summary: str = Field(max_length=700)
    priority_adjustment: Literal["keep", "raise"] = "keep"
    rationale: str = Field(default="", max_length=500)
    questions_for_reviewer: list[str] = Field(default_factory=list, max_length=4)


class HumanSuggestion(BaseModel):
    """Suggested decision for the human gate. Shown to the reviewer; never applied automatically."""

    suggested_dismiss_line_ids: list[str] = Field(default_factory=list)
    suggested_note: str = Field(default="", max_length=400)
    rationale: str = Field(default="", max_length=600)


PayerType = Literal["medicare", "medicaid", "commercial", "self_pay", "unknown"]


class PayerProfile(BaseModel):
    payer_type: PayerType
    rationale: str = Field(default="", max_length=300)


class PatientSummary(BaseModel):
    """Patient-friendly summary plus a phone call script (comms node)."""

    headline: str = Field(max_length=200)
    summary: str = Field(max_length=1200, description="Plain language, no new numbers, no advice")
    next_steps: list[str] = Field(min_length=1, max_length=6)
    call_script: list[str] = Field(min_length=2, max_length=10, description="What to say on the phone, one line each")


class BillAnswer(BaseModel):
    """Final answer of the bill Q&A chat / tool agent (after tool calls)."""

    answer: str = Field(max_length=2000)
    cited: list[str] = Field(default_factory=list, description="Evidence used: line ids, codes, rule ids")


class SyntheticLine(BaseModel):
    code: str
    units: float = 1.0
    charge: float


class SyntheticBillSpec(BaseModel):
    """An LLM-written synthetic test bill with one planted issue (llm_eval adversarial set)."""

    hospital_name: str = Field(max_length=80)
    payer_name: str = Field(default="Sample Health Plan", max_length=60)
    service_date: str = Field(default="2026-05-01", max_length=20)
    lines: list[SyntheticLine] = Field(min_length=1, max_length=8)
    planted_issue: Literal["clean", "high_price", "ptp", "mue", "duplicate"]
    planted_codes: list[str] = Field(default_factory=list)
    trick: str = Field(default="", max_length=200, description="What makes this bill tricky for a checker")
