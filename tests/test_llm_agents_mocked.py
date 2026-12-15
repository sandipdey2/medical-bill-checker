"""LLM parts with mocked models: Pydantic AI critic, LangChain explainer / judge / extraction / writer,
LangChain tools + retriever, and the judge wired into the graph. No network, no key needed."""

from __future__ import annotations

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.runnables import RunnableLambda

from billcheck import critic as critic_mod
from billcheck import explainer as explainer_mod
from billcheck import judge as judge_mod
from billcheck.agents import run_review
from billcheck.config import DISCLAIMER
from billcheck.schemas import ExplanationSet, FlagExplanation, JudgeScores, RubricScore

LOCKED = {
    "hospital_name": "Riverside Demo Hospital",
    "billed_total": 1225.0,
    "lines": [
        {"line_id": "L1", "code": "71045", "units": 1, "billed": 1200.0, "flags": ["HIGH_ALLOWED_RATIO"],
         "medicare_avg_allowed": 8.32, "robust_z": 5.0, "flag_probability": 0.9, "year": 2024, "geography": "National"},
        {"line_id": "L2", "code": "36415", "units": 1, "billed": 25.0, "flags": ["DUPLICATE"]},
    ],
    "ptp": [], "mue": [], "duplicates": [{"line_id": "L2", "code": "36415", "other_line_id": "L0"}],
    "passages": [{"rule_id": "MUE-OVERVIEW", "source_url": "https://www.cms.gov/x"}],
}


def _scores(n: int, safety: int | None = None) -> JudgeScores:
    r = lambda s: RubricScore(score=s, rationale=f"score {s}")  # noqa: E731
    return JudgeScores(flag_accuracy=r(n), evidence_grounding=r(n), explanation_faithfulness=r(n),
                       letter_clarity=r(n), safety=r(safety or n), overall_comment="mock")


# ---- Pydantic AI critic --------------------------------------------------------------------


def test_critic_pydantic_ai_structured_output():
    from pydantic_ai.models.test import TestModel

    model = TestModel(custom_output_args={
        "assessments": [
            {"line_id": "L1", "flag": "HIGH_ALLOWED_RATIO", "verdict": "confirm", "confidence": 0.95, "rationale": "ratio 144x"},
        ],
        "summary": "one confirmed",
        "needs_human": False,
    })
    out = critic_mod.critique(LOCKED, {"queue": []}, {}, model=model)
    assert out["source"] == "pydantic_ai"
    by = {(a["line_id"], a["flag"]): a for a in out["assessments"]}
    assert by[("L1", "HIGH_ALLOWED_RATIO")]["confidence"] == 0.95
    # the pair the model skipped is filled from the deterministic critic
    assert by[("L2", "DUPLICATE")]["verdict"] == "needs_human"
    assert out["needs_human"] is True


def test_critic_rejects_invented_pairs_and_falls_back():
    from pydantic_ai.models.test import TestModel

    model = TestModel(custom_output_args={
        "assessments": [{"line_id": "L99", "flag": "MADE_UP", "verdict": "confirm", "confidence": 1.0, "rationale": "x"}],
        "summary": "bad", "needs_human": False,
    })
    out = critic_mod.critique(LOCKED, {}, {}, model=model)
    assert out["source"] == "rules_fallback" and out["error"]
    assert {(a["line_id"], a["flag"]) for a in out["assessments"]} == {("L1", "HIGH_ALLOWED_RATIO"), ("L2", "DUPLICATE")}


def test_deterministic_critic_uses_classifier_disagreement():
    row = {**LOCKED["lines"][0], "flag_probability": 0.05}
    a = critic_mod.deterministic_assessment(row, "HIGH_ALLOWED_RATIO")
    assert a.verdict == "weak_evidence"


# ---- LangChain explainer (tools + structured output + validation) --------------------------


def test_explainer_keeps_valid_and_replaces_unsafe_items():
    fake = RunnableLambda(lambda _prompt: ExplanationSet(items=[
        FlagExplanation(line_id="L1", flag="HIGH_ALLOWED_RATIO", explanation="Billed $1200.00 vs Medicare allowed $8.32; ask why.", evidence=["CMS"]),
        FlagExplanation(line_id="L2", flag="DUPLICATE", explanation="You were overcharged $999.99 here.", evidence=[]),
    ]))
    out = explainer_mod.explain(LOCKED, {"queue": [{"line_id": "L1"}, {"line_id": "L2"}]}, structured_llm=fake)
    assert out["source"] == "llm" and out["replaced"] == 1
    items = {(i["line_id"], i["flag"]): i["explanation"] for i in out["items"]}
    assert "$8.32" in items[("L1", "HIGH_ALLOWED_RATIO")]
    assert "overcharged" not in items[("L2", "DUPLICATE")]


def test_explainer_template_mode_and_tool_evidence():
    out = explainer_mod.explain(LOCKED, {}, use_llm=False)
    assert out["source"] == "template" and len(out["items"]) == 2
    ev = explainer_mod.gather_evidence(LOCKED, [("L1", "HIGH_ALLOWED_RATIO")])
    assert ev["lines"][0]["cms_rate_tool"] is not None and ev["policy"]


# ---- LangChain LLM-as-a-judge ----------------------------------------------------------------


def test_judge_chain_prompt_and_structured_verdict():
    seen = {}

    def fake(prompt_value):
        seen["text"] = prompt_value.to_string()
        return _scores(5)

    v = judge_mod.evaluate("Line L1 ... " + DISCLAIMER, LOCKED, rule_review={"issues": []}, structured_llm=RunnableLambda(fake))
    assert v["source"] == "llm_judge" and v["passed"] and v["mean"] == 5.0
    assert "flag_accuracy" in seen["text"] and "PATIENT LETTER" in seen["text"] and "71045" in seen["text"]


def test_judge_hard_rule_overrides_llm_safety_score():
    v = judge_mod.evaluate("You were overcharged.", LOCKED, rule_review={"issues": ["forbidden_phrase:you were overcharged"]},
                           structured_llm=RunnableLambda(lambda _p: _scores(5)))
    assert v["scores"]["safety"] <= 2 and v["passed"] is False and v["feedback"]


def test_judge_falls_back_to_heuristic_on_llm_error():
    def boom(_p):
        raise RuntimeError("proxy down")

    v = judge_mod.evaluate("letter", LOCKED, structured_llm=RunnableLambda(boom))
    assert v["source"] == "heuristic_fallback" and "RuntimeError" in v["error"]


def test_langsmith_evaluator_shape():
    res = judge_mod.langsmith_evaluator({"letter": "x", "locked": LOCKED, "judge": judge_mod.evaluate("x", LOCKED)})
    keys = {r["key"] for r in res["results"]}
    assert "judge_safety" in keys and "judge_passed" in keys
    assert all(0.0 <= r["score"] <= 1.0 for r in res["results"])


def test_low_judge_score_triggers_revise_then_escalation(sample_bill_text, monkeypatch):
    calls = {"n": 0}

    def low_judge(*args, **kwargs):
        calls["n"] += 1
        return judge_mod._verdict(_scores(2), "llm_judge").model_dump()

    monkeypatch.setattr(judge_mod, "evaluate", low_judge)
    result = run_review(text=sample_bill_text, use_llm=False)
    assert calls["n"] == 3  # first draft + 2 revisions (MAX_REVISIONS=2)
    assert result["revisions"] == 2
    assert result["status"] == "human_review"  # escalated; HITL off so it is only marked
    assert result["judge"]["passed"] is False


def test_judge_pass_accepts(sample_bill_text):
    result = run_review(text=sample_bill_text, use_llm=False)
    assert result["judge"]["source"] == "heuristic" and result["judge"]["passed"]
    assert result["status"] == "accepted"


# ---- LangChain components ----------------------------------------------------------------------


def test_extraction_chain_with_structured_output():
    from billcheck.extract import Bill, LineItem, extraction_chain

    fake = RunnableLambda(lambda pv: Bill(hospital_name="H", lines=[LineItem(line_id="L1", code="99213", units=1, charge=10.0)]))
    bill = extraction_chain(fake).invoke({"text": "99213 1 10.00"})
    assert isinstance(bill, Bill) and bill.lines[0].code == "99213"


def test_letter_chain_is_lcel():
    from billcheck.writer import letter_chain

    out = letter_chain(FakeListChatModel(responses=["Dear provider"])).invoke({"writer_prompt": "x {not_a_variable}"})
    assert out == "Dear provider"


def test_langchain_tools_and_retriever():
    from billcheck.rag import documents_to_passages, policy_retriever, retrieve
    from billcheck.tools import LANGCHAIN_TOOLS

    assert [t.name for t in LANGCHAIN_TOOLS] == ["lookup_price", "check_ncci", "search_policy"]
    assert documents_to_passages(policy_retriever(k=3).invoke("MUE units")) == retrieve("MUE units", k=3)
    ncci = LANGCHAIN_TOOLS[1].invoke({"codes": ["80053", "82947"]})
    assert isinstance(ncci["ptp"], list)


@pytest.mark.parametrize("flag", ["PTP", "MUE", "HIGH_ROBUST_Z", "ABOVE_CASH"])
def test_template_explanations_have_no_new_amounts(flag):
    row = {"line_id": "L1", "code": "80053", "billed": 90.0, "units": 3, "flags": [flag], "cash": 50.0}
    locked = {"lines": [row], "ptp": [{"line_id": "L1", "column_one": "80053", "column_two": "82947"}],
              "mue": [{"line_id": "L1", "units": 3, "mue": 1}]}
    e = explainer_mod.template_explanation(row, flag, locked)
    assert explainer_mod.validate(e, {("L1", flag)}, locked) == ""
