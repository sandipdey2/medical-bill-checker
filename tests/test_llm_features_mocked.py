"""The extra gpt-4o-mini features (LangChain) with mocked models. No network, no key.

Covers: self-consistency extraction, RAG query rewriting (HyDE + RRF), LLM triage brief (raise-only) and
round-robin assignment, HITL suggestions, payer classification + payer letter, patient summary + call
script, bill Q&A chat and agent mode (LangGraph ReAct agent with a fake tool-calling model), vision
intake (multimodal prompt), LLM synthetic bills, the comms node, the API routes and the feature flags.
"""

from __future__ import annotations

import base64

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel, GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from billcheck import comms, hitl_assist, rag, router, synth_llm, tool_agent, vision
from billcheck.agents import run_review, triage
from billcheck.extract import Bill, LineItem, extract_with_checks
from billcheck.schemas import (
    HumanSuggestion,
    PatientSummary,
    PayerProfile,
    PolicyQueries,
    RouteDecision,
    SyntheticBillSpec,
    SyntheticLine,
    TriageBrief,
)

BILL_TEXT = (
    "Hospital: Riverside Demo Hospital\n"
    "Account: DEMO-T-1\n"
    "Payer: Sample Health Plan\n"
    "Code Units Charge Description as billed\n"
    "99213 1 175.00 office visit as billed\n"
    "71045 1 1200.00 chest imaging as billed\n"
    "36415 1 25.00 blood draw as billed\n"
    "36415 1 25.00 blood draw as billed\n"
)


def _bill(*lines) -> Bill:
    return Bill(bill_id="B", hospital_name="Riverside Demo Hospital",
                lines=[LineItem(line_id=f"L{i}", code=c, units=u, charge=ch) for i, (c, u, ch) in enumerate(lines, 1)])


def _const(value):
    return RunnableLambda(lambda _x: value)


def _boom(_x):
    raise RuntimeError("mock LLM outage")


class ToolCallingFake(GenericFakeChatModel):
    """GenericFakeChatModel that accepts bind_tools, so LangGraph's ReAct agent can drive it."""

    def bind_tools(self, tools, **kwargs):  # noqa: D401
        return self


@pytest.fixture
def result():
    return run_review(BILL_TEXT, use_llm=False)


# ---- 8: self-consistency extraction ---------------------------------------------------------


def test_self_consistency_agree_and_disagree():
    a = _bill(("99213", 1, 175.0), ("71045", 1, 1200.0))
    bill, checks = extract_with_checks(BILL_TEXT, chains=(_const(a), _const(a.model_copy(deep=True))))
    assert checks["samples"] == 2 and checks["agree"] is True and bill.extract_method == "llm_self_consistent"
    b = _bill(("99213", 1, 175.0), ("71045", 2, 1200.0))
    bill, checks = extract_with_checks(BILL_TEXT, chains=(_const(a), _const(b)))
    assert checks["agree"] is False and any("71045" in d for d in checks["diffs"])
    assert checks["regex_agree"] is False  # regex sees 4 lines


def test_self_consistency_survives_one_failed_sample_and_falls_back_to_regex():
    a = _bill(("99213", 1, 175.0))
    bill, checks = extract_with_checks(BILL_TEXT, chains=(RunnableLambda(_boom), _const(a)))
    assert bill.lines and checks["diffs"] == ["one_sample_failed"]
    bill, checks = extract_with_checks(BILL_TEXT, chains=(RunnableLambda(_boom), RunnableLambda(_boom)))
    assert bill.extract_method == "regex_fallback" and len(bill.lines) == 4


def test_disagreeing_extraction_sends_bill_to_human(result):
    state = {k: result.get(k) for k in ("bill", "rule_findings", "rag_findings", "classifier_findings", "price_findings")}
    out = triage({**state, "extract_checks": {"samples": 2, "agree": False, "diffs": ["x"]}})
    assert out["routing"]["requires_human"] is True
    assert any("disagree" in r for r in out["routing"]["reasons"])


# ---- 9: query rewriting + HyDE + RRF --------------------------------------------------------


def test_query_rewrite_multi_query_rrf():
    rules = {"line_results": [{"code": "36415", "flags": ["DUPLICATE"]}], "duplicates": [{"line_id": "L2"}]}
    pq = PolicyQueries(queries=["duplicate billing same service twice", "itemized bill review"], hypothetical_passage="Bills should not list the same service twice.")
    out = rag.multi_query_retrieve(rules, k=3, structured_llm=_const(pq))
    assert out["rewrite"] == "llm" and len(out["queries"]) == 4
    assert len(out["passages"]) == 3 and all("rrf_score" in p for p in out["passages"])
    fb = rag.multi_query_retrieve(rules, k=3, structured_llm=RunnableLambda(_boom))
    assert fb["rewrite"] == "fallback" and fb["passages"]
    off = rag.multi_query_retrieve(rules, k=3)
    assert off["rewrite"] == "off" and off["queries"] == [rag.query_from_flags(rules)]


def test_rrf_prefers_documents_found_by_several_queries():
    a, b, c = ({"rule_id": x, "score": 0.1} for x in "abc")
    fused = rag.reciprocal_rank_fusion([[a, b], [c, b], [b]], k=2)
    assert fused[0]["rule_id"] == "b"


# ---- 16: LLM triage (raise-only) + round robin ---------------------------------------------


def _decision(priority="medium", requires=False):
    return RouteDecision(path="flagged", bill_priority=priority, requires_human=requires, queue=[], reasons=[])


def test_llm_triage_can_raise_but_never_lower():
    up = TriageBrief(summary="Two coding edits on one bill.", priority_adjustment="raise", rationale="several independent edits")
    d, brief = router.llm_triage(_decision("medium"), {}, structured_llm=_const(up))
    assert d.bill_priority == "high" and d.requires_human is True and brief["source"] == "llm"
    keep = TriageBrief(summary="Routine.", priority_adjustment="keep")
    d, _ = router.llm_triage(_decision("high", True), {}, structured_llm=_const(keep))
    assert d.bill_priority == "high"
    bad = TriageBrief(summary="You were overcharged.", priority_adjustment="raise")
    d, brief = router.llm_triage(_decision("medium"), {}, structured_llm=_const(bad))
    assert d.bill_priority == "medium" and brief["source"] == "rules_fallback"


def test_round_robin_assignment_rotates():
    pool = router.reviewers()
    picks = [router.assign_reviewer(_decision("high", True)) for _ in range(len(pool) * 2)]
    assert picks[: len(pool)] == pool and picks[len(pool):] == pool
    assert router.assign_reviewer(_decision("low", False)) is None


# ---- 11: HITL suggestions -------------------------------------------------------------------


def test_hitl_suggestion_filters_unknown_ids_and_has_offline_default():
    items = [{"line_id": "L2", "flags": ["HIGH_ALLOWED_RATIO"], "critic": [{"verdict": "weak_evidence"}]},
             {"line_id": "L4", "flags": ["DUPLICATE"], "critic": [{"verdict": "needs_human"}]}]
    assert hitl_assist.suggest_flags_decision(items)["suggested_dismiss_line_ids"] == ["L2"]
    mock = _const(HumanSuggestion(suggested_dismiss_line_ids=["L2", "L99"], suggested_note="L2 looks weak."))
    out = hitl_assist.suggest_flags_decision(items, structured_llm=mock)
    assert out["source"] == "llm" and out["suggested_dismiss_line_ids"] == ["L2"] and out["dropped_unknown_ids"] == 1
    note = hitl_assist.suggest_letter_note("letter", ["missing_disclaimer"], {}, structured_llm=_const(HumanSuggestion(suggested_note="Add the disclaimer.")))
    assert note["suggested_note"] == "Add the disclaimer."


def test_hitl_payload_carries_suggestion_and_reviewer():
    paused = run_review(BILL_TEXT, use_llm=False, hitl=True)
    pending = paused["pending_human"]
    assert pending["suggestion"]["source"] == "rules" and pending["assigned_reviewer"] in router.reviewers()


# ---- 10 + 13: payer letter and patient summary (comms) -------------------------------------


def test_payer_keywords_and_llm_classification():
    assert comms.keyword_payer_type("Medicare Part B") == "medicare"
    assert comms.keyword_payer_type("Aetna PPO") == "commercial"
    assert comms.keyword_payer_type("", "", gfe=500.0) == "self_pay"
    out = comms.classify_payer({"payer_name": "Sample Health Plan"}, structured_llm=_const(PayerProfile(payer_type="commercial")))
    assert out == {"payer_type": "commercial", "source": "llm", "rationale": "", "payer_name": "Sample Health Plan"}


def test_comms_llm_paths_validated(result):
    locked = result["locked"]
    good_letter = comms.template_payer_letter(locked, {"payer_type": "commercial", "payer_name": "Sample Health Plan"})
    summary = PatientSummary(headline="Two lines are worth asking about.", summary="Line L2 is well above the reference.",
                             next_steps=["Call the billing office."], call_script=["Hello.", "Please review line L2."])
    out = comms.build_comms(locked, result["bill"], result["explanations"], result["routing"],
                            summary_llm=_const(summary), letter_llm=FakeListChatModel(responses=[good_letter]),
                            payer_llm=_const(PayerProfile(payer_type="commercial")))
    assert out["patient_summary"]["source"] == "llm" and out["payer_letter"]["source"] == "llm"
    assert out["payer_letter"]["review"]["passed"] is True and out["payer"]["payer_type"] == "commercial"
    bad = summary.model_copy(update={"summary": "You were overcharged by $999.99."})
    out = comms.build_comms(locked, result["bill"], result["explanations"], result["routing"],
                            summary_llm=_const(bad), letter_llm=FakeListChatModel(responses=["Dear plan, pay up."]))
    assert out["patient_summary"]["source"] == "template_fallback"
    assert out["payer_letter"]["source"] == "template_fallback" and out["payer_letter"]["review"]["passed"] is True


def test_comms_node_runs_in_graph_offline(result):
    c = result["comms"]
    assert c["patient_summary"]["source"] == "template" and c["patient_summary"]["call_script"]
    assert c["payer_letter"]["review"]["passed"] is True


# ---- 12 + 14: bill chat and agent mode -----------------------------------------------------


def test_bill_chat_offline_and_guarded(result):
    ans = tool_agent.bill_chat(result, "Why was L2 flagged?")
    assert ans["source"] == "deterministic" and "L2" in ans["answer"]
    assert tool_agent.bill_chat(result, "What dose of metformin should I take?")["source"] == "refused"
    fake = RunnableLambda(lambda x: {"messages": [*x["messages"], AIMessage("You were overcharged.")]})
    assert tool_agent.bill_chat(result, "Is L2 ok?", agent=fake)["source"] == "deterministic_fallback"


def test_bill_chat_react_agent_calls_review_tool(result):
    model = ToolCallingFake(messages=iter([
        AIMessage("", tool_calls=[{"name": "get_review_facts", "args": {"line_id": "L2"}, "id": "c1"}]),
        AIMessage("L2 was flagged because the billed amount is far above the reference amount; ask for a review."),
    ]))
    agent = tool_agent.build_agent([tool_agent.review_tool(result)], tool_agent.CHAT_SYSTEM, model=model)
    ans = tool_agent.bill_chat(result, "Why was L2 flagged?", [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}], agent=agent)
    assert ans["source"] == "llm_agent" and ans["tools_used"] == ["get_review_facts"]


def test_agent_mode_react_with_langchain_tools_and_offline_router():
    from billcheck.tools import LANGCHAIN_TOOLS

    model = ToolCallingFake(messages=iter([
        AIMessage("", tool_calls=[{"name": "check_ncci", "args": {"codes": ["80053", "82040"]}, "id": "c1"}]),
        AIMessage("check_ncci reports a PTP pair for 80053 and 82040."),
    ]))
    agent = tool_agent.build_agent(LANGCHAIN_TOOLS, tool_agent.AGENT_SYSTEM, model=model)
    ans = tool_agent.agent_query("Is 80053 with 82040 a PTP pair?", agent=agent)
    assert ans["source"] == "llm_agent" and ans["tools_used"] == ["check_ncci"]
    off = tool_agent.agent_query("Price of 99214 and is 80053 with 82040 a PTP pair?")
    assert off["source"] == "deterministic" and "99214" in off["answer"] and "PTP" in off["answer"]


# ---- 7: vision intake -----------------------------------------------------------------------


def test_vision_prompt_is_multimodal_and_round_trips():
    seen = {}

    def fake(prompt_value):
        msgs = prompt_value.to_messages()
        seen["content"] = msgs[-1].content
        return _bill(("99213", 1, 175.0), ("71045", 1, 1200.0))

    png = b"\x89PNG\r\n\x1a\n" + b"0" * 64
    got = vision.extract_from_image(png, "image/png", structured_llm=RunnableLambda(fake))
    assert got["source"] == "vision" and len(got["bill"]["lines"]) == 2
    parts = seen["content"]
    assert any(p.get("type") == "image_url" and p["image_url"]["url"].startswith("data:image/png;base64,") for p in parts)
    from billcheck.extract import extract_regex

    assert [ln.code for ln in extract_regex(got["text"]).lines] == ["99213", "71045"]


def test_vision_offline_and_bad_input():
    assert vision.extract_from_image(b"x" * 100, "image/png")["source"] == "unavailable"
    assert vision.extract_from_image(b"x" * 100, "application/pdf")["source"] == "error"
    assert vision.review_image(b"x" * 100, "image/png")["status"] == "image_unreadable"


# ---- 15: LLM synthetic bills ----------------------------------------------------------------


def test_synth_llm_filters_codes_and_labels_with_rules():
    spec = SyntheticBillSpec(hospital_name="Demo General", lines=[SyntheticLine(code="99213", units=1, charge=175.0),
                             SyntheticLine(code="99213", units=1, charge=175.0), SyntheticLine(code="ZZZZZ", units=1, charge=5.0)],
                             planted_issue="duplicate", planted_codes=["99213"], trick="same code twice")
    rows = synth_llm.generate(1, structured_llm=_const(spec))  # issue cycle starts at high_price
    assert rows[0]["source"] == "llm" and rows[0]["n_lines"] == 2  # ZZZZZ dropped
    assert "as billed" in rows[0]["text"]  # neutral descriptions only
    dup = synth_llm.spec_to_bill(spec, "X", set(synth_llm.context()["codes"]))
    assert synth_llm.detected("duplicate", dup) is True
    summary = synth_llm.summarize(synth_llm.generate(5))
    assert summary["sources"] == {"template": 5} and 0 <= summary["planted_issue_detected_rate"] <= 1


# ---- flags + API ----------------------------------------------------------------------------


def test_feature_flags(monkeypatch):
    from billcheck import llm

    assert llm.use_feature("chat", True, model=object()) is True
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")
    assert llm.use_feature("chat", True) is True
    monkeypatch.setenv("BILLCHECK_LLM_FEATURES_OFF", "chat")
    assert llm.use_feature("chat", True) is False and llm.use_feature("agent", True) is True
    monkeypatch.setenv("BILLCHECK_LLM_FEATURES", "off")
    assert llm.use_feature("agent", True) is False


def test_api_chat_agent_and_image_routes():
    from fastapi.testclient import TestClient

    from billcheck.api import app

    client = TestClient(app)
    review = client.post("/analyze", json={"text": BILL_TEXT, "use_llm": False}).json()
    chat = client.post(f"/reviews/{review['review_id']}/chat", json={"question": "Why was L2 flagged?", "use_llm": False})
    assert chat.status_code == 200 and chat.json()["source"] == "deterministic"
    assert client.post("/reviews/nope/chat", json={"question": "hi"}).status_code == 404
    ag = client.post("/agent", json={"question": "Medicare price for 99214?", "use_llm": False}).json()
    assert ag["source"] == "deterministic" and "99214" in ag["answer"]
    img = client.post("/analyze-image", json={"image_base64": base64.b64encode(b"x" * 64).decode(), "use_llm": False})
    assert img.status_code == 422 and img.json()["status"] == "image_unreadable"
