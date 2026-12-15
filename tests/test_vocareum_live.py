import os

import pytest

from billcheck.extract import extract_bill


@pytest.fixture(scope="module")
def live_llm():
    """Skip without a key; fail fast, with the real reason, if the key/endpoint is rejected.

    The pipeline deliberately falls back to regex extraction and the template letter when the
    LLM call fails, so a bad key, wrong OPENAI_BASE_URL or network block used to surface only
    as a confusing letter_source == 'template_fallback' assertion. Check the endpoint once.
    """
    if not os.environ.get("OPENAI_API_KEY"):
        pytest.skip("OPENAI_API_KEY not set")
    from langchain_openai import ChatOpenAI

    from billcheck.config import model_name, openai_api_key, openai_base_url
    from billcheck.llm_errors import describe_llm_error

    problem = ""
    try:
        ChatOpenAI(
            model=model_name(), temperature=0, max_tokens=5,
            api_key=openai_api_key(), base_url=openai_base_url(),
        ).invoke("Reply with OK.")
    except Exception as exc:  # pragma: no cover - only on a broken live setup
        problem = describe_llm_error(exc).rstrip(".")
    if problem:  # pragma: no cover
        pytest.fail(
            f"gpt-4o-mini call to {openai_base_url() or 'api.openai.com'} failed: {problem}. "
            "Check OPENAI_API_KEY and OPENAI_BASE_URL.",
            pytrace=False,
        )


@pytest.mark.vocareum
def test_live_llm_extract(live_llm):
    text = (
        "Hospital: Riverside Demo Hospital\n"
        "Account: DEMO-LIVE-1\n"
        "Service date: 2026-03-15\n"
        "99213 1 175.00 office visit as billed\n"
        "J1100 2 20.00 dexamethasone injection as billed\n"
    )
    bill = extract_bill(text=text, use_llm=True)
    assert bill.extract_method == "llm", bill.extract_error
    assert bill.lines
    codes = {ln.code for ln in bill.lines}
    assert "99213" in codes or "J1100" in codes


@pytest.mark.vocareum
def test_live_sample_llm_letter_approved_within_revision_cap(live_llm):
    from billcheck.agents import run_review
    from billcheck.config import MAX_REVISIONS
    from billcheck.sample import SAMPLE_BILL_TEXT

    result = run_review(text=SAMPLE_BILL_TEXT, use_llm=True)
    bill = result.get("bill") or {}
    assert result.get("blocked") is not True
    assert str(bill.get("extract_method")).startswith("llm"), bill.get("extract_error")  # llm_self_consistent
    assert len(bill.get("lines") or []) == 4
    assert result.get("letter_source") == "llm", result.get("letter_error") or result.get("review")
    assert result.get("status") == "accepted"
    assert int(result.get("revisions") or 0) <= MAX_REVISIONS
    review = result.get("review") or {}
    assert review.get("passed"), review.get("issues")



@pytest.mark.vocareum
def test_live_multi_agent_llm_pipeline(live_llm, sample_bill_text):
    """Critic (Pydantic AI), explainer and judge (LangChain structured output) all run on gpt-4o-mini."""
    from billcheck.agents import run_review

    result = run_review(text=sample_bill_text, use_llm=True)
    assert result["critic"]["source"] == "pydantic_ai", result["critic"].get("error")
    assert result["explanations"]["source"] == "llm", result["explanations"].get("error")
    assert result["judge"]["source"] == "llm_judge", result["judge"].get("error")
    assert set(result["judge"]["scores"]) == {"flag_accuracy", "evidence_grounding", "explanation_faithfulness", "letter_clarity", "safety"}
    assert result["status"] in ("accepted", "human_review")


@pytest.mark.vocareum
def test_live_llm_feature_suite(live_llm, sample_bill_text):
    """Self-consistency, query rewrite, triage brief, comms (payer letter + summary), chat and agent mode on gpt-4o-mini."""
    from billcheck.agents import run_review
    from billcheck.tool_agent import agent_query, bill_chat

    result = run_review(text=sample_bill_text, use_llm=True)
    assert result["extract_checks"]["samples"] == 2
    assert result["rag_findings"]["rewrite"] == "llm", result["rag_findings"].get("error")
    assert result["routing"]["llm_brief"]["source"] == "llm", result["routing"]["llm_brief"].get("error")
    comms = result["comms"]
    assert comms["patient_summary"]["source"] == "llm", comms["patient_summary"].get("error")
    assert comms["payer_letter"]["source"] in ("llm", "template_fallback")
    assert comms["payer_letter"]["review"]["passed"] is True
    chat = bill_chat(result, "Why was line L2 flagged?", use_llm=True)
    assert chat["source"] == "llm_agent", chat.get("error")
    agent = agent_query("Is 80053 billed with 82040 an NCCI PTP pair?", use_llm=True)
    assert agent["source"] == "llm_agent" and agent["tools_used"], agent.get("error")


@pytest.mark.vocareum
def test_live_vision_and_hitl_suggestion(live_llm, sample_bill_text):
    """gpt-4o-mini vision reads a rendered synthetic bill image; the human gate gets an LLM suggestion."""
    import io

    from PIL import Image, ImageDraw

    from billcheck.agents import run_review
    from billcheck.vision import extract_from_image

    lines = sample_bill_text.strip().splitlines()
    img = Image.new("RGB", (900, 40 + 30 * len(lines)), "white")
    draw = ImageDraw.Draw(img)
    for i, line in enumerate(lines):
        draw.text((20, 20 + 30 * i), line, fill="black")
    buf = io.BytesIO()
    img.save(buf, "PNG")
    got = extract_from_image(buf.getvalue(), "image/png", use_llm=True)
    assert got["source"] == "vision", got.get("error")
    assert {"71045", "99213"} <= {ln["code"] for ln in got["bill"]["lines"]}

    paused = run_review(text=sample_bill_text, use_llm=True, hitl=True)
    assert paused["status"] == "awaiting_human"
    assert paused["pending_human"]["suggestion"]["source"] == "llm", paused["pending_human"]["suggestion"].get("error")


@pytest.mark.vocareum
def test_live_synthetic_llm_bills(live_llm):
    from billcheck.synth_llm import generate, summarize

    rows = generate(3, use_llm=True)
    summary = summarize(rows)
    assert summary["sources"].get("llm", 0) >= 2, rows
    assert all(r["n_lines"] >= 1 for r in rows)
