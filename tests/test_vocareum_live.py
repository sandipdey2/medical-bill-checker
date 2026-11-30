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
    assert bill.get("extract_method") == "llm", bill.get("extract_error")
    assert len(bill.get("lines") or []) == 4
    assert result.get("letter_source") == "llm", result.get("letter_error") or result.get("review")
    assert result.get("status") == "accepted"
    assert int(result.get("revisions") or 0) <= MAX_REVISIONS
    review = result.get("review") or {}
    assert review.get("passed"), review.get("issues")
