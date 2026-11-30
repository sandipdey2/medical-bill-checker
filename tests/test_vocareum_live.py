import os

import pytest

from billcheck.extract import extract_bill


@pytest.mark.vocareum
def test_live_llm_extract():
    if not os.environ.get("OPENAI_API_KEY"):
        pytest.skip("OPENAI_API_KEY not set")
    text = (
        "Hospital: Riverside Demo Hospital\n"
        "Account: DEMO-LIVE-1\n"
        "Service date: 2026-03-15\n"
        "99213 1 175.00 office visit as billed\n"
        "J1100 2 20.00 dexamethasone injection as billed\n"
    )
    bill = extract_bill(text=text, use_llm=True)
    assert bill.extract_method in {"llm", "regex_fallback"}
    assert bill.lines
    codes = {ln.code for ln in bill.lines}
    assert "99213" in codes or "J1100" in codes


@pytest.mark.vocareum
def test_live_sample_llm_letter_approved_within_revision_cap():
    if not os.environ.get("OPENAI_API_KEY"):
        pytest.skip("OPENAI_API_KEY not set")
    from billcheck.agents import run_review
    from billcheck.config import MAX_REVISIONS
    from billcheck.sample import SAMPLE_BILL_TEXT

    result = run_review(text=SAMPLE_BILL_TEXT, use_llm=True)
    assert result.get("blocked") is not True
    assert (result.get("bill") or {}).get("extract_method") in {"llm", "regex_fallback"}
    assert len((result.get("bill") or {}).get("lines") or []) == 4
    assert result.get("letter_source") == "llm"
    assert result.get("status") == "accepted"
    assert int(result.get("revisions") or 0) <= MAX_REVISIONS
    review = result.get("review") or {}
    assert review.get("passed"), review.get("issues")
