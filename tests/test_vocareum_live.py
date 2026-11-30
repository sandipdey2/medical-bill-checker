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
