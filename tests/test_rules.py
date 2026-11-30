from billcheck.extract import Bill, LineItem, extract_regex
from billcheck.rules import evaluate_bill


def test_high_allowed_ratio_on_sample_bill(sample_bill_text):
    bill = extract_regex(sample_bill_text)
    result = evaluate_bill(bill)
    codes_flagged = {r["code"]: r["flags"] for r in result["line_results"] if r["flagged"]}
    # 71045 at 1200.00 is far above the CMS California allowed amount.
    assert "71045" in codes_flagged
    assert "HIGH_ALLOWED_RATIO" in codes_flagged["71045"] or "HIGH_ROBUST_Z" in codes_flagged["71045"]


def test_official_ptp_panel_component_pair():
    # 80053 + 82040 is an official practitioner PTP pair (code numbers only).
    bill = Bill(
        hospital_name="Riverside Demo Hospital",
        state="CA",
        lines=[
            LineItem(line_id="L1", code="80053", units=1, charge=80, description_as_billed="as billed"),
            LineItem(line_id="L2", code="82040", units=1, charge=20, description_as_billed="as billed"),
        ],
    )
    result = evaluate_bill(bill)
    assert any(h["column_one"] == "80053" and h["column_two"] == "82040" for h in result["ptp"])


def test_mue_overflow():
    bill = Bill(
        hospital_name="Riverside Demo Hospital",
        lines=[LineItem(line_id="L1", code="J1100", units=200, charge=2000, description_as_billed="as billed")],
    )
    result = evaluate_bill(bill)
    assert result["mue"]
    assert result["mue"][0]["units"] == 200


def test_duplicate_lines():
    bill = Bill(
        hospital_name="Riverside Demo Hospital",
        lines=[
            LineItem(line_id="L1", code="99213", units=1, charge=175, description_as_billed="as billed"),
            LineItem(line_id="L2", code="99213", units=1, charge=175, description_as_billed="as billed"),
        ],
    )
    result = evaluate_bill(bill)
    assert result["duplicates"]
