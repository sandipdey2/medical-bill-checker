from billcheck.extract import Bill, LineItem, extract_regex
from billcheck.rules import evaluate_bill


def test_ptp_and_high_price(sample_bill_text):
    bill = extract_regex(sample_bill_text)
    result = evaluate_bill(bill)
    codes_flagged = {r["code"]: r["flags"] for r in result["line_results"] if r["flagged"]}
    # 71045 at 1200 should exceed cash / allowed ratio / max negotiated on the sample table
    assert "71045" in codes_flagged
    assert "PTP" in {f for flags in codes_flagged.values() for f in flags} or result["ptp"]
    # 80053 + 36415 is the illustrative PTP pair
    assert any(h["column_one"] == "80053" and h["column_two"] == "36415" for h in result["ptp"])


def test_mue_overflow():
    bill = Bill(
        hospital_name="Riverside Demo Hospital",
        lines=[LineItem(line_id="L1", code="J1100", units=40, charge=400, description_as_billed="as billed")],
    )
    result = evaluate_bill(bill)
    assert result["mue"]
    assert result["mue"][0]["units"] == 40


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
