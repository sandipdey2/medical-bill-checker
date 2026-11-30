
from billcheck.extract import LineItem
from billcheck.llm_eval import match_extracted_lines


def test_match_extracted_lines_keeps_duplicate_codes():
    gold = [
        LineItem(line_id="L1", code="99213", units=1, charge=100.0, description_as_billed="a"),
        LineItem(line_id="L2", code="99213", units=1, charge=175.0, description_as_billed="b"),
    ]
    pred = [
        LineItem(line_id="P1", code="99213", units=1, charge=100.0, description_as_billed="a"),
        LineItem(line_id="P2", code="99213", units=1, charge=175.0, description_as_billed="b"),
    ]
    pairs = match_extracted_lines(gold, pred)
    assert len(pairs) == 2
    assert {g.line_id for _, g in pairs} == {"L1", "L2"}
    # Same-index + code should win over collapsing both onto the first gold 99213.
    by_gold = {g.line_id: p for p, g in pairs}
    assert by_gold["L1"].charge == 100.0
    assert by_gold["L2"].charge == 175.0
