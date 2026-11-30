from billcheck.reviewer import rule_review
from billcheck.writer import template_letter


def _locked():
    return {
        "bill_id": "DEMO-1",
        "hospital_name": "Riverside Demo Hospital",
        "service_date": "2026-03-15",
        "billed_total": 1475.00,
        "lines": [
            {"line_id": "L1", "code": "99213", "units": 1, "billed": 175.00, "flags": []},
            {"line_id": "L2", "code": "71045", "units": 1, "billed": 1200.00, "flags": ["HIGH_ALLOWED_RATIO"]},
        ],
        "passages": [
            {
                "rule_id": "HPT-MRF",
                "title": "Hospital standard charges",
                "source_url": "https://www.cms.gov/priorities/key-initiatives/hospital-price-transparency",
                "passage": "Hospitals must publish standard charges.",
            }
        ],
    }


def test_template_letter_passes_rule_review():
    locked = _locked()
    letter = template_letter(locked)
    verdict = rule_review(letter, locked, locked["passages"])
    assert verdict["passed"], verdict["issues"]
    assert verdict["grounding_score"] >= 0.4


def test_rejects_forbidden_phrase():
    locked = _locked()
    letter = template_letter(locked) + "\nYou were overcharged on this bill.\n"
    verdict = rule_review(letter, locked, locked["passages"])
    assert not verdict["passed"]
    assert any("forbidden_phrase" in i for i in verdict["issues"])


def test_rejects_missing_disclaimer_and_amounts():
    locked = _locked()
    letter = "Please look at this bill. Thanks."
    verdict = rule_review(letter, locked, locked["passages"])
    assert not verdict["passed"]
    assert "missing_disclaimer" in verdict["issues"]
    assert any(i.startswith("missing_amounts") for i in verdict["issues"])


def test_comma_formatted_dollar_amounts_are_accepted():
    """$1,200.00 must count as 1200.00, not as a missing amount (or as 200.00)."""
    from billcheck.config import DISCLAIMER
    from billcheck.reviewer import _amounts_in_text

    locked = _locked()
    letter = (
        "Please review line 99213 billed $175.00 and chest imaging billed $1,200.00. "
        "Billed total: $1,475.00.\n"
        f"- HPT-MRF: https://www.cms.gov/priorities/key-initiatives/hospital-price-transparency\n\n"
        f"{DISCLAIMER}"
    )
    present = _amounts_in_text(letter)
    assert "1200.00" in present
    assert "1475.00" in present
    assert "175.00" in present
    # The comma must not be split so that only the tail is kept.
    assert "200.00" not in present
    assert "475.00" not in present
    verdict = rule_review(letter, locked, locked["passages"])
    assert verdict["passed"], verdict["issues"]
    assert verdict["missing_amounts"] == []


def test_wrong_dollar_amount_is_still_rejected():
    from billcheck.config import DISCLAIMER

    locked = _locked()
    letter = (
        "Please review 99213 billed $175.00 and 71045 billed $12.00. "
        "Billed total: $187.00.\n"
        f"- HPT-MRF: https://www.cms.gov/priorities/key-initiatives/hospital-price-transparency\n\n"
        f"{DISCLAIMER}"
    )
    verdict = rule_review(letter, locked, locked["passages"])
    assert not verdict["passed"]
    assert any(i.startswith("missing_amounts") for i in verdict["issues"])
    assert "1200.00" in verdict["missing_amounts"]



def test_unexpected_dollar_amount_is_rejected():
    from billcheck.config import DISCLAIMER

    locked = _locked()
    letter = (
        "Please review 99213 billed $175.00 and 71045 billed $1,200.00. "
        "Billed total: $1,475.00. Please also note a mystery charge of $999.99.\n"
        "- HPT-MRF: https://www.cms.gov/priorities/key-initiatives/hospital-price-transparency\n\n"
        f"{DISCLAIMER}"
    )
    verdict = rule_review(letter, locked, locked["passages"])
    assert not verdict["passed"]
    assert any(i.startswith("unexpected_amounts") for i in verdict["issues"])
    assert "999.99" in (verdict.get("unexpected_amounts") or [])
