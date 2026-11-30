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
