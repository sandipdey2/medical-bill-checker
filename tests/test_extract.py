from pathlib import Path

from pypdf import PdfWriter

from billcheck.extract import extract_bill, extract_regex, classify_code


def test_regex_extracts_lines(sample_bill_text):
    bill = extract_regex(sample_bill_text)
    assert bill.hospital_name == "Riverside Demo Hospital"
    assert bill.bill_id == "DEMO-TEST-1"
    assert bill.service_date == "2026-03-15"
    codes = [ln.code for ln in bill.lines]
    assert codes == ["99213", "71045", "80053", "36415"]
    chest = next(ln for ln in bill.lines if ln.code == "71045")
    assert chest.charge == 1200.00
    assert chest.units == 1
    assert "as billed" in chest.description_as_billed


def test_extract_bill_uses_regex_without_key(sample_bill_text, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    bill = extract_bill(text=sample_bill_text, use_llm=False)
    assert bill.extract_method == "regex"
    assert len(bill.lines) == 4


def test_classify_code():
    assert classify_code("J1100") == "hcpcs_ii"
    assert classify_code("E11.9") == "icd10cm"
    assert classify_code("99213") == "cpt_number"


def _pdf_with_text(path: Path, text: str) -> None:
    # Minimal single-page PDF with a visible text stream so pypdf can extract it.
    writer = PdfWriter()
    writer.add_blank_page(width=400, height=200)
    # pypdf blank pages have no text; fall back to writing a sidecar and also try extract of empty + regex path
    writer.write(path)


def test_pdf_path_falls_back_to_empty_or_text(tmp_path, sample_bill_text):
    # A blank PDF yields no lines from the regex parser; extract_bill should not crash.
    pdf = tmp_path / "blank.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.write(pdf)
    bill = extract_bill(pdf_path=pdf, use_llm=False)
    assert bill.extract_method in {"regex", "empty"}
