"""Extract a structured bill from plain text or a text-based PDF.

When OPENAI_API_KEY is set, gpt-4o-mini (langchain-openai) maps the text into the pydantic schema.
Otherwise, and whenever the LLM path fails, a deterministic regex parser is used.
"""

from __future__ import annotations

import re
from pathlib import Path

from pydantic import BaseModel, Field, field_validator

from .config import llm_configured

CODE_RE = re.compile(r"\b([A-Z]\d{4}|\d{5}|\d{3}\.\d{1,2}|[A-Z]\d{2}\.\d{1,2})\b")
MONEY_RE = re.compile(r"\$?\s*([0-9]{1,3}(?:,[0-9]{3})*|[0-9]+)(?:\.[0-9]{1,2})?")
LINE_RE = re.compile(
    r"(?P<code>[A-Z]\d{4}|\d{5})"
    r"(?:\s+(?P<mod>[A-Z0-9]{2}(?:\s*,\s*[A-Z0-9]{2})*))?"
    r"\s+(?P<units>\d+(?:\.\d+)?)"
    r"\s+\$?(?P<charge>[0-9,]+\.\d{2}|[0-9]+)"
    r"(?:\s+(?P<desc>.+))?"
)


class LineItem(BaseModel):
    line_id: str = ""
    code: str
    code_system: str = "unknown"
    modifiers: list[str] = Field(default_factory=list)
    units: float = 1.0
    charge: float
    description_as_billed: str = ""

    @field_validator("code")
    @classmethod
    def _norm_code(cls, v: str) -> str:
        return str(v).strip().upper()

    @field_validator("units")
    @classmethod
    def _units(cls, v: float) -> float:
        return float(v) if float(v) > 0 else 1.0

    @field_validator("charge")
    @classmethod
    def _charge(cls, v: float) -> float:
        return round(float(v), 2)


class Bill(BaseModel):
    bill_id: str = "unknown"
    hospital_name: str = ""
    provider_name: str = ""
    service_date: str = ""
    payer_name: str = ""
    plan_name: str = ""
    state: str = ""
    good_faith_estimate: float | None = None
    lines: list[LineItem] = Field(default_factory=list)
    extract_method: str = "regex"
    # Set only when the LLM extractor failed and regex parsing took over (no secrets).
    extract_error: str = ""


def classify_code(code: str) -> str:
    c = code.strip().upper()
    if re.fullmatch(r"[A-Z]\d{4}", c):
        return "hcpcs_ii"
    if re.fullmatch(r"[A-Z]\d{2}\.\d{1,2}", c) or re.fullmatch(r"[A-Z]\d{2}", c):
        return "icd10cm"
    if re.fullmatch(r"\d{3}\.\d{1,2}", c):
        return "icd10cm"
    if re.fullmatch(r"\d{5}", c):
        return "cpt_number"
    return "unknown"


def read_pdf_text(path: str | Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    parts = []
    for page in reader.pages:
        parts.append(page.extract_text() or "")
    return "\n".join(parts)


def extract_text_from_source(text: str | None = None, pdf_path: str | Path | None = None) -> str:
    """Prefer already-extracted (and possibly redacted) text. Only read the PDF if no text was given."""
    if text and str(text).strip():
        return text
    if pdf_path:
        return read_pdf_text(pdf_path)
    return text or ""


def _clean_money(raw: str) -> float:
    return float(raw.replace(",", "").replace("$", "").strip())


def extract_regex(text: str) -> Bill:
    """Deterministic line parser used when no LLM key is present, and as a fallback."""
    lines_out: list[LineItem] = []
    hospital = ""
    bill_id = "regex-bill"
    service_date = ""
    payer = ""
    state = ""
    gfe = None
    for raw in text.splitlines():
        s = raw.strip()
        if not s:
            continue
        low = s.lower()
        if low.startswith("hospital:") or low.startswith("facility:"):
            hospital = s.split(":", 1)[1].strip()
            continue
        if low.startswith("account:") or low.startswith("bill id:") or low.startswith("bill_id:"):
            bill_id = s.split(":", 1)[1].strip()
            continue
        if low.startswith("service date:") or low.startswith("date of service:"):
            service_date = s.split(":", 1)[1].strip()
            continue
        if low.startswith("payer:") or low.startswith("insurance:"):
            payer = s.split(":", 1)[1].strip()
            continue
        if low.startswith("state:") or low.startswith("provider state:") or low.startswith("geo:"):
            state = s.split(":", 1)[1].strip()
            continue
        if "good faith" in low or low.startswith("gfe:"):
            m = MONEY_RE.search(s)
            if m:
                gfe = _clean_money(m.group(0))
            continue
        if s.lower().startswith("code") and "charge" in s.lower():
            continue
        m = LINE_RE.search(s)
        if not m:
            continue
        code = m.group("code").upper()
        mods = [x.strip().upper() for x in (m.group("mod") or "").split(",") if x.strip()]
        units = float(m.group("units"))
        charge = _clean_money(m.group("charge"))
        desc = (m.group("desc") or "").strip()
        lines_out.append(
            LineItem(
                line_id=f"L{len(lines_out)+1}",
                code=code,
                code_system=classify_code(code),
                modifiers=mods,
                units=units,
                charge=charge,
                description_as_billed=desc,
            )
        )
    if not hospital:
        for raw in text.splitlines():
            s = raw.strip()
            if s and "hospital" in s.lower() and ":" not in s.split()[0].lower():
                hospital = s
                break
        if not hospital:
            for raw in text.splitlines():
                if raw.strip():
                    hospital = raw.strip()
                    break
    return Bill(
        bill_id=bill_id,
        hospital_name=hospital,
        service_date=service_date,
        payer_name=payer,
        state=state,
        good_faith_estimate=gfe,
        lines=lines_out,
        extract_method="regex",
    )


_EXTRACT_SYSTEM = (
    "Extract a medical bill from the text into the given schema. Use only fields in the schema. For each "
    "line, copy the description as it appears on the bill (description_as_billed). Do not invent official "
    "CPT descriptors. Codes may be HCPCS Level II (letter+4 digits), ICD-10-CM, or 5-digit procedure code "
    "numbers. If a field is missing, use an empty string or omit optional numbers."
)


def extract_prompt():
    from langchain_core.prompts import ChatPromptTemplate

    return ChatPromptTemplate.from_messages([("system", _EXTRACT_SYSTEM), ("human", "TEXT:\n{text}")])


def extraction_chain(structured_llm=None, *, temperature: float = 0.0, seed: int = 42):
    """LCEL: ChatPromptTemplate | ChatOpenAI(gpt-4o-mini).with_structured_output(Bill)."""
    from .llm import structured_model

    return extract_prompt() | (structured_llm or structured_model(Bill, temperature=temperature, seed=seed))


def _extract_llm_json(text: str) -> Bill:
    """Older path: free-text JSON reply parsed by PydanticOutputParser (kept as a fallback for proxies
    that reject tool calls)."""
    from langchain_core.output_parsers import PydanticOutputParser
    from langchain_core.prompts import ChatPromptTemplate

    from .llm import chat_model

    parser = PydanticOutputParser(pydantic_object=Bill)
    prompt = ChatPromptTemplate.from_messages(
        [("system", _EXTRACT_SYSTEM + "\n{format_instructions}"), ("human", "TEXT:\n{text}\n\nJSON:")]
    ).partial(format_instructions=parser.get_format_instructions())
    return (prompt | chat_model(seed=42) | parser).invoke({"text": text})


def _finish_llm_bill(bill, method: str = "llm") -> Bill:
    bill = bill if isinstance(bill, Bill) else Bill.model_validate(bill)
    bill.extract_method = method
    for i, line in enumerate(bill.lines, start=1):
        if not line.line_id:
            line.line_id = f"L{i}"
        line.code_system = classify_code(line.code)
    if not bill.lines:
        raise ValueError("LLM returned no line items")
    return bill


def _extract_llm(text: str) -> Bill:
    try:
        bill = extraction_chain().invoke({"text": text})
        bill = bill if isinstance(bill, Bill) else Bill.model_validate(bill)
    except Exception:
        bill = _extract_llm_json(text)
    return _finish_llm_bill(bill)


def _line_keys(bill: Bill) -> list[tuple]:
    return sorted((ln.code, round(float(ln.units), 2), round(float(ln.charge), 2)) for ln in bill.lines)


def diff_bills(a: Bill, b: Bill) -> list[str]:
    """Line-level differences between two extractions (code / units / charge multiset) plus header fields."""
    from collections import Counter

    ka, kb = Counter(_line_keys(a)), Counter(_line_keys(b))
    out = [f"only_in_first:{c} x{u:g} {ch:.2f}" for (c, u, ch), n in (ka - kb).items() for _ in range(n)]
    out += [f"only_in_second:{c} x{u:g} {ch:.2f}" for (c, u, ch), n in (kb - ka).items() for _ in range(n)]
    for field in ("service_date", "state"):
        va, vb = str(getattr(a, field) or "").strip(), str(getattr(b, field) or "").strip()
        if va and vb and va != vb:
            out.append(f"{field}_differs")
    return out


def extract_with_checks(text: str | None = None, pdf_path: str | Path | None = None, use_llm: bool | None = None,
                        *, chains: tuple | None = None) -> tuple[Bill, dict]:
    """Self-consistency extraction (LLM feature 8).

    Two gpt-4o-mini samples run in parallel (LCEL RunnableParallel; the second at temperature 0.4 with
    another seed) and are compared line by line, and against the deterministic regex parse. The
    disagreement report goes into state.extract_checks and the router sends a disagreeing bill to a
    human. With the flag or the LLM off this is exactly extract_bill (one sample, checks={samples: 1})."""
    from .llm import run_config, use_feature

    source = extract_text_from_source(text, pdf_path)
    if use_llm is None:
        use_llm = llm_configured()
    if not use_feature("self_consistency", use_llm, chains):
        bill = extract_bill(text=source or None, use_llm=use_llm)
        return bill, {"samples": 1, "method": bill.extract_method}
    if not source.strip():
        return Bill(extract_method="empty"), {"samples": 0}
    from langchain_core.runnables import RunnableLambda, RunnableParallel

    from .safety import redact

    source = redact(source)
    first, second = chains or (extraction_chain(), extraction_chain(temperature=0.4, seed=7))
    none = RunnableLambda(lambda _x: None)
    parallel = RunnableParallel(first=first.with_fallbacks([none]), second=second.with_fallbacks([none]))
    out = parallel.invoke({"text": source}, config=run_config("extract_self_consistency"))
    regex = extract_regex(source)
    bills = []
    for key in ("first", "second"):
        try:
            bills.append(_finish_llm_bill(out.get(key)) if out.get(key) is not None else None)
        except Exception:
            bills.append(None)
    a, b = bills
    if a is None and b is None:
        regex.extract_method = "regex_fallback"
        regex.extract_error = "self_consistency: both LLM samples failed"
        return regex, {"samples": 2, "method": "regex_fallback", "agree": None, "diffs": []}
    bill = a or b
    diffs = diff_bills(a, b) if (a is not None and b is not None) else ["one_sample_failed"]
    regex_diffs = diff_bills(bill, regex) if regex.lines else []
    bill.extract_method = "llm_self_consistent" if not diffs else "llm_samples_disagree"
    checks = {
        "samples": 2,
        "method": bill.extract_method,
        "agree": not diffs,
        "diffs": diffs[:12],
        "regex_agree": (not regex_diffs) if regex.lines else None,
        "regex_diffs": regex_diffs[:12],
        "n_lines": len(bill.lines),
    }
    return bill, checks


def extract_bill(text: str | None = None, pdf_path: str | Path | None = None, use_llm: bool | None = None) -> Bill:
    source = extract_text_from_source(text, pdf_path)
    if not source.strip():
        return Bill(extract_method="empty")
    from .safety import redact

    # Always redact before any LLM call. Regex parsing also uses the redacted text
    # so a PDF upload cannot leak raw PHI by re-reading the file.
    source = redact(source)
    if use_llm is None:
        use_llm = llm_configured()
    if use_llm and llm_configured():
        try:
            return _extract_llm(source)
        except Exception as exc:
            from .llm_errors import describe_llm_error

            bill = extract_regex(source)
            bill.extract_method = "regex_fallback"
            bill.extract_error = describe_llm_error(exc)
            return bill
    return extract_regex(source)
