"""Draft an inquiry letter from a locked number table. Template mode if no API key."""

from __future__ import annotations

from .config import DISCLAIMER, llm_configured
from .reviewer import format_usd, required_amount_strings


def _required_citations(locked: dict) -> list[str]:
    lines: list[str] = []
    for p in locked.get("passages") or []:
        rid = str(p.get("rule_id") or "").strip()
        url = str(p.get("source_url") or "").strip()
        if rid and url:
            lines.append(f"{rid}: {url}")
        elif url:
            lines.append(url)
        elif rid:
            lines.append(rid)
    return lines


def _dollar_copy_strings(locked: dict) -> list[str]:
    return [format_usd(a) for a in required_amount_strings(locked)]


def template_letter(locked: dict, feedback: str = "") -> str:
    hospital = locked.get("hospital_name") or "the provider"
    bill_id = locked.get("bill_id") or "the account"
    date = locked.get("service_date") or "the service date"
    lines = locked.get("lines") or []
    passages = locked.get("passages") or []
    body_lines = [
        f"Re: Request for review of billed charges on account {bill_id} ({date})",
        "",
        f"I am writing about an itemized bill from {hospital}. "
        "Please review the following line items against your published standard charges "
        "and against applicable coding edits.",
        "",
        "Itemized lines (figures copied from a locked calculation table):",
    ]
    for row in lines:
        flags = ", ".join(row.get("flags") or []) or "none"
        allowed = row.get("medicare_avg_allowed")
        cash = row.get("cash")
        year = row.get("year") or ""
        geo = row.get("geography") or ""
        billed = row.get("billed")
        billed_s = format_usd(billed) if billed is not None else "$0.00"
        body_lines.append(
            f"- Line {row.get('line_id')} code {row.get('code')} "
            f"units {row.get('units')} billed {billed_s}"
            + (f", sample cash {format_usd(cash)}" if cash is not None else "")
            + (
                f", sample Medicare allowed {format_usd(allowed)} ({year} {geo} sample)"
                if allowed is not None
                else ""
            )
            + f". Review flags: {flags}."
        )
    if locked.get("billed_total") is not None:
        body_lines.append(f"Billed total: {format_usd(locked['billed_total'])}.")
    body_lines += ["", "References consulted:"]
    if passages:
        for p in passages:
            body_lines.append(f"- {p.get('rule_id')}: {p.get('source_url')}")
    else:
        body_lines.append("- See the CMS hospital price transparency and NCCI pages cited in the product documentation.")
    if feedback:
        body_lines += ["", f"(Revision note: {feedback})"]
    body_lines += ["", "Please confirm whether these charges and units are correct and, if appropriate, issue a revised statement.", "", DISCLAIMER]
    return "\n".join(body_lines)


def _writer_prompt(locked: dict, feedback: str = "", previous_letter: str = "") -> str:
    import json

    dollars = _dollar_copy_strings(locked)
    citations = _required_citations(locked)
    dollar_block = "\n".join(f"- {s}" for s in dollars) or "- (none)"
    citation_block = "\n".join(f"- {s}" for s in citations) or "- (none required)"
    prompt = (
        "Write a polite inquiry letter asking a hospital or clinic to review itemized charges.\n"
        "Follow these hard rules exactly.\n\n"
        "1. Copy every dollar amount below into the letter EXACTLY as written: same digits, "
        "a leading dollar sign, and two cents. Do not add thousands separators "
        "(write $1200.00, not $1,200.00). Do not round or convert currency.\n"
        "Required dollar strings:\n"
        f"{dollar_block}\n\n"
        "2. Include each of these citations verbatim. The rule ID and the full URL must both "
        "appear in the letter:\n"
        f"{citation_block}\n\n"
        "3. End the letter with the following disclaimer copied verbatim, with no wording changes:\n"
        f"{DISCLAIMER}\n\n"
        "4. Never say the patient was overcharged, that this is fraud, or that they will win. "
        "Do not invent official CPT descriptors; you may use description_as_billed or public "
        "HCPCS Level II / ICD-10-CM descriptions already in the table. "
        "Do not change any number.\n"
    )
    if feedback:
        prompt += (
            "\nA reviewer rejected the previous draft. Fix every issue below and produce a "
            "complete replacement letter that still obeys the hard rules.\n"
            f"Reviewer feedback:\n{feedback}\n"
        )
        if previous_letter.strip():
            prompt += f"\nPrevious draft:\n{previous_letter.strip()}\n"
    prompt += f"\nLOCKED TABLE (JSON):\n{json.dumps(locked, default=str)}\n\nLETTER:"
    return prompt


def letter_chain(llm=None):
    """LCEL: ChatPromptTemplate | ChatOpenAI(gpt-4o-mini) | StrOutputParser.

    The prompt text is built by _writer_prompt (locked table, hard rules, reviewer feedback) and passed
    through a single-variable template so LangSmith shows the writer as a prompt -> model -> parser chain."""
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate

    from .llm import chat_model

    prompt = ChatPromptTemplate.from_messages([("human", "{writer_prompt}")])
    return prompt | (llm or chat_model()) | StrOutputParser()


def llm_letter(locked: dict, feedback: str = "", previous_letter: str = "") -> str:
    out = letter_chain().invoke({"writer_prompt": _writer_prompt(locked, feedback=feedback, previous_letter=previous_letter)})
    return str(out).strip()


def draft_letter_detailed(
    locked: dict,
    feedback: str = "",
    use_llm: bool | None = None,
    previous_letter: str = "",
) -> tuple[str, str, str]:
    """Return (letter, source, error).

    source is 'llm', 'template' or 'template_fallback'. error is empty unless the LLM call
    failed, in which case it names the failure (exception type, HTTP status, message with any
    key-like text masked) so callers and tests can tell an outage from a normal template run.
    """
    if use_llm is None:
        use_llm = llm_configured()
    if use_llm and llm_configured():
        try:
            return llm_letter(locked, feedback=feedback, previous_letter=previous_letter), "llm", ""
        except Exception as exc:
            from .llm_errors import describe_llm_error

            return template_letter(locked, feedback), "template_fallback", describe_llm_error(exc)
    return template_letter(locked, feedback), "template", ""


def draft_letter(
    locked: dict,
    feedback: str = "",
    use_llm: bool | None = None,
    previous_letter: str = "",
) -> tuple[str, str]:
    """Return (letter, source) where source is 'llm', 'template' or 'template_fallback'."""
    letter, source, _ = draft_letter_detailed(
        locked, feedback=feedback, use_llm=use_llm, previous_letter=previous_letter
    )
    return letter, source
