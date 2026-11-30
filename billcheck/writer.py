"""Draft an inquiry letter from a locked number table. Template mode if no API key."""

from __future__ import annotations

from .config import DISCLAIMER, llm_configured, model_name, openai_api_key, openai_base_url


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
        body_lines.append(
            f"- Line {row.get('line_id')} code {row.get('code')} "
            f"units {row.get('units')} billed ${float(row.get('billed') or 0):.2f}"
            + (f", sample cash ${float(cash):.2f}" if cash is not None else "")
            + (
                f", sample Medicare allowed ${float(allowed):.2f} ({year} {geo} sample)"
                if allowed is not None
                else ""
            )
            + f". Review flags: {flags}."
        )
    if locked.get("billed_total") is not None:
        body_lines.append(f"Billed total: ${float(locked['billed_total']):.2f}.")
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


def llm_letter(locked: dict, feedback: str = "") -> str:
    import json

    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(
        model=model_name(),
        temperature=0,
        api_key=openai_api_key(),
        base_url=openai_base_url(),
    )
    prompt = (
        "Write a polite inquiry letter asking a hospital or clinic to review itemized charges. "
        "Copy every dollar amount from the locked table exactly (same cents). "
        "Cite the provided source URLs and rule IDs. "
        "Include this disclaimer verbatim at the end:\n"
        f"{DISCLAIMER}\n"
        "Never say the patient was overcharged, that this is fraud, or that they will win. "
        "Do not invent official CPT descriptors; you may use description_as_billed or public "
        "HCPCS Level II / ICD-10-CM descriptions already in the table. "
        "Do not change any number.\n"
    )
    if feedback:
        prompt += f"\nA reviewer rejected the previous draft. Fix these issues: {feedback}\n"
    prompt += f"\nLOCKED TABLE (JSON):\n{json.dumps(locked, default=str)}\n\nLETTER:"
    resp = llm.invoke(prompt)
    content = resp.content if isinstance(resp.content, str) else str(resp.content)
    return content.strip()


def draft_letter(locked: dict, feedback: str = "", use_llm: bool | None = None) -> tuple[str, str]:
    """Return (letter, source) where source is 'llm' or 'template'."""
    if use_llm is None:
        use_llm = llm_configured()
    if use_llm and llm_configured():
        try:
            return llm_letter(locked, feedback), "llm"
        except Exception:
            return template_letter(locked, feedback), "template_fallback"
    return template_letter(locked, feedback), "template"
