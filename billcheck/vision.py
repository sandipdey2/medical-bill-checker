"""Photo / scanned bill intake (LLM feature 7): gpt-4o-mini vision through LangChain image content.

The image is sent as a multimodal human message (text + image_url data URI) inside a ChatPromptTemplate,
and the model returns a Bill through with_structured_output. The Bill is then rendered back to the
plain "Code Units Charge Description" text format, so the normal graph (safety guard, PHI redaction,
rules, pricing, ...) runs on it exactly as on a pasted bill.

Opt-in only: the user must tick the photo-intake box (app) or call the image endpoint (API / MCP),
because the raw image (which may show PHI) goes to the LLM provider before redaction is possible.
Offline (no key, or llm_features.vision_intake off) the function returns an empty bill with a clear
error; there is no local OCR engine in the lean deployment.
"""

from __future__ import annotations

import base64

from .extract import Bill, classify_code

MAX_IMAGE_BYTES = 6 * 1024 * 1024
ALLOWED_MIME = ("image/png", "image/jpeg", "image/webp", "image/gif")

VISION_SYSTEM = (
    "You read photos or scans of itemized US medical bills. Extract the bill into the schema: provider / "
    "hospital name, account id, service date, payer, provider state, and every line item with its code "
    "number (5-digit procedure code, HCPCS Level II letter+4 digits, or revenue code if that is all there is), "
    "units and charge. Copy the description exactly as printed (description_as_billed). Do not invent lines, "
    "codes or official CPT descriptors. Skip patient name, address, member id and date of birth entirely."
)


def vision_chain(structured_llm=None):
    """LCEL: ChatPromptTemplate(system, [text, image_url]) | ChatOpenAI(gpt-4o-mini).with_structured_output(Bill)."""
    from langchain_core.prompts import ChatPromptTemplate

    from .llm import structured_model

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", VISION_SYSTEM),
            (
                "human",
                [
                    {"type": "text", "text": "Extract this bill. Notes from the user: {note}"},
                    {"type": "image_url", "image_url": {"url": "data:{mime};base64,{image_b64}", "detail": "high"}},
                ],
            ),
        ]
    )
    return prompt | (structured_llm or structured_model(Bill))


def bill_to_text(bill: Bill) -> str:
    """Render a Bill in the plain text format the regex parser and the graph already understand."""
    head = [f"Hospital: {bill.hospital_name or 'Unknown provider'}", f"Account: {bill.bill_id or 'image-bill'}"]
    if bill.service_date:
        head.append(f"Service date: {bill.service_date}")
    if bill.payer_name:
        head.append(f"Payer: {bill.payer_name}")
    if bill.state:
        head.append(f"State: {bill.state}")
    if bill.good_faith_estimate is not None:
        head.append(f"Good faith estimate: {bill.good_faith_estimate:.2f}")
    head.append("Code Units Charge Description as billed")
    rows = []
    for ln in bill.lines:
        mods = (" " + ",".join(ln.modifiers)) if ln.modifiers else ""
        units = f"{ln.units:g}"
        rows.append(f"{ln.code}{mods} {units} {ln.charge:.2f} {ln.description_as_billed}".rstrip())
    return "\n".join(head + rows)


def extract_from_image(data: bytes, mime: str = "image/png", *, note: str = "", use_llm: bool | None = None, structured_llm=None) -> dict:
    """Return {"bill": Bill dict, "text": rendered text, "source": "vision"|"unavailable"|"error", "error": ""}."""
    from .config import llm_configured
    from .llm import run_config, use_feature
    from .safety import redact

    mime = (mime or "image/png").lower()
    if mime == "image/jpg":
        mime = "image/jpeg"
    if mime not in ALLOWED_MIME:
        return {"bill": Bill(extract_method="empty").model_dump(), "text": "", "source": "error", "error": f"unsupported image type {mime}"}
    if not data or len(data) > MAX_IMAGE_BYTES:
        return {"bill": Bill(extract_method="empty").model_dump(), "text": "", "source": "error", "error": "image is empty or larger than 6 MB"}
    if use_llm is None:
        use_llm = llm_configured()
    if not use_feature("vision_intake", use_llm, structured_llm):
        return {"bill": Bill(extract_method="empty").model_dump(), "text": "", "source": "unavailable",
                "error": "photo intake needs OPENAI_API_KEY (gpt-4o-mini vision); paste the text or upload a text PDF instead"}
    try:
        bill = vision_chain(structured_llm).invoke(
            {"note": redact(note or "none")[:300], "mime": mime, "image_b64": base64.b64encode(data).decode("ascii")},
            config=run_config("vision_intake"),
        )
        bill = bill if isinstance(bill, Bill) else Bill.model_validate(bill)
    except Exception as exc:
        from .llm_errors import describe_llm_error

        return {"bill": Bill(extract_method="empty").model_dump(), "text": "", "source": "error", "error": describe_llm_error(exc)}
    for i, ln in enumerate(bill.lines, start=1):
        ln.line_id = ln.line_id or f"L{i}"
        ln.code_system = classify_code(ln.code)
    bill.extract_method = "vision"
    text = redact(bill_to_text(bill))
    return {"bill": bill.model_dump(), "text": text, "source": "vision", "error": "" if bill.lines else "no line items found in the image"}


def review_image(data: bytes, mime: str = "image/png", *, note: str = "", use_llm: bool | None = None, hitl: bool = False,
                 route: str = "image", structured_llm=None) -> dict:
    """Image -> vision extraction -> rendered text -> the normal review graph."""
    from .agents import run_review

    got = extract_from_image(data, mime, note=note, use_llm=use_llm, structured_llm=structured_llm)
    if not got["text"] or got.get("error"):
        return {"status": "image_unreadable", "vision": {k: got[k] for k in ("source", "error")}, "letter": "", "locked": {}}
    result = run_review(got["text"], use_llm=use_llm, route=route, hitl=hitl)
    result["vision"] = {"source": got["source"], "n_lines": len(got["bill"].get("lines") or []), "text": got["text"]}
    return result
