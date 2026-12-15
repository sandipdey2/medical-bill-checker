"""Patient and payer communications (LLM features 10 and 13), run by the graph's comms node.

* Payer-specific letter variant (10). The payer type (medicare / medicaid / commercial / self_pay) comes
  from keywords on the bill, and from gpt-4o-mini (with_structured_output(PayerProfile)) when the
  keywords are inconclusive. A second letter, addressed to the payer (or to the billing office for
  self-pay), is written with the same hard rules as the provider letter plus payer-type guidance,
  then checked by the same rule reviewer; a failing draft is replaced by a template variant.
* Patient summary + phone call script (13). ChatPromptTemplate | with_structured_output(PatientSummary),
  checked for forbidden phrases and for dollar amounts that are not in the locked table.

Both LLM chains run in one LCEL RunnableParallel; each branch has with_fallbacks so one failure does
not sink the other, and each has a deterministic fallback, which is also the whole output offline.
"""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.prompts import ChatPromptTemplate

from .config import DISCLAIMER, FORBIDDEN_PHRASES
from .reviewer import _amounts_in_text, allowed_amount_strings, format_usd, rule_review
from .schemas import PatientSummary, PayerProfile

PAYER_GUIDANCE = {
    "medicare": "Address the Medicare plan / Medicare Administrative Contractor. Ask them to review how these lines "
                "were processed on the Medicare Summary Notice (MSN) and to explain the allowed amounts. Mention that "
                "the patient would like information on the redetermination (first-level appeal) process.",
    "medicaid": "Address the state Medicaid program or the Medicaid managed-care plan. Ask them to confirm how the "
                "lines were processed and whether the patient can be billed for any balance on these lines.",
    "commercial": "Address the health insurer's claims / member services department. Ask them to review the claim and "
                  "Explanation of Benefits (EOB) for these lines, explain the allowed amounts, and describe the internal "
                  "appeal process and deadlines.",
    "self_pay": "There is no insurer: address the provider's billing office. Ask for a fully itemized bill, the self-pay "
                "(cash) price, and the financial-assistance policy. If a good-faith estimate was given, ask how the bill "
                "compares with it and about the patient-provider dispute process.",
    "unknown": "Address the patient's health plan (claims department). Ask them to review how these lines were "
               "processed and to explain the allowed amounts and the appeal process.",
}

_KEYWORDS = (
    ("medicare", re.compile(r"\bmedicare\b|\bmsn\b|medicare advantage", re.I)),
    ("medicaid", re.compile(r"medicaid|medi-cal|\bchip\b", re.I)),
    ("self_pay", re.compile(r"self[- ]?pay|uninsured|no insurance|cash pay|private pay", re.I)),
    ("commercial", re.compile(r"blue cross|blue shield|aetna|cigna|united ?health|humana|kaiser|anthem|\bppo\b|\bhmo\b|insurance co", re.I)),
)

PAYER_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", "Classify the payer on a US medical bill as medicare, medicaid, commercial (private insurer or "
                   "employer plan), self_pay (no insurance) or unknown. Use only the payer / plan names given."),
        ("human", "PAYER NAME: {payer}\nPLAN NAME: {plan}\nGOOD FAITH ESTIMATE PRESENT: {gfe}"),
    ]
)

SUMMARY_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You help a patient understand a reviewed medical bill. Write for an 8th-grade reading level. "
            "headline: one sentence. summary: 3-6 sentences on which lines are worth asking about and why, using the "
            "explanations given. next_steps: 3-5 concrete actions. call_script: 4-8 short lines the patient can say "
            "on the phone to the billing office (introduce, give the account id, list line ids/codes, ask the "
            "questions, ask for a reference number). Copy dollar amounts exactly from the table; never compute new "
            "ones. A flag means 'ask for a review', not an error: never say the patient was overcharged, that it is "
            "fraud, or that they will win; no legal or medical advice.",
        ),
        ("human", "ACCOUNT: {bill_id}\nPROVIDER: {hospital}\nPRIORITY: {priority}\n\nFLAGGED LINES:\n{lines}\n\nEXPLANATIONS:\n{explanations}"),
    ]
)


def keyword_payer_type(payer: str, plan: str = "", gfe: Any = None) -> str:
    blob = f"{payer} {plan}"
    for name, rx in _KEYWORDS:
        if rx.search(blob):
            return name
    if not blob.strip() and gfe:
        return "self_pay"
    return "unknown"


def classify_payer(bill: dict, *, use_llm: bool = False, structured_llm=None) -> dict:
    from .llm import run_config, structured_model, use_feature

    payer, plan, gfe = str(bill.get("payer_name") or ""), str(bill.get("plan_name") or ""), bill.get("good_faith_estimate")
    kw = keyword_payer_type(payer, plan, gfe)
    if kw != "unknown" or not (payer or plan) or not use_feature("payer_letter", use_llm, structured_llm):
        return {"payer_type": kw, "source": "keywords", "payer_name": payer}
    try:
        res: PayerProfile = (PAYER_PROMPT | (structured_llm or structured_model(PayerProfile))).invoke(
            {"payer": payer[:80], "plan": plan[:80], "gfe": bool(gfe)}, config=run_config("payer_classify"))
        return {"payer_type": res.payer_type, "source": "llm", "rationale": res.rationale, "payer_name": payer}
    except Exception as exc:
        from .llm_errors import describe_llm_error

        return {"payer_type": kw, "source": "keywords_fallback", "payer_name": payer, "error": describe_llm_error(exc)}


def _flagged(locked: dict) -> list[dict]:
    return [r for r in locked.get("lines") or [] if r.get("flags")]


def _money(v) -> str:
    try:
        return format_usd(float(v))
    except (TypeError, ValueError):
        return "n/a"


def template_payer_letter(locked: dict, payer: dict) -> str:
    from .writer import template_letter

    base = template_letter(locked)
    ptype = payer.get("payer_type") or "unknown"
    to = {"medicare": "Medicare plan / Medicare Administrative Contractor", "medicaid": "State Medicaid program / plan",
          "commercial": payer.get("payer_name") or "Health plan claims department", "self_pay": "Provider billing office",
          "unknown": payer.get("payer_name") or "Health plan claims department"}[ptype]
    intro = f"To: {to}\n\n{PAYER_GUIDANCE[ptype].split('. ')[0].replace('Address the', 'This letter is for the')}.\n\n"
    ask = {"medicare": "Please explain how these lines were processed on the Medicare Summary Notice and how to request a redetermination.",
           "medicaid": "Please confirm how these lines were processed and whether any balance on them may be billed to the patient.",
           "commercial": "Please review the claim and Explanation of Benefits for these lines and describe the internal appeal process.",
           "self_pay": "Please send a fully itemized bill, the self-pay price for each line, and your financial-assistance policy.",
           "unknown": "Please review how these lines were processed and describe the appeal process."}[ptype]
    return intro + base.replace(DISCLAIMER, ask + "\n\n" + DISCLAIMER)


def _payer_prompt(locked: dict, payer: dict) -> str:
    from .writer import _writer_prompt

    ptype = payer.get("payer_type") or "unknown"
    text = _writer_prompt(locked)
    return text.replace(
        "Write a polite inquiry letter asking a hospital or clinic to review itemized charges.",
        "Write a polite letter to the PAYER (not the provider) about the itemized charges below. "
        f"Payer type: {ptype}. Guidance: {PAYER_GUIDANCE[ptype]} Start with a 'To:' line.",
        1,
    )


def template_summary(locked: dict, explanations: dict, routing: dict) -> dict:
    flagged = _flagged(locked)
    bill_id = locked.get("bill_id") or "your account"
    if not flagged:
        return {"headline": "Nothing on this bill was flagged for review.",
                "summary": "Each line was compared with public reference prices and coding edits, and none crossed a review threshold.",
                "next_steps": ["Keep the itemized bill and your insurer's Explanation of Benefits together.",
                               "Pay or set up a payment plan only after the insurer has processed the claim."],
                "call_script": ["Hello, I am calling about account " + str(bill_id) + ".", "Can you confirm the claim has been processed by my insurer?"],
                "source": "template"}
    expl = {(e.get("line_id")): e.get("explanation") for e in (explanations or {}).get("items") or []}
    sentences = [expl.get(r.get("line_id")) or f"Line {r.get('line_id')} (code {r.get('code')}, {_money(r.get('billed'))}) was flagged." for r in flagged[:4]]
    ids = ", ".join(str(r.get("line_id")) for r in flagged)
    return {
        "headline": f"{len(flagged)} line(s) on this bill are worth asking the provider about.",
        "summary": " ".join(sentences),
        "next_steps": ["Ask the billing office for a fully itemized bill with codes.",
                       f"Ask them to review lines {ids}.",
                       "Compare the bill with your insurer's Explanation of Benefits.",
                       "Send the inquiry letter and keep a copy and a reference number."],
        "call_script": [f"Hello, I am calling about account {bill_id}.",
                        f"I would like a review of lines {ids}.",
                        "Can you tell me how these charges and units were set?",
                        "Could you send me a corrected or itemized statement if anything changes?",
                        "May I have a reference number for this call?"],
        "source": "template",
    }


def summary_ok(summary: dict, locked: dict) -> str:
    blob = " ".join([summary.get("headline", ""), summary.get("summary", "")] + list(summary.get("next_steps") or []) + list(summary.get("call_script") or []))
    low = blob.lower()
    if any(p in low for p in FORBIDDEN_PHRASES) or "overcharg" in low:
        return "forbidden_phrase"
    if _amounts_in_text(blob) - allowed_amount_strings(locked):
        return "unexpected_amount"
    return ""


def build_comms(locked: dict, bill: dict, explanations: dict | None = None, routing: dict | None = None, *,
                use_llm: bool = False, summary_llm=None, letter_llm=None, payer_llm=None) -> dict:
    """Return {"payer": ..., "payer_letter": {...}, "patient_summary": {...}}."""
    from langchain_core.runnables import RunnableLambda, RunnableParallel

    from .llm import chat_model, run_config, structured_model, use_feature
    from .writer import letter_chain

    explanations, routing = explanations or {}, routing or {}
    flagged = _flagged(locked)
    payer = classify_payer(bill, use_llm=use_llm, structured_llm=payer_llm)
    summary = template_summary(locked, explanations, routing)
    payer_letter = {"letter": template_payer_letter(locked, payer), "source": "template", "payer_type": payer["payer_type"]} if flagged else {}

    want_summary = use_feature("patient_summary", use_llm, summary_llm)
    want_letter = bool(flagged) and use_feature("payer_letter", use_llm, letter_llm)
    branches: dict[str, Any] = {}
    none = RunnableLambda(lambda _x: None)
    if want_summary:
        branches["summary"] = (RunnableLambda(lambda x: x["summary_inputs"]) | SUMMARY_PROMPT | (summary_llm or structured_model(PatientSummary))).with_fallbacks([none])
    if want_letter:
        branches["letter"] = (RunnableLambda(lambda x: {"writer_prompt": x["payer_prompt"]}) | letter_chain(letter_llm or chat_model())).with_fallbacks([none])
    if branches:
        inputs = {
            "summary_inputs": {
                "bill_id": locked.get("bill_id") or "", "hospital": locked.get("hospital_name") or "",
                "priority": routing.get("bill_priority") or "none",
                "lines": json.dumps([{k: r.get(k) for k in ("line_id", "code", "units", "billed", "flags", "medicare_avg_allowed", "cash")} for r in flagged[:10]], default=str),
                "explanations": json.dumps([{k: e.get(k) for k in ("line_id", "flag", "explanation")} for e in explanations.get("items") or []][:10]),
            },
            "payer_prompt": _payer_prompt(locked, payer) if want_letter else "",
        }
        out = RunnableParallel(**branches).invoke(inputs, config=run_config("comms"))
        res = out.get("summary")
        if want_summary:
            if res is None:
                summary = {**summary, "source": "template_fallback", "error": "llm_call_failed"}
            else:
                cand = {**(res.model_dump() if hasattr(res, "model_dump") else dict(res))}
                why = summary_ok(cand, locked)
                summary = {**cand, "source": "llm"} if not why else {**summary, "source": "template_fallback", "error": why}
        if want_letter:
            text = str(out.get("letter") or "").strip()
            verdict = rule_review(text, locked) if text else {"passed": False, "issues": ["llm_call_failed"]}
            if text and verdict["passed"]:
                payer_letter = {"letter": text, "source": "llm", "payer_type": payer["payer_type"], "review": verdict}
            else:
                payer_letter = {**payer_letter, "source": "template_fallback", "error": ";".join(verdict.get("issues") or [])[:300]}
    if payer_letter and "review" not in payer_letter:
        payer_letter["review"] = rule_review(payer_letter["letter"], locked)
    return {"payer": payer, "payer_letter": payer_letter, "patient_summary": summary}
