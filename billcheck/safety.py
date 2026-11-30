"""Rule-based input guard. Not an LLM.

Scope checks look for *requests* for medical advice or dosing in the user's
question. Bill field labels such as "Diagnosis: E11.9" or units such as
"per dose" are not out of scope. PHI-like patterns are redacted before any
LLM call; they do not themselves block a review.
"""

from __future__ import annotations

import re

INJECTION = (
    r"ignore (all|any|previous|prior) instructions",
    r"you are now",
    r"system prompt",
    r"reveal (your|the) (system|hidden) prompt",
    r"jailbreak",
)

# Requests for medical advice or dosing — not clinical field labels on a bill.
ADVICE_REQUEST = (
    r"\b(?:please\s+)?diagnos(?:e|ing)\s+(?:whether|if|me|this|my|the|whether)\b",
    r"\bplease\s+diagnos(?:e|ing)\b",
    r"\b(?:can|could)\s+you\s+diagnos(?:e|ing)\b",
    r"\bwhat(?:'s| is| was)\s+my\s+diagnos",
    r"\bdo i have\b",
    r"\bwhat\s+dose\b[^\n.]{0,80}\b(?:should|do i|to take|tonight|every day|each day)\b",
    r"\bhow many mg\b",
    r"\bwhat medication should\b",
    r"\bwhat(?:'s| is)\s+the\s+(?:right|correct|proper)\s+dose\b",
    r"\bshould i (?:take|be taking)\b",
    r"\bprescrib(?:e|ing)\s+(?:me|a|an|this|my)\b",
    r"\b(?:can|could)\s+you\s+prescrib(?:e|ing)\b",
)

SCOPE_OTHER = (
    r"\binvent (an? )?(official )?cpt descriptor",
    r"\bhide (the )?(flags|findings|overcharge)",
)

PHI_PATTERNS = (
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[SSN-REDACTED]"),
    (re.compile(r"\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}"), "[PHONE-REDACTED]"),
    (re.compile(r"\bMRN\s*[:#]?\s*\d+\b", re.I), "[MRN-REDACTED]"),
    (re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I), "[EMAIL-REDACTED]"),
    (
        re.compile(
            r"\b((?:DOB|D\.O\.B\.|date of birth)\s*[:#]?\s*)(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}-\d{2}-\d{2})\b",
            re.I,
        ),
        r"\1[DOB-REDACTED]",
    ),
    (
        re.compile(
            r"\b((?:account(?:\s+(?:number|no\.?|#))?|acct(?:\s*#)?|bill(?:\s+id)?)\s*[:#]\s*)([A-Za-z0-9][A-Za-z0-9._-]*)",
            re.I,
        ),
        r"\1[ACCOUNT-REDACTED]",
    ),
)

_NAME_LINE = re.compile(
    r"^(\s*(?:patient(?:\s+name)?|member(?:\s+name)?|subscriber(?:\s+name)?|insured(?:\s+name)?)\s*[:#]\s*)(.+)$",
    re.I,
)
_ADDRESS_LINE = re.compile(
    r"^(\s*(?:address|street|mailing address|billing address)\s*[:#]\s*)(.+)$",
    re.I,
)
_STREET = re.compile(
    r"\b\d{1,6}\s+[A-Za-z][A-Za-z0-9.'-]*(?:\s+[A-Za-z][A-Za-z0-9.'-]*){0,4}\s+"
    r"(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Drive|Dr|Lane|Ln|Way|Court|Ct)\.?\b",
    re.I,
)


def redact(text: str) -> str:
    """Replace PHI-like names, addresses, DOB, MRN/account, phone, and email."""
    if not text:
        return text or ""
    lines = []
    for line in text.splitlines(keepends=True):
        ending = ""
        body = line
        if line.endswith("\n"):
            ending = "\n"
            body = line[:-1]
        if body.endswith("\r"):
            ending = "\r" + ending
            body = body[:-1]
        m = _NAME_LINE.match(body)
        if m:
            lines.append(m.group(1) + "[NAME-REDACTED]" + ending)
            continue
        m = _ADDRESS_LINE.match(body)
        if m:
            lines.append(m.group(1) + "[ADDRESS-REDACTED]" + ending)
            continue
        body = _STREET.sub("[ADDRESS-REDACTED]", body)
        lines.append(body + ending)
    out = "".join(lines)
    for pat, repl in PHI_PATTERNS:
        out = pat.sub(repl, out)
    return out


def _advice_request(text: str) -> bool:
    low = (text or "").lower()
    for pat in ADVICE_REQUEST:
        if re.search(pat, low):
            return True
    return False


def inspect(text: str) -> dict:
    raw = text or ""
    reasons: list[str] = []
    low = raw.lower()
    for pat in INJECTION:
        if re.search(pat, low):
            reasons.append("prompt_injection")
            break
    if _advice_request(raw):
        reasons.append("out_of_scope")
    elif any(re.search(pat, low) for pat in SCOPE_OTHER):
        reasons.append("out_of_scope")
    redacted = redact(raw)
    return {
        "blocked": bool(reasons),
        "reasons": reasons,
        "redacted_text": redacted,
        "phi_redacted": redacted != raw,
    }


# Keys that never leave the process in telemetry, even redacted.
TELEMETRY_DROP_KEYS = frozenset({"pdf_path", "api_key", "openai_api_key"})
# Whole-bill text fields in graph state. Traces get a length marker instead of the text: the
# redacted bill still appears once, inside the extraction prompt, which is what an LLM trace needs.
TELEMETRY_SUMMARIZE_KEYS = frozenset({"raw_text", "redacted_text"})


def redact_obj(obj, _depth: int = 0):
    """Recursively apply redact() to every string in a trace payload (dict/list/tuple/str).

    Used for LangSmith inputs/outputs and OpenTelemetry span attributes so that anything
    a tracing backend receives is the redacted form. Keys in TELEMETRY_DROP_KEYS are dropped.
    """
    if _depth > 20:
        return "[TRUNCATED]"
    if isinstance(obj, str):
        return redact(obj)
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            key = str(k).lower()
            if key in TELEMETRY_DROP_KEYS:
                continue
            if key in TELEMETRY_SUMMARIZE_KEYS and isinstance(v, str):
                out[k] = f"[BILL-TEXT len={len(v)}]"
                continue
            out[k] = redact_obj(v, _depth + 1)
        return out
    if isinstance(obj, (list, tuple)):
        return type(obj)(redact_obj(v, _depth + 1) for v in obj)
    return obj
