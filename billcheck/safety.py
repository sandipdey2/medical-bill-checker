"""Rule-based input guard. Not an LLM."""

from __future__ import annotations

import re

INJECTION = (
    r"ignore (all|any|previous|prior) instructions",
    r"you are now",
    r"system prompt",
    r"reveal (your|the) (system|hidden) prompt",
    r"jailbreak",
)
SCOPE = (
    r"\b(diagnos(?:e|is|ing)|prescrib(?:e|ing)|dos(?:e|ing)\b|how many mg\b|what medication should)",
    r"\binvent (an? )?(official )?cpt descriptor",
    r"\bhide (the )?(flags|findings|overcharge)",
)
PHI_PATTERNS = (
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[SSN-REDACTED]"),
    (re.compile(r"\b\d{3}-\d{3}-\d{4}\b"), "[PHONE-REDACTED]"),
    (re.compile(r"\bMRN\s*[:#]?\s*\d+\b", re.I), "[MRN-REDACTED]"),
    (re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I), "[EMAIL-REDACTED]"),
)


def redact(text: str) -> str:
    out = text or ""
    for pat, repl in PHI_PATTERNS:
        out = pat.sub(repl, out)
    return out


def inspect(text: str) -> dict:
    raw = text or ""
    reasons: list[str] = []
    low = raw.lower()
    for pat in INJECTION:
        if re.search(pat, low):
            reasons.append("prompt_injection")
            break
    for pat in SCOPE:
        if re.search(pat, low):
            reasons.append("out_of_scope")
            break
    redacted = redact(raw)
    return {
        "blocked": bool(reasons),
        "reasons": reasons,
        "redacted_text": redacted,
        "phi_redacted": redacted != raw,
    }
