"""Short, secret-free descriptions of LLM call failures.

The writer and extractor fall back to deterministic code when the gpt-4o-mini call fails.
Without a reason attached, an auth or endpoint problem looks exactly like a working run that
merely chose the template, so the reason is kept on the result (never the key itself).
"""

from __future__ import annotations

import re

# Anything that looks like an API key or bearer token is masked before the text is stored.
_SECRET_RE = re.compile(r"(sk-[A-Za-z0-9_\-*]{6,}|voc-[A-Za-z0-9_\-*]{6,}|Bearer\s+\S+|[A-Za-z0-9_\-]{32,})")


def describe_llm_error(exc: BaseException, limit: int = 240) -> str:
    """Return e.g. 'BadRequestError (HTTP 400): This key was not found...' with secrets masked."""
    name = type(exc).__name__
    status = getattr(exc, "status_code", None)
    body = getattr(exc, "body", None)
    message = ""
    if isinstance(body, dict):
        err = body.get("error") if isinstance(body.get("error"), dict) else body
        message = str((err or {}).get("message") or "")
    if not message:
        message = str(exc)
    message = _SECRET_RE.sub("[REDACTED]", " ".join(message.split()))
    if len(message) > limit:
        message = message[: limit - 3] + "..."
    head = f"{name} (HTTP {status})" if status else name
    return f"{head}: {message}" if message else head


def error_type(description: str) -> str:
    """The leading exception class name from describe_llm_error output (safe for logs)."""
    return (description or "").split(" ", 1)[0].split(":", 1)[0]
