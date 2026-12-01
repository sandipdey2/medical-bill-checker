"""Structured JSON logging (one object per line) for optional shipping to Loki.

Only allow-listed fields are written. Request text, bill lines, letters, and secrets are never logged.
"""

from __future__ import annotations

import contextvars
import json
import logging
import logging.handlers
import os
import re
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

LOGGER_NAME = "billcheck.api"
ALLOWED_FIELDS = (
    "event",
    "request_id",
    "method",
    "route",
    "status",
    "latency_ms",
    "blocked",
    "revisions",
    "letter_source",
    "extract_method",
    "n_lines",
    "n_flagged",
    "use_llm",
    "exc_type",
    "letter_error_type",
    "extract_error_type",
    "review_id",
    "n_bill_flags",
    "llm_calls",
    "tokens_in",
    "tokens_out",
    "tokens_total",
    "trace_id",
    "env",
    "tool",
    "n_results",
)
request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("billcheck_request_id", default="")
_REQUEST_ID_OK = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def new_request_id(incoming: str | None = None) -> str:
    if incoming and _REQUEST_ID_OK.match(incoming):
        return incoming
    return uuid.uuid4().hex[:16]


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        out = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname.lower(),
            "logger": record.name,
            "message": record.getMessage(),
        }
        rid = getattr(record, "request_id", None) or request_id_var.get()
        if rid:
            out["request_id"] = rid
        for key in ALLOWED_FIELDS:
            if key != "request_id" and key in record.__dict__:
                out[key] = record.__dict__[key]
        if record.exc_info and record.exc_info[0] is not None:
            out["exc_type"] = record.exc_info[0].__name__
        return json.dumps(out, separators=(",", ":"), default=str)


def configure() -> logging.Logger:
    log = logging.getLogger(LOGGER_NAME)
    if getattr(log, "_billcheck_configured", False):
        return log
    log.setLevel(os.environ.get("BILLCHECK_LOG_LEVEL", "INFO").upper())
    log.propagate = False
    fmt = JsonFormatter()
    if os.environ.get("BILLCHECK_LOG_JSON", "1") != "0":
        # The MCP stdio transport owns stdout for JSON-RPC, so billcheck.mcp_server sets
        # BILLCHECK_LOG_STREAM=stderr. Everything else keeps the stdout default.
        stream = sys.stderr if os.environ.get("BILLCHECK_LOG_STREAM", "").strip().lower() == "stderr" else sys.stdout
        h = logging.StreamHandler(stream)
        h.setFormatter(fmt)
        log.addHandler(h)
    path = os.environ.get("BILLCHECK_LOG_FILE", "").strip()
    if path:
        try:
            Path(path).expanduser().parent.mkdir(parents=True, exist_ok=True)
            fh = logging.handlers.RotatingFileHandler(
                Path(path).expanduser(), maxBytes=10_000_000, backupCount=3, encoding="utf-8"
            )
            fh.setFormatter(fmt)
            log.addHandler(fh)
        except OSError as exc:
            print(f"billcheck logging: cannot write {path}: {type(exc).__name__}", file=sys.stderr)
    log._billcheck_configured = True  # type: ignore[attr-defined]
    return log


def review_event(
    result: dict,
    use_llm: bool = False,
    request_id: str = "",
    latency_ms: int | None = None,
    usage: dict | None = None,
    trace_id: str = "",
    route: str = "run_review",
    method: str = "inprocess",
) -> dict:
    """Allow-listed review summary. No bill text, line descriptions, letters, names or keys."""
    locked = (result or {}).get("locked") or {}
    bill = (result or {}).get("bill") or {}
    lines = locked.get("lines") or bill.get("lines") or []
    n_flagged = sum(1 for r in (locked.get("lines") or []) if r.get("flags"))
    usage = usage or {}
    rid = request_id or request_id_var.get()
    extra = {
        "event": "review",
        "request_id": rid,
        "review_id": rid,
        "method": method,
        "route": route,
        "status": (result or {}).get("status"),
        "blocked": bool((result or {}).get("blocked")),
        "revisions": int((result or {}).get("revisions") or 0),
        "letter_source": (result or {}).get("letter_source"),
        "extract_method": bill.get("extract_method"),
        "n_lines": len(lines),
        "n_flagged": n_flagged,
        "n_bill_flags": 1 if locked.get("gfe") else 0,
        "use_llm": bool(use_llm),
        "llm_calls": int(usage.get("llm_calls") or 0),
        "tokens_in": int(usage.get("tokens_in") or 0),
        "tokens_out": int(usage.get("tokens_out") or 0),
        "tokens_total": int(usage.get("tokens_total") or 0),
    }
    from .llm_errors import error_type

    # Exception class names only (e.g. "AuthenticationError"); never the message or key.
    if (result or {}).get("letter_error"):
        extra["letter_error_type"] = error_type(result["letter_error"])
    if bill.get("extract_error"):
        extra["extract_error_type"] = error_type(bill["extract_error"])
    if latency_ms is not None:
        extra["latency_ms"] = int(latency_ms)
    if trace_id:
        extra["trace_id"] = trace_id
    from .loki_push import environment

    extra["env"] = environment()
    return extra


def log_review(
    result: dict,
    use_llm: bool = False,
    request_id: str = "",
    latency_ms: int | None = None,
    usage: dict | None = None,
    trace_id: str = "",
    route: str = "run_review",
    method: str = "inprocess",
) -> dict:
    """Write one allow-listed review event to stdout (and the log file) and push it to Loki if configured.

    Used by Streamlit (via run_review), FastAPI, and the MCP server (route="mcp").
    """
    log = configure()
    extra = review_event(
        result, use_llm=use_llm, request_id=request_id, latency_ms=latency_ms, usage=usage, trace_id=trace_id,
        route=route, method=method,
    )
    log.info("review", extra=extra)
    _push("review", extra)
    return extra


def _push(message: str, extra: dict) -> None:
    from . import loki_push

    event = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "level": "info",
        "logger": LOGGER_NAME,
        "message": message,
        **{k: v for k, v in extra.items() if k in ALLOWED_FIELDS},
    }
    try:
        loki_push.push(event)
    except Exception:
        pass


def log_tool_call(
    tool: str,
    status: str,
    latency_ms: int,
    method: str = "mcp",
    n_results: int | None = None,
    exc_type: str = "",
    request_id: str = "",
) -> dict:
    """One allow-listed event per MCP tool call (route="mcp"). Tool arguments and results are never logged."""
    from .loki_push import environment

    log = configure()
    rid = request_id or request_id_var.get() or new_request_id()
    extra: dict = {
        "event": "mcp_tool",
        "request_id": rid,
        "route": "mcp",
        "method": method,
        "tool": str(tool),
        "status": str(status),
        "latency_ms": int(latency_ms),
        "env": environment(),
    }
    if n_results is not None:
        extra["n_results"] = int(n_results)
    if exc_type:
        extra["exc_type"] = str(exc_type)
    log.info("mcp_tool", extra=extra)
    _push("mcp_tool", extra)
    return extra
