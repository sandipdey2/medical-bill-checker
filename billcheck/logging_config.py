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
        h = logging.StreamHandler(sys.stdout)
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
