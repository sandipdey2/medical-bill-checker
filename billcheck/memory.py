"""Optional Neon Postgres memory for BillCheck: graph checkpoints and a review-history table.

Off unless DATABASE_URL (or NEON_DATABASE_URL) is set. Without it nothing here connects, nothing
is imported from psycopg, and every front door behaves exactly as before.

Two kinds of memory, both in the same Postgres database:

1. Agent memory (LangGraph checkpointer). `checkpointer()` returns a `PostgresSaver` that
   `billcheck.agents.get_graph(checkpointed=True)` compiles in. Each review is a thread
   (`thread_id`, default = the review id) whose state can be inspected step by step
   (`thread_state`, `thread_history`) or resumed after an interruption (`agents.resume_review`).
   Tables are created by the library's own `setup()`: checkpoints, checkpoint_blobs,
   checkpoint_writes, checkpoint_migrations.

2. Review history (`reviews` table, this module). One row per review from every front door
   (Streamlit app, FastAPI, MCP). Columns are metadata only: ids, timestamps, route, status,
   counts, flag names, letter source, latency, token counts and a summary sentence built from
   those numbers. No bill text, no line descriptions, no letter, no names, no account numbers.

PHI policy: run_review redacts the bill before the graph starts, so checkpoints hold the redacted
text and the outputs derived from it, never the raw bill. The review table never sees any text.

Fail-soft: if the database is unreachable, a warning (exception class only) is logged, the review
runs without a checkpointer and the history row is skipped. A database problem never fails a review.

CLI (reads DATABASE_URL from the environment or .env):
    python -m billcheck.memory init          # create the reviews table + checkpointer tables
    python -m billcheck.memory status        # configured? reachable? row counts
    python -m billcheck.memory list [N]      # last N review rows (metadata only)
    python -m billcheck.memory get REVIEW_ID
"""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
from collections import Counter
from typing import Any

ENV_NAMES = ("DATABASE_URL", "NEON_DATABASE_URL")
TABLE = "reviews"
ROUTES = ("app", "api", "mcp", "run_review")
_RETRY_AFTER_S = 60.0

_LOCK = threading.Lock()
_STATE: dict[str, Any] = {"pool": None, "saver": None, "down_until": 0.0, "schema_ok": False}

SCHEMA_SQL = f"""
CREATE TABLE IF NOT EXISTS {TABLE} (
    review_id      TEXT PRIMARY KEY,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    route          TEXT NOT NULL,
    method         TEXT,
    env            TEXT,
    status         TEXT,
    blocked        BOOLEAN NOT NULL DEFAULT FALSE,
    guard_reasons  JSONB NOT NULL DEFAULT '[]'::jsonb,
    n_lines        INTEGER NOT NULL DEFAULT 0,
    n_flagged      INTEGER NOT NULL DEFAULT 0,
    flags          JSONB NOT NULL DEFAULT '{{}}'::jsonb,
    letter_source  TEXT,
    extract_method TEXT,
    revisions      INTEGER NOT NULL DEFAULT 0,
    use_llm        BOOLEAN NOT NULL DEFAULT FALSE,
    latency_ms     INTEGER,
    llm_calls      INTEGER NOT NULL DEFAULT 0,
    tokens_in      INTEGER NOT NULL DEFAULT 0,
    tokens_out     INTEGER NOT NULL DEFAULT 0,
    tokens_total   INTEGER NOT NULL DEFAULT 0,
    thread_id      TEXT,
    summary        TEXT
);
CREATE INDEX IF NOT EXISTS {TABLE}_created_at_idx ON {TABLE} (created_at DESC);
"""

COLUMNS = (
    "review_id", "created_at", "route", "method", "env", "status", "blocked", "guard_reasons",
    "n_lines", "n_flagged", "flags", "letter_source", "extract_method", "revisions", "use_llm",
    "latency_ms", "llm_calls", "tokens_in", "tokens_out", "tokens_total", "thread_id", "summary",
)


def _log() -> logging.Logger:
    from .logging_config import configure

    return configure()


def _warn(what: str, exc: BaseException) -> None:
    # Exception class only: psycopg messages can echo the host or user name.
    try:
        _log().warning("memory", extra={"event": "memory", "status": f"{what}_failed", "exc_type": type(exc).__name__})
    except Exception:
        pass


def database_url() -> str:
    """The Postgres URL from DATABASE_URL / NEON_DATABASE_URL ('' if unset or disabled)."""
    if os.environ.get("BILLCHECK_MEMORY", "").strip().lower() in ("0", "off", "false", "no"):
        return ""
    for name in ENV_NAMES:
        val = os.environ.get(name, "").strip()
        if val:
            return val
    return ""


def configured() -> bool:
    return bool(database_url())


def available() -> bool:
    """Configured, the driver is installed, and the database is not in a recent failure window."""
    if not configured() or time.monotonic() < _STATE["down_until"]:
        return False
    try:
        import psycopg  # noqa: F401
        import psycopg_pool  # noqa: F401
    except Exception:
        return False
    return True


def _mark_down(what: str, exc: BaseException) -> None:
    _STATE["down_until"] = time.monotonic() + _RETRY_AFTER_S
    _warn(what, exc)


def _pool():
    """Lazily-created small connection pool. Neon's pooled endpoint (PgBouncer, transaction mode)
    does not support server-side prepared statements, so prepare_threshold=None."""
    with _LOCK:
        if _STATE["pool"] is not None:
            return _STATE["pool"]
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool

        pool = ConnectionPool(
            conninfo=database_url(),
            min_size=0,
            max_size=int(os.environ.get("BILLCHECK_DB_POOL_MAX", "4")),
            max_idle=120,
            timeout=float(os.environ.get("BILLCHECK_DB_TIMEOUT", "10")),
            check=ConnectionPool.check_connection,  # Neon scales to zero; drop dead conns
            kwargs={
                "autocommit": True,
                "prepare_threshold": None,
                "row_factory": dict_row,
                "connect_timeout": int(float(os.environ.get("BILLCHECK_DB_TIMEOUT", "10"))),
                "application_name": "billcheck",
            },
            open=True,
            name="billcheck-memory",
        )
        _STATE["pool"] = pool
        return pool


def reset() -> None:
    """Close the pool and forget cached state (tests, or after changing DATABASE_URL)."""
    with _LOCK:
        pool = _STATE.get("pool")
        _STATE.update({"pool": None, "saver": None, "down_until": 0.0, "schema_ok": False})
    if pool is not None:
        try:
            pool.close()
        except Exception:
            pass
    try:
        from . import agents

        agents._GRAPHS.pop(True, None)
        agents._GRAPHS.pop("hitl_pg", None)
    except Exception:
        pass


def ping() -> bool:
    try:
        with _pool().connection() as conn:
            conn.execute("SELECT 1")
        return True
    except Exception as exc:
        _mark_down("ping", exc)
        return False


def init_schema(checkpointer_tables: bool = True) -> dict[str, Any]:
    """Create the reviews table (idempotent) and run the LangGraph checkpointer migrations."""
    with _pool().connection() as conn:
        conn.execute(SCHEMA_SQL)
    _STATE["schema_ok"] = True
    out: dict[str, Any] = {"reviews": True, "checkpointer": False}
    if checkpointer_tables:
        saver = checkpointer(setup=True)
        out["checkpointer"] = saver is not None
    return out


def checkpointer(setup: bool = True):
    """A shared PostgresSaver on the pool, or None if memory is off or the database is down."""
    if not available():
        return None
    if _STATE["saver"] is not None:
        return _STATE["saver"]
    try:
        from langgraph.checkpoint.postgres import PostgresSaver

        saver = PostgresSaver(_pool())
        if setup:
            saver.setup()  # idempotent; creates/migrates checkpoint tables
        _STATE["saver"] = saver
        return saver
    except Exception as exc:
        _mark_down("checkpointer", exc)
        return None


# ---------------------------------------------------------------------------------------------
# Review history
# ---------------------------------------------------------------------------------------------


def flag_counts(result: dict) -> dict[str, int]:
    """Count flag names (e.g. HIGH_ALLOWED_RATIO, PTP) across the locked lines, plus a GFE bill flag."""
    locked = (result or {}).get("locked") or {}
    c: Counter[str] = Counter()
    for row in locked.get("lines") or []:
        for f in row.get("flags") or []:
            c[str(f)] += 1
    if locked.get("gfe"):
        c["GOOD_FAITH_ESTIMATE"] += 1
    return dict(sorted(c.items()))


def summarize(row: dict) -> str:
    """One sentence built only from counts and flag names. Never any bill text."""
    if row.get("blocked"):
        reasons = ", ".join(row.get("guard_reasons") or []) or "policy"
        return f"Blocked by the safety guard ({reasons}); no lines reviewed."
    flags = row.get("flags") or {}
    flag_txt = ", ".join(f"{k}x{v}" for k, v in flags.items()) if flags else "no flags"
    return (
        f"{row.get('n_lines', 0)} line(s), {row.get('n_flagged', 0)} flagged ({flag_txt}); "
        f"letter={row.get('letter_source') or '-'}, status={row.get('status') or '-'}, "
        f"revisions={row.get('revisions', 0)}."
    )


def build_row(event: dict, result: dict, *, route: str, thread_id: str | None = None) -> dict[str, Any]:
    """Map the allow-listed log event (logging_config.review_event) + flag names to a table row."""
    route = route if route in ROUTES else "run_review"
    row: dict[str, Any] = {
        "review_id": str(event.get("review_id") or event.get("request_id") or ""),
        "route": route,
        "method": event.get("method"),
        "env": event.get("env"),
        "status": event.get("status"),
        "blocked": bool(event.get("blocked")),
        "guard_reasons": [str(r) for r in ((result or {}).get("guard_reasons") or [])][:10],
        "n_lines": int(event.get("n_lines") or 0),
        "n_flagged": int(event.get("n_flagged") or 0),
        "flags": flag_counts(result),
        "letter_source": event.get("letter_source"),
        "extract_method": event.get("extract_method"),
        "revisions": int(event.get("revisions") or 0),
        "use_llm": bool(event.get("use_llm")),
        "latency_ms": event.get("latency_ms"),
        "llm_calls": int(event.get("llm_calls") or 0),
        "tokens_in": int(event.get("tokens_in") or 0),
        "tokens_out": int(event.get("tokens_out") or 0),
        "tokens_total": int(event.get("tokens_total") or 0),
        "thread_id": thread_id,
    }
    row["summary"] = summarize(row)
    return row


def record_review(event: dict, result: dict, *, route: str, thread_id: str | None = None) -> bool:
    """Insert one history row. Returns False (and logs a warning) on any failure; never raises."""
    if not available():
        return False
    try:
        row = build_row(event, result, route=route, thread_id=thread_id)
        if not row["review_id"]:
            return False
        if not _STATE["schema_ok"]:
            with _pool().connection() as conn:
                conn.execute(SCHEMA_SQL)
            _STATE["schema_ok"] = True
        cols = [c for c in COLUMNS if c != "created_at"]
        vals = [json.dumps(row[c]) if c in ("flags", "guard_reasons") else row[c] for c in cols]
        sql = (
            f"INSERT INTO {TABLE} ({', '.join(cols)}) VALUES ({', '.join(['%s'] * len(cols))}) "
            "ON CONFLICT (review_id) DO NOTHING"
        )
        with _pool().connection() as conn:
            conn.execute(sql, vals)
        return True
    except Exception as exc:
        _mark_down("record_review", exc)
        return False


def _clean(row: dict) -> dict:
    out = dict(row)
    if out.get("created_at") is not None and hasattr(out["created_at"], "isoformat"):
        out["created_at"] = out["created_at"].isoformat()
    return out


def list_reviews(limit: int = 20) -> list[dict]:
    """Most recent review rows first (metadata only). [] if memory is off or unreachable."""
    if not available():
        return []
    limit = max(1, min(int(limit or 20), 200))
    try:
        with _pool().connection() as conn:
            rows = conn.execute(f"SELECT {', '.join(COLUMNS)} FROM {TABLE} ORDER BY created_at DESC LIMIT %s", (limit,)).fetchall()
        return [_clean(r) for r in rows]
    except Exception as exc:
        _mark_down("list_reviews", exc)
        return []


def get_review(review_id: str) -> dict | None:
    if not available() or not review_id:
        return None
    try:
        with _pool().connection() as conn:
            row = conn.execute(f"SELECT {', '.join(COLUMNS)} FROM {TABLE} WHERE review_id = %s", (str(review_id),)).fetchone()
        return _clean(row) if row else None
    except Exception as exc:
        _mark_down("get_review", exc)
        return None


def stats() -> dict[str, Any]:
    out: dict[str, Any] = {"configured": configured(), "reachable": False}
    if not configured():
        return out
    try:
        with _pool().connection() as conn:
            conn.execute("SELECT 1")
            out["reachable"] = True
            for t in (TABLE, "checkpoints", "checkpoint_writes", "checkpoint_blobs"):
                exists = conn.execute("SELECT to_regclass(%s) AS r", (t,)).fetchone()["r"]
                out[t] = conn.execute(f"SELECT count(*) AS n FROM {t}").fetchone()["n"] if exists else None
            out["threads"] = (
                conn.execute("SELECT count(DISTINCT thread_id) AS n FROM checkpoints").fetchone()["n"]
                if out.get("checkpoints") is not None else None
            )
    except Exception as exc:
        out["error"] = type(exc).__name__
    return out


# ---------------------------------------------------------------------------------------------
# Checkpointed threads
# ---------------------------------------------------------------------------------------------


def _thread_config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": str(thread_id)}}


def thread_state(thread_id: str) -> dict | None:
    """Latest checkpointed state of a review thread: {'values', 'next', 'step'} or None."""
    from .agents import get_graph

    if checkpointer() is None:
        return None
    snap = get_graph(checkpointed=True).get_state(_thread_config(thread_id))
    if not snap or not snap.values:
        return None
    return {"values": dict(snap.values), "next": list(snap.next or ()), "step": (snap.metadata or {}).get("step")}


def thread_history(thread_id: str, limit: int = 50) -> list[dict]:
    """Checkpoint history of a thread, newest first: step, next nodes, which keys each step wrote."""
    from .agents import get_graph

    if checkpointer() is None:
        return []
    out = []
    for snap in get_graph(checkpointed=True).get_state_history(_thread_config(thread_id), limit=limit):
        meta = snap.metadata or {}
        out.append({
            "step": meta.get("step"),
            "source": meta.get("source"),
            "next": list(snap.next or ()),
            "status": (snap.values or {}).get("status"),
            "checkpoint_id": (snap.config or {}).get("configurable", {}).get("checkpoint_id"),
        })
    return out


# ---------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    from .config import load_dotenv_if_present

    load_dotenv_if_present()
    args = list(sys.argv[1:] if argv is None else argv)
    cmd = args[0] if args else "status"
    if not configured():
        print("Memory is off: set DATABASE_URL (or NEON_DATABASE_URL) to a Postgres URL.", file=sys.stderr)
        return 2
    if cmd == "init":
        print(json.dumps(init_schema(), indent=2))
    elif cmd == "status":
        print(json.dumps(stats(), indent=2, default=str))
    elif cmd == "list":
        print(json.dumps(list_reviews(int(args[1]) if len(args) > 1 else 10), indent=2, default=str))
    elif cmd == "get" and len(args) > 1:
        print(json.dumps(get_review(args[1]), indent=2, default=str))
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
