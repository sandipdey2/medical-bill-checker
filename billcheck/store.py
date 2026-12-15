"""SQLAlchemy ORM persistence: review history, long-term memory and human decisions.

Backend selection (same database the LangGraph checkpointer uses):
* DATABASE_URL / NEON_DATABASE_URL set (and BILLCHECK_MEMORY not off) -> Neon Postgres through
  SQLAlchemy + psycopg 3 (postgresql+psycopg://, prepared statements off for Neon's PgBouncer).
* otherwise -> a local SQLite file (BILLCHECK_SQLITE_PATH, default .billcheck/billcheck.db in the
  repo, or the temp dir when the repo is read-only). The app works with no database configured.

Tables (created with metadata.create_all, which only creates tables that do not exist yet):
* reviews                     - same columns as the original Neon table in billcheck.memory, so the
                                existing Neon data and the psycopg reader keep working unchanged.
* billcheck_memory_findings   - long-term memory: one row per (provider, code, flag) with how often
                                it was flagged, total dollar impact and when. The router recalls it
                                so a pattern seen before at the same provider is escalated.
* billcheck_hitl_decisions    - audit trail of human approvals/dismissals (no bill text).

PHI: only provider names (institutions), code numbers, flag names, counts and dollar figures are
stored. Never patient names, account numbers, bill text or letters. Every call fails soft.
"""

from __future__ import annotations

import logging
import os
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    Integer,
    Text,
    UniqueConstraint,
    create_engine,
    func,
    select,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from .paths import repo_root

JSONType = JSON().with_variant(JSONB(), "postgresql")
_RETRY_AFTER_S = 60.0
_LOCK = threading.Lock()
_STATE: dict[str, Any] = {"engine": None, "url": None, "down_until": 0.0, "ready": False}


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class ReviewRow(Base):
    """Mirror of the existing Neon reviews table (billcheck.memory.SCHEMA_SQL)."""

    __tablename__ = "reviews"

    review_id: Mapped[str] = mapped_column(Text, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, server_default=func.now(), index=True)
    route: Mapped[str] = mapped_column(Text, nullable=False)
    method: Mapped[str | None] = mapped_column(Text)
    env: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str | None] = mapped_column(Text)
    blocked: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    guard_reasons: Mapped[Any] = mapped_column(JSONType, default=list, nullable=False)
    n_lines: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    n_flagged: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    flags: Mapped[Any] = mapped_column(JSONType, default=dict, nullable=False)
    letter_source: Mapped[str | None] = mapped_column(Text)
    extract_method: Mapped[str | None] = mapped_column(Text)
    revisions: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    use_llm: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    latency_ms: Mapped[int | None] = mapped_column(Integer)
    llm_calls: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    tokens_in: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    tokens_out: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    tokens_total: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    thread_id: Mapped[str | None] = mapped_column(Text)
    summary: Mapped[str | None] = mapped_column(Text)


class MemoryFinding(Base):
    """Long-term memory: a flag pattern seen at a provider across reviews."""

    __tablename__ = "billcheck_memory_findings"
    __table_args__ = (UniqueConstraint("provider_key", "code", "flag", name="uq_memory_provider_code_flag"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    provider_key: Mapped[str] = mapped_column(Text, index=True)
    code: Mapped[str] = mapped_column(Text, index=True)
    flag: Mapped[str] = mapped_column(Text)
    occurrences: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    dollar_impact_total: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    last_priority: Mapped[str | None] = mapped_column(Text)
    first_seen: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    last_seen: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    last_review_id: Mapped[str | None] = mapped_column(Text)


class HumanDecisionRow(Base):
    __tablename__ = "billcheck_hitl_decisions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    thread_id: Mapped[str] = mapped_column(Text, index=True)
    stage: Mapped[str] = mapped_column(Text)
    approved: Mapped[bool] = mapped_column(Boolean, default=True)
    dismissed: Mapped[Any] = mapped_column(JSONType, default=list)
    note: Mapped[str | None] = mapped_column(Text)
    reviewer: Mapped[str | None] = mapped_column(Text)


class CounterRow(Base):
    """Small key -> integer table (round-robin reviewer assignment cursor)."""

    __tablename__ = "billcheck_counters"

    key: Mapped[str] = mapped_column(Text, primary_key=True)
    value: Mapped[int] = mapped_column(Integer, default=0)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


# ---------------------------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------------------------


def _log() -> logging.Logger:
    from .logging_config import configure

    return configure()


def _warn(what: str, exc: BaseException) -> None:
    try:  # exception class only: driver messages can echo host or user names
        _log().warning("store", extra={"event": "store", "status": f"{what}_failed", "exc_type": type(exc).__name__})
    except Exception:
        pass


def enabled() -> bool:
    """Long-term memory kill switch: BILLCHECK_LTM=off disables the store entirely."""
    return os.environ.get("BILLCHECK_LTM", "").strip().lower() not in ("0", "off", "false", "no")


def sqlite_path() -> Path:
    raw = os.environ.get("BILLCHECK_SQLITE_PATH", "").strip()
    if raw:
        return Path(raw)
    folder = repo_root() / ".billcheck"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        probe = folder / ".write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
    except OSError:
        folder = Path(tempfile.gettempdir()) / "billcheck"
        folder.mkdir(parents=True, exist_ok=True)
    return folder / "billcheck.db"


def sqlalchemy_url() -> str:
    """postgresql+psycopg://... when a Postgres URL is configured, else sqlite:///<path>."""
    from .memory import database_url

    url = database_url()
    if url:
        for prefix in ("postgresql+psycopg://", "postgresql://", "postgres://"):
            if url.startswith(prefix):
                return "postgresql+psycopg://" + url[len(prefix):]
        return url
    return f"sqlite:///{sqlite_path().as_posix()}"


def backend() -> str:
    return "postgresql" if sqlalchemy_url().startswith("postgresql") else "sqlite"


def engine():
    """Cached engine for the current URL, or None when disabled or in a recent failure window."""
    if not enabled():
        return None
    url = sqlalchemy_url()
    if time.monotonic() < _STATE["down_until"] and _STATE.get("down_url") == url:
        return None
    with _LOCK:
        if _STATE["engine"] is not None and _STATE["url"] == url:
            return _STATE["engine"]
        if _STATE["engine"] is not None:
            _STATE["engine"].dispose()
        if url.startswith("postgresql"):
            timeout = int(float(os.environ.get("BILLCHECK_DB_TIMEOUT", "10")))
            eng = create_engine(
                url,
                pool_pre_ping=True,  # Neon scales to zero; drop dead connections
                pool_size=2,
                max_overflow=2,
                connect_args={"prepare_threshold": None, "connect_timeout": timeout, "application_name": "billcheck-orm"},
            )
        else:
            eng = create_engine(url, connect_args={"check_same_thread": False})
        _STATE.update({"engine": eng, "url": url, "ready": False})
        return eng


def _ready_engine():
    eng = engine()
    if eng is None:
        return None
    if not _STATE["ready"]:
        try:
            Base.metadata.create_all(eng)  # additive: existing tables (and their rows) are left alone
            _STATE["ready"] = True
        except Exception as exc:
            _mark_down("create_all", exc)
            return None
    return eng


def _mark_down(what: str, exc: BaseException) -> None:
    _STATE["down_until"] = time.monotonic() + _RETRY_AFTER_S
    _STATE["down_url"] = _STATE.get("url")
    _warn(what, exc)


def reset() -> None:
    with _LOCK:
        eng = _STATE.get("engine")
        _STATE.update({"engine": None, "url": None, "down_until": 0.0, "ready": False})
    if eng is not None:
        eng.dispose()


def init_schema() -> dict[str, Any]:
    eng = _ready_engine()
    return {"backend": backend(), "ok": eng is not None, "tables": sorted(Base.metadata.tables)}


# ---------------------------------------------------------------------------------------------
# Reviews
# ---------------------------------------------------------------------------------------------


def _row_dict(obj: Base) -> dict[str, Any]:
    out = {c.key: getattr(obj, c.key) for c in obj.__table__.columns}
    for k, v in list(out.items()):
        if isinstance(v, datetime):
            out[k] = v.isoformat()
    return out


def record_review(event: dict, result: dict, *, route: str, thread_id: str | None = None, upsert: bool = False) -> bool:
    """Insert (or, with upsert, update) one metadata-only history row. Never raises."""
    from .memory import build_row

    eng = _ready_engine()
    if eng is None:
        return False
    try:
        row = build_row(event, result, route=route, thread_id=thread_id)
        if not row["review_id"]:
            return False
        with Session(eng) as session, session.begin():
            existing = session.get(ReviewRow, row["review_id"])
            if existing is None:
                session.add(ReviewRow(**row))
            elif upsert:
                for k, v in row.items():
                    setattr(existing, k, v)
        return True
    except Exception as exc:
        _mark_down("record_review", exc)
        return False


def list_reviews(limit: int = 20) -> list[dict]:
    eng = _ready_engine()
    if eng is None:
        return []
    limit = max(1, min(int(limit or 20), 200))
    try:
        with Session(eng) as session:
            rows = session.scalars(select(ReviewRow).order_by(ReviewRow.created_at.desc()).limit(limit)).all()
            return [_row_dict(r) for r in rows]
    except Exception as exc:
        _mark_down("list_reviews", exc)
        return []


def get_review(review_id: str) -> dict | None:
    eng = _ready_engine()
    if eng is None or not review_id:
        return None
    try:
        with Session(eng) as session:
            row = session.get(ReviewRow, str(review_id))
            return _row_dict(row) if row else None
    except Exception as exc:
        _mark_down("get_review", exc)
        return None


# ---------------------------------------------------------------------------------------------
# Long-term memory
# ---------------------------------------------------------------------------------------------


def provider_key(name: str | None) -> str:
    return " ".join(str(name or "").lower().replace(",", " ").split())[:120]


def recall(provider: str | None, codes: list[str] | None = None, limit: int = 50) -> dict[str, Any]:
    """Past flag patterns for this provider (optionally only these codes). Never raises."""
    key = provider_key(provider)
    out: dict[str, Any] = {"provider_key": key, "backend": backend(), "hits": []}
    eng = _ready_engine()
    if eng is None or not key:
        return out
    try:
        with Session(eng) as session:
            stmt = select(MemoryFinding).where(MemoryFinding.provider_key == key)
            if codes:
                stmt = stmt.where(MemoryFinding.code.in_([str(c) for c in codes]))
            stmt = stmt.order_by(MemoryFinding.occurrences.desc()).limit(limit)
            out["hits"] = [
                {
                    "code": r.code,
                    "flag": r.flag,
                    "occurrences": r.occurrences,
                    "dollar_impact_total": round(float(r.dollar_impact_total or 0.0), 2),
                    "last_priority": r.last_priority,
                    "last_seen": r.last_seen.isoformat() if r.last_seen else None,
                }
                for r in session.scalars(stmt).all()
            ]
    except Exception as exc:
        _mark_down("recall", exc)
    return out


def remember_findings(result: dict, review_id: str) -> int:
    """Upsert one memory row per (provider, code, flag) on the final locked table. Returns rows touched.

    Lines a human dismissed are not remembered (they no longer carry flags in the locked table)."""
    if not result or result.get("blocked"):
        return 0
    locked = result.get("locked") or {}
    key = provider_key(locked.get("hospital_name"))
    if not key:
        return 0
    impact = {q.get("line_id"): float(q.get("dollar_impact") or 0.0) for q in (result.get("routing") or {}).get("queue") or []}
    prio = {q.get("line_id"): q.get("priority") for q in (result.get("routing") or {}).get("queue") or []}
    items = [
        (str(row.get("code") or ""), str(flag), row.get("line_id"))
        for row in locked.get("lines") or []
        for flag in row.get("flags") or []
    ]
    if not items:
        return 0
    eng = _ready_engine()
    if eng is None:
        return 0
    try:
        touched = 0
        with Session(eng) as session, session.begin():
            for code, flag, line_id in items:
                found = session.scalars(
                    select(MemoryFinding).where(
                        MemoryFinding.provider_key == key, MemoryFinding.code == code, MemoryFinding.flag == flag
                    )
                ).first()
                if found is None:
                    found = MemoryFinding(provider_key=key, code=code, flag=flag, occurrences=0, dollar_impact_total=0.0, first_seen=_now())
                    session.add(found)
                found.occurrences = int(found.occurrences or 0) + 1
                found.dollar_impact_total = float(found.dollar_impact_total or 0.0) + impact.get(line_id, 0.0)
                found.last_priority = prio.get(line_id)
                found.last_seen = _now()
                found.last_review_id = str(review_id)
                touched += 1
        return touched
    except Exception as exc:
        _mark_down("remember_findings", exc)
        return 0


def record_human_decision(thread_id: str, stage: str, decision: dict) -> bool:
    eng = _ready_engine()
    if eng is None:
        return False
    try:
        from .safety import redact

        with Session(eng) as session, session.begin():
            session.add(
                HumanDecisionRow(
                    thread_id=str(thread_id),
                    stage=str(stage),
                    approved=bool(decision.get("approved", True)),
                    dismissed=[str(x) for x in decision.get("dismiss_line_ids") or []][:50],
                    note=redact(str(decision.get("note") or ""))[:500],
                    reviewer=str(decision.get("reviewer") or "human")[:64],
                )
            )
        return True
    except Exception as exc:
        _mark_down("record_human_decision", exc)
        return False


def stats() -> dict[str, Any]:
    eng = _ready_engine()
    out: dict[str, Any] = {"backend": backend(), "enabled": enabled(), "reachable": eng is not None}
    if eng is None:
        return out
    try:
        with Session(eng) as session:
            for name, model in (("reviews", ReviewRow), ("memory_findings", MemoryFinding), ("hitl_decisions", HumanDecisionRow)):
                out[name] = session.scalar(select(func.count()).select_from(model))
    except Exception as exc:
        _mark_down("stats", exc)
        out["reachable"] = False
    return out


_LOCAL_COUNTERS: dict[str, int] = {}


def next_counter(key: str) -> int:
    """Atomically increment a named counter and return the value before the increment (0, 1, 2...).

    Persisted in billcheck_counters (Neon or SQLite) so round-robin assignment survives restarts;
    a process-local counter is used when the store is off or unreachable."""
    eng = _ready_engine()
    if eng is not None:
        try:
            with Session(eng) as session, session.begin():
                row = session.get(CounterRow, key, with_for_update=True)
                if row is None:
                    row = CounterRow(key=key, value=0)
                    session.add(row)
                    session.flush()
                current = int(row.value or 0)
                row.value = current + 1
                row.updated_at = _now()
            return current
        except Exception as exc:
            _mark_down("next_counter", exc)
    current = _LOCAL_COUNTERS.get(key, 0)
    _LOCAL_COUNTERS[key] = current + 1
    return current
