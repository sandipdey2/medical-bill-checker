"""Neon memory, offline: no database is contacted. Live checks are in test_memory_neon.py."""

from __future__ import annotations

import json

import pytest

from billcheck import memory
from billcheck.agents import build_graph, get_graph, run_review

PHI_BILL = (
    "Hospital: Riverside Demo Hospital\n"
    "Patient: Jane Q Example\n"
    "MRN: 1234567\n"
    "Phone: (555) 123-4567\n"
    "Code Units Charge Description as billed\n"
    "99213 1 175.00 office visit as billed\n"
    "71045 1 1200.00 chest imaging as billed\n"
)


def test_memory_off_by_default(monkeypatch):
    monkeypatch.delenv("BILLCHECK_MEMORY", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("NEON_DATABASE_URL", raising=False)
    assert memory.database_url() == ""
    assert not memory.configured()
    assert memory.checkpointer() is None
    assert memory.list_reviews() == []
    assert memory.get_review("abc") is None
    assert memory.record_review({"review_id": "x"}, {}, route="app") is False


def test_kill_switch_beats_database_url(monkeypatch):
    monkeypatch.setenv("NEON_DATABASE_URL", "postgresql://u:p@example.invalid/db")
    monkeypatch.setenv("BILLCHECK_MEMORY", "0")
    assert not memory.configured()
    monkeypatch.setenv("BILLCHECK_MEMORY", "1")
    assert memory.database_url().startswith("postgresql://")


def test_plain_graph_has_no_checkpointer():
    assert getattr(build_graph(), "checkpointer", None) is None
    assert getattr(get_graph(), "checkpointer", None) is None
    # With memory off, asking for the checkpointed graph falls back to the plain one.
    assert get_graph(checkpointed=True) is get_graph()


def test_run_review_unchanged_without_db(sample_bill_text):
    result = run_review(text=sample_bill_text, use_llm=False, source="app")
    assert result["status"] in ("accepted", "human_review")
    assert result["review_id"]
    assert "thread_id" not in result


def test_row_is_metadata_only():
    result = run_review(text=PHI_BILL, use_llm=False)
    event = {
        "review_id": "r1", "method": "inprocess", "status": result["status"], "blocked": False,
        "n_lines": 2, "n_flagged": 1, "letter_source": "template", "latency_ms": 12, "tokens_total": 0,
    }
    row = memory.build_row(event, result, route="api", thread_id="r1")
    assert row["route"] == "api" and row["review_id"] == "r1" and row["thread_id"] == "r1"
    blob = json.dumps(row)
    for secret in ("Jane", "Example", "1234567", "555", "office visit", "chest imaging", "Riverside"):
        assert secret not in blob
    assert "line(s)" in row["summary"]
    assert set(row) == set(memory.COLUMNS) - {"created_at"}


def test_unknown_route_is_normalized():
    assert memory.build_row({"review_id": "r"}, {}, route="weird")["route"] == "run_review"


def test_blocked_summary():
    row = memory.build_row({"review_id": "b", "blocked": True, "status": "blocked"}, {"guard_reasons": ["prompt_injection"]}, route="mcp")
    assert row["summary"].startswith("Blocked by the safety guard (prompt_injection)")


def test_flag_counts():
    result = {"locked": {"lines": [{"flags": ["HIGH_ALLOWED_RATIO"]}, {"flags": ["HIGH_ALLOWED_RATIO", "HIGH_ROBUST_Z"]}, {"flags": ["PTP"]}], "gfe": True}}
    assert memory.flag_counts(result) == {"GOOD_FAITH_ESTIMATE": 1, "HIGH_ALLOWED_RATIO": 2, "HIGH_ROBUST_Z": 1, "PTP": 1}


def test_unreachable_db_fails_soft(monkeypatch, sample_bill_text):
    """A bad DATABASE_URL must never break a review: warning, plain graph, no row."""
    pytest.importorskip("psycopg")
    memory.reset()
    monkeypatch.setenv("BILLCHECK_MEMORY", "1")
    monkeypatch.setenv("BILLCHECK_DB_TIMEOUT", "2")
    monkeypatch.setenv("DATABASE_URL", "postgresql://nobody:nothing@127.0.0.1:1/none?connect_timeout=1")
    try:
        result = run_review(text=sample_bill_text, use_llm=False, source="api")
        assert result["status"] in ("accepted", "human_review")
        assert "thread_id" not in result
        assert memory.list_reviews() == []
    finally:
        memory.reset()


def test_checkpointed_state_holds_redacted_text_only():
    """Same graph with an in-memory saver: what a Postgres checkpoint would store has no raw PHI."""
    from langgraph.checkpoint.memory import InMemorySaver

    from billcheck.safety import redact

    graph = build_graph(checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": "t-redact"}}
    graph.invoke({"raw_text": redact(PHI_BILL), "pdf_path": "", "revisions": 0, "use_llm": False, "feedback": "", "status": "started"}, config=cfg)
    blob = json.dumps([dict(s.values) for s in graph.get_state_history(cfg)], default=str)
    for secret in ("Jane Q Example", "1234567", "(555) 123-4567"):
        assert secret not in blob
    assert graph.get_state(cfg).values["status"] in ("accepted", "human_review")


def test_interrupt_and_resume_in_memory():
    from langgraph.checkpoint.memory import InMemorySaver

    saver = InMemorySaver()
    cfg = {"configurable": {"thread_id": "t-resume"}}
    start = {"raw_text": "99213 1 175.00 office visit\n", "pdf_path": "", "revisions": 0, "use_llm": False, "feedback": "", "status": "started"}
    build_graph(checkpointer=saver, interrupt_before=["writer"]).invoke(start, config=cfg)
    graph = build_graph(checkpointer=saver)
    assert graph.get_state(cfg).next == ("writer",)
    graph.invoke(None, config=cfg)
    final = graph.get_state(cfg)
    assert final.next == () and final.values["letter"]
