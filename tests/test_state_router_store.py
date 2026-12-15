"""Pydantic state schema, router, and the SQLAlchemy store (SQLite fallback). Offline, no LLM."""

from __future__ import annotations

import pathlib
import re

import pytest
from pydantic import ValidationError

from billcheck import store
from billcheck.agents import build_graph, run_review
from billcheck.router import dollar_impact, priority_level, route
from billcheck.schemas import BillState, HumanDecision, JudgeScores, RouteDecision

ROOT = pathlib.Path(__file__).resolve().parents[1]

DUP_BILL = (
    "Hospital: Riverside Demo Hospital\n"
    "Code Units Charge Description as billed\n"
    "99213 1 175.00 office visit as billed\n"
    "71045 1 1200.00 chest imaging as billed\n"
    "36415 1 25.00 blood draw as billed\n"
    "36415 1 25.00 blood draw as billed\n"
)


# ---- Pydantic everywhere ---------------------------------------------------------------------


def test_no_typeddict_left_in_package():
    pat = re.compile(r"(\(TypedDict|import[^\n]*\bTypedDict\b)")
    hits = [p.name for p in (ROOT / "billcheck").rglob("*.py") if pat.search(p.read_text(encoding="utf-8"))]
    assert hits == []


def test_graph_state_schema_is_pydantic():
    graph = build_graph()
    assert graph.builder.state_schema is BillState
    state = BillState(raw_text="x", revisions=1)
    assert state.get("raw_text") == "x" and state["revisions"] == 1
    assert state.get("missing", "d") == "d"
    with pytest.raises(ValidationError):
        BillState(revisions="not-a-number")


def test_human_decision_and_judge_schemas_validate():
    assert HumanDecision.model_validate({}).approved is True
    with pytest.raises(ValidationError):
        HumanDecision(note="x" * 501)
    with pytest.raises(ValidationError):
        JudgeScores.model_validate({k: {"score": 9, "rationale": "r"} for k in (
            "flag_accuracy", "evidence_grounding", "explanation_faithfulness", "letter_clarity", "safety")})


# ---- Router ----------------------------------------------------------------------------------


def _line(lid, code, billed, flags, **ref):
    return {"line_id": lid, "code": code, "billed": billed, "units": 1, "flags": flags, **ref}


def test_clean_bill_takes_fast_path():
    decision = route({"lines": [_line("L1", "99213", 50.0, [])]})
    assert isinstance(decision, RouteDecision)
    assert decision.path == "clean" and decision.queue == [] and decision.bill_priority == "none"
    assert decision.requires_human is False


def test_content_lanes_and_priority_order():
    locked = {
        "lines": [
            _line("L1", "99213", 120.0, ["ABOVE_CASH"], cash=100.0),
            _line("L2", "71045", 1200.0, ["HIGH_ALLOWED_RATIO", "HIGH_ROBUST_Z"], medicare_avg_allowed=8.32),
            _line("L3", "36415", 25.0, ["DUPLICATE"]),
            _line("L4", "J1100", 40.0, ["MUE"]),
        ],
        "mue": [{"line_id": "L4", "units": 4, "mue": 1}],
        "gfe": {"rule_id": "PPDR_THRESHOLD"},
    }
    d = route(locked)
    assert d.path == "flagged"
    assert set(d.lanes) == {"pricing_review", "duplicate_review", "coding_edit_review", "gfe_review"}
    by_id = {q.line_id: q for q in d.queue}
    assert by_id["L4"].lanes == ["coding_edit_review"] and by_id["L4"].dollar_impact == 30.0  # 3 of 4 units over cap
    assert by_id["L1"].priority == "low"
    assert by_id["L2"].priority in ("high", "critical")
    scores = [q.priority_score for q in d.queue]
    assert scores == sorted(scores, reverse=True)  # priority queue
    assert d.requires_human is True and any("dollar impact" in r for r in d.reasons)


def test_long_term_memory_raises_priority():
    locked = {"lines": [_line("L1", "99213", 120.0, ["ABOVE_CASH"], cash=100.0)]}
    first = route(locked).queue[0]
    again = route(locked, {"hits": [{"code": "99213", "flag": "ABOVE_CASH", "occurrences": 3}]}).queue[0]
    assert again.repeat_hits == 3 and again.priority_score > first.priority_score
    assert priority_level(0) == "none" and priority_level(10) == "critical"
    assert dollar_impact(_line("L9", "1", 100.0, ["PTP"]), {}) == 100.0


# ---- SQLAlchemy store: SQLite fallback -------------------------------------------------------


def test_store_falls_back_to_sqlite(tmp_path, monkeypatch):
    monkeypatch.setenv("BILLCHECK_SQLITE_PATH", str(tmp_path / "m.db"))
    store.reset()
    assert store.backend() == "sqlite"
    assert store.sqlalchemy_url().startswith("sqlite:///")
    info = store.init_schema()
    assert info["ok"] and {"reviews", "billcheck_memory_findings", "billcheck_hitl_decisions"} <= set(info["tables"])


def test_orm_reviews_table_matches_neon_columns():
    from billcheck import memory

    assert {c.name for c in store.ReviewRow.__table__.columns} == set(memory.COLUMNS)


def test_store_postgres_url_normalized(monkeypatch):
    monkeypatch.setenv("BILLCHECK_MEMORY", "1")
    monkeypatch.setenv("DATABASE_URL", "postgres://u:p@host.invalid/db?sslmode=require")
    assert store.sqlalchemy_url() == "postgresql+psycopg://u:p@host.invalid/db?sslmode=require"
    assert store.backend() == "postgresql"


def test_run_review_writes_history_and_long_term_memory():
    first = run_review(text=DUP_BILL, use_llm=False, source="app")
    assert first["memory_saved"] > 0
    row = store.get_review(first["review_id"])
    assert row and row["route"] == "app" and row["n_flagged"] >= 1
    assert "Riverside" not in str(row)  # metadata only
    assert any(r["review_id"] == first["review_id"] for r in store.list_reviews(5))

    second = run_review(text=DUP_BILL, use_llm=False, source="app")
    hits = second["memory_recall"]["hits"]
    assert hits and all(h["occurrences"] >= 1 for h in hits)
    assert all(q["repeat_hits"] >= 1 for q in second["routing"]["queue"])
    assert store.stats()["memory_findings"] >= len(hits)


def test_store_survives_restart_and_create_all_is_additive(tmp_path, monkeypatch):
    monkeypatch.setenv("BILLCHECK_SQLITE_PATH", str(tmp_path / "persist.db"))
    store.reset()
    assert store.record_review({"review_id": "keep-me", "status": "accepted"}, {}, route="api")
    store.reset()  # new engine, create_all again on the existing tables
    assert store.get_review("keep-me")["status"] == "accepted"
    assert store.record_review({"review_id": "keep-me", "status": "human_review"}, {}, route="api", upsert=True)
    assert store.get_review("keep-me")["status"] == "human_review"


def test_store_kill_switch(monkeypatch):
    monkeypatch.setenv("BILLCHECK_LTM", "off")
    store.reset()
    assert store.engine() is None
    assert store.recall("Riverside", ["99213"])["hits"] == []
    assert store.record_review({"review_id": "x"}, {}, route="app") is False


def test_unreachable_postgres_fails_soft(monkeypatch):
    pytest.importorskip("psycopg")
    monkeypatch.setenv("BILLCHECK_MEMORY", "1")
    monkeypatch.setenv("BILLCHECK_DB_TIMEOUT", "2")
    monkeypatch.setenv("DATABASE_URL", "postgresql://nobody:nothing@127.0.0.1:1/none")
    store.reset()
    try:
        assert store.record_review({"review_id": "x"}, {}, route="app") is False
        assert store.recall("Riverside", ["99213"])["hits"] == []
    finally:
        store.reset()
