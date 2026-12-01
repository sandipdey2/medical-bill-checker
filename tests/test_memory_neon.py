"""Live Neon Postgres memory. Runs only with DATABASE_URL / NEON_DATABASE_URL set (pytest -m neon).

Writes real rows to the configured database: one review row per front-door test and checkpoint
rows for each thread. Offline only (use_llm=False); no OpenAI key needed.
"""

from __future__ import annotations

import json
import os
import uuid

import pytest

pytestmark = pytest.mark.neon

if not (os.environ.get("DATABASE_URL") or os.environ.get("NEON_DATABASE_URL")):
    pytest.skip("DATABASE_URL / NEON_DATABASE_URL not set", allow_module_level=True)
pytest.importorskip("psycopg")
pytest.importorskip("langgraph.checkpoint.postgres")

from billcheck import agents, memory  # noqa: E402

PHI_BILL = (
    "Hospital: Riverside Demo Hospital\n"
    "Patient: Jane Q Example\n"
    "MRN: 7654321\n"
    "Phone: (555) 987-6543\n"
    "Code Units Charge Description as billed\n"
    "99213 1 600.00 office visit as billed\n"
    "80053 1 90.00 lab panel as billed\n"
    "80048 1 70.00 lab panel as billed\n"
)


@pytest.fixture(autouse=True)
def _fresh_memory(monkeypatch):
    monkeypatch.setenv("BILLCHECK_MEMORY", "1")
    memory.reset()
    yield
    memory.reset()


def test_init_and_ping():
    out = memory.init_schema()
    assert out == {"reviews": True, "checkpointer": True}
    assert memory.ping()
    st = memory.stats()
    assert st["reachable"] and st["reviews"] is not None and st["checkpoints"] is not None


def test_review_row_written_and_read_back():
    result = agents.run_review(text=PHI_BILL, use_llm=False, source="api")
    rid = result["review_id"]
    assert result["thread_id"] == rid
    row = memory.get_review(rid)
    assert row is not None, "row not written"
    assert row["route"] == "api" and row["status"] == result["status"] and row["n_lines"] >= 3
    assert row["thread_id"] == rid
    assert any(r["review_id"] == rid for r in memory.list_reviews(20))
    blob = json.dumps(row, default=str)
    for secret in ("Jane", "7654321", "987-6543", "office visit", "Riverside"):
        assert secret not in blob
    print("\nreview row:", json.dumps({k: row[k] for k in ("review_id", "route", "status", "n_lines", "n_flagged", "flags", "summary")}, default=str))


def test_checkpointed_thread_is_redacted_and_inspectable():
    tid = "neon-test-" + uuid.uuid4().hex[:8]
    result = agents.run_review(text=PHI_BILL, use_llm=False, source="mcp", thread_id=tid)
    assert result["thread_id"] == tid
    state = memory.thread_state(tid)
    assert state is not None and state["next"] == [] and state["values"]["status"] == result["status"]
    history = memory.thread_history(tid)
    assert len(history) >= 8  # input + one checkpoint per super-step
    # Read the raw checkpoint rows straight from Postgres: no raw PHI anywhere.
    with memory._pool().connection() as conn:
        rows = conn.execute(
            "SELECT c.checkpoint::text AS c FROM checkpoints c WHERE thread_id = %s UNION ALL "
            "SELECT encode(b.blob, 'escape') FROM checkpoint_blobs b WHERE thread_id = %s",
            (tid, tid),
        ).fetchall()
    blob = " ".join(str(r["c"]) for r in rows)
    assert "[NAME-REDACTED]" in blob or "REDACTED" in blob
    for secret in ("Jane Q Example", "7654321", "987-6543"):
        assert secret not in blob
    print(f"\nthread {tid}: {len(history)} checkpoints, final status {state['values']['status']}")


def test_interrupted_thread_resumes_from_postgres():
    tid = "neon-resume-" + uuid.uuid4().hex[:8]
    from billcheck.safety import redact

    saver = memory.checkpointer()
    assert saver is not None
    start = {"raw_text": redact(PHI_BILL), "pdf_path": "", "revisions": 0, "use_llm": False, "feedback": "", "status": "started"}
    cfg = {"configurable": {"thread_id": tid}}
    # Stop the run before the writer, as if the process died mid-review.
    agents.build_graph(checkpointer=saver, interrupt_before=["writer"]).invoke(start, config=cfg)
    memory.reset()  # drop every in-process handle: the next step must come from Neon
    paused = memory.thread_state(tid)
    assert paused is not None and paused["next"] == ["writer"]
    assert "letter" not in paused["values"]
    final = agents.resume_review(tid)
    assert final is not None and final["letter"] and final["status"] in ("accepted", "human_review")
    assert memory.thread_state(tid)["next"] == []
    print(f"\nthread {tid}: paused before writer, resumed from Neon -> {final['status']}")
