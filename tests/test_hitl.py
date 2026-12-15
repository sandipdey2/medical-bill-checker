"""Human in the loop: LangGraph interrupt() + checkpointer, resume with a decision (API + in-process)."""

from __future__ import annotations

from billcheck import judge as judge_mod
from billcheck import store
from billcheck.agents import pending_review, resume_with_decision, run_review
from billcheck.schemas import JudgeScores, RubricScore

BILL = (
    "Hospital: Riverside Demo Hospital\n"
    "Code Units Charge Description as billed\n"
    "99213 1 175.00 office visit as billed\n"
    "71045 1 1200.00 chest imaging as billed\n"
    "36415 1 25.00 blood draw as billed\n"
    "36415 1 25.00 blood draw as billed\n"
)


def test_hitl_pauses_on_high_priority_and_dismissal_removes_flags():
    paused = run_review(text=BILL, use_llm=False, hitl=True)
    assert paused["status"] == "awaiting_human"
    tid = paused["thread_id"]
    pending = paused["pending_human"]
    assert pending["stage"] == "flags" and pending["items"]
    assert pending_review(tid)["stage"] == "flags"
    assert not paused.get("letter")  # nothing drafted before the human decides

    dup_line = next(i["line_id"] for i in pending["items"] if "DUPLICATE" in i["flags"])
    final = resume_with_decision(tid, {"approved": True, "dismiss_line_ids": [dup_line], "note": "repeat draw was ordered"})
    assert final["status"] == "accepted" and final["letter"]
    row = next(r for r in final["locked"]["lines"] if r["line_id"] == dup_line)
    assert row["flags"] == [] and row["dismissed_flags"] == ["DUPLICATE"]
    assert final["locked"]["duplicates"] == []
    assert final["human_decision"]["flags"]["approved"] is True
    assert pending_review(tid) is None
    assert store.get_review(tid)["status"] == "accepted"  # history row upserted after resume
    # dismissed flags are not written to long-term memory
    assert all(h["flag"] != "DUPLICATE" for h in store.recall("Riverside Demo Hospital")["hits"])


def test_hitl_reject_stops_before_letter():
    paused = run_review(text=BILL, use_llm=False, hitl=True)
    final = resume_with_decision(paused["thread_id"], {"approved": False, "note": "not my bill"})
    assert final["status"] == "rejected_by_human"
    assert not final.get("letter")


def test_hitl_off_marks_but_does_not_pause():
    result = run_review(text=BILL, use_llm=False, hitl=False)
    assert result["status"] == "accepted"
    assert result["human_decision"]["flags"] == {"required": True, "requested": False}


def test_clean_bill_never_pauses():
    result = run_review(text="Hospital: X\n99213 1 20.00 office visit\n", use_llm=False, hitl=True)
    assert result["status"] in ("accepted", "human_review")
    assert "pending_human" not in result


def test_letter_stage_escalation_accepts_human_edit(monkeypatch):
    monkeypatch.setattr(judge_mod, "evaluate", lambda *a, **k: judge_mod._verdict(
        JudgeScores(**{c: RubricScore(score=2, rationale="weak") for c in (
            "flag_accuracy", "evidence_grounding", "explanation_faithfulness", "letter_clarity", "safety")}),
        "llm_judge").model_dump())
    paused = run_review(text=BILL, use_llm=False, hitl=True)
    tid = paused["thread_id"]
    step2 = resume_with_decision(tid, {"approved": True})
    assert step2["status"] == "awaiting_human" and step2["pending_human"]["stage"] == "letter"
    assert step2["pending_human"]["reason"] == "judge_below_threshold"
    edited = step2["pending_human"]["letter"] + "\n\nReviewed by me."
    final = resume_with_decision(tid, {"approved": True, "letter_override": edited})
    assert final["status"] == "human_approved"
    assert final["letter_source"] == "human_edited" and final["letter"].endswith("Reviewed by me.")
    assert final["human_decision"]["letter"]["edited"] is True


def test_api_hitl_round_trip():
    from fastapi.testclient import TestClient

    from billcheck.api import app

    client = TestClient(app)
    r = client.post("/analyze", json={"text": BILL, "use_llm": False, "hitl": True})
    assert r.status_code == 200 and r.json()["status"] == "awaiting_human"
    tid = r.json()["thread_id"]
    assert client.get(f"/reviews/{tid}/pending").json()["pending_human"]["stage"] == "flags"
    done = client.post(f"/reviews/{tid}/decision", json={"approved": True})
    assert done.status_code == 200 and done.json()["status"] == "accepted"
    assert client.get(f"/reviews/{tid}/pending").status_code == 404
    assert client.post("/reviews/nope/decision", json={"approved": True}).status_code == 404
    assert any(row["review_id"] == tid for row in client.get("/reviews").json()["reviews"])


def test_streamlit_hitl_form_round_trip():
    import sys

    from streamlit.testing.v1 import AppTest

    app = __import__("pathlib").Path(__file__).resolve().parents[1] / "app.py"
    saved_fp = getattr(sys, "_billcheck_code_fingerprint", None)
    saved = {k: v for k, v in sys.modules.items() if k == "billcheck" or k.startswith("billcheck.")}
    try:
        at = AppTest.from_file(str(app), default_timeout=120).run()
        assert not at.exception
        at = next(b for b in at.button if b.label == "Review bill").click().run()
        assert not at.exception
        assert at.session_state["result"]["status"] == "awaiting_human"
        at = next(b for b in at.button if b.label == "Approve and continue").click().run()
        assert not at.exception
        assert at.session_state["result"]["status"] == "accepted"
        assert "Router: lanes and priority" in [s.value for s in at.subheader]
    finally:
        # app.py purges billcheck modules on first load; restore the originals so other tests'
        # monkeypatches still hit the modules the graph uses.
        for name in [m for m in sys.modules if (m == "billcheck" or m.startswith("billcheck.")) and m not in saved]:
            del sys.modules[name]
        sys.modules.update(saved)
        sys._billcheck_code_fingerprint = saved_fp
