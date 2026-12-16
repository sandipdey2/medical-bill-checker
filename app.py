"""Streamlit Community Cloud entrypoint.

Runs the LangGraph workflow in-process. Does not start or call the FastAPI service.
Reads OPENAI_API_KEY and OPENAI_BASE_URL from st.secrets, then the environment.
Without a key, the graph uses deterministic regex extraction and a template letter.
"""

from __future__ import annotations

import os
from pathlib import Path

# Copy secrets before the graph reads the environment. Values are never displayed.
def _copy_secrets_to_env() -> None:
    try:
        import streamlit as st
    except Exception:
        return
    names = (
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "OPENAI_API_BASE",
        "OPENAI_MODEL",
        "LANGSMITH_API_KEY",
        "LANGSMITH_PROJECT",
        "ARIZE_SPACE_ID",
        "ARIZE_API_KEY",
        "ARIZE_PROJECT_NAME",
        # Optional Neon Postgres memory (review history + LangGraph checkpoints)
        "DATABASE_URL",
        "NEON_DATABASE_URL",
    )
    for name in names:
        try:
            val = st.secrets.get(name)
        except Exception:
            val = None
        if val and not os.environ.get(name):
            os.environ[name] = str(val)


_copy_secrets_to_env()


def _purge_stale_billcheck_modules() -> None:
    """Drop cached `billcheck` modules when code or model files change on disk.

    Streamlit Cloud pulls a new commit and reruns app.py, but modules already in
    sys.modules (and the compiled LangGraph) stay in memory. A new model file
    paired with old in-memory feature code caused an sklearn n_features
    ValueError. Fingerprinting the package and models forces a clean re-import.
    """
    import sys

    root = Path(__file__).resolve().parent
    parts = []
    for folder, pattern in (("billcheck", "*.py"), ("models", "*")):
        for f in sorted((root / folder).rglob(pattern)):
            try:
                st_ = f.stat()
            except OSError:
                continue
            parts.append(f"{f.relative_to(root)}:{st_.st_mtime_ns}:{st_.st_size}")
    fingerprint = "|".join(parts)
    previous = getattr(sys, "_billcheck_code_fingerprint", None)
    # previous is None with billcheck already imported means an older app.py
    # (without this guard) loaded it, so it may be stale too.
    if previous != fingerprint:
        for name in [m for m in sys.modules if m == "billcheck" or m.startswith("billcheck.")]:
            del sys.modules[name]
    sys._billcheck_code_fingerprint = fingerprint


_purge_stale_billcheck_modules()

import streamlit as st  # noqa: E402

from billcheck.agents import resume_with_decision, run_review  # noqa: E402
from billcheck.config import DISCLAIMER, llm_configured, model_name  # noqa: E402
from billcheck.sample import SAMPLE_BILL_TEXT  # noqa: E402

st.set_page_config(page_title="BillCheck", page_icon="🧾", layout="wide")

EXAMPLE = SAMPLE_BILL_TEXT


def _fmt_money(v):
    if v is None:
        return "—"
    try:
        return f"${float(v):.2f}"
    except (TypeError, ValueError):
        return "—"


st.title("Medical Bill & Insurance Claim Checker")
st.caption("Educational review of itemized bills against CMS geography-and-service rates and official practitioner NCCI edits (code numbers only).")
st.info(DISCLAIMER)

has_key = llm_configured()
with st.sidebar:
    st.header("How this run works")
    if has_key:
        st.success(f"LLM enabled ({model_name()}). Extraction and the letter can use the model.")
        use_llm = st.checkbox("Use gpt-4o-mini when available", value=True)
    else:
        st.warning("No OPENAI_API_KEY: template mode (regex extraction + deterministic letter).")
        use_llm = False
    hitl = st.checkbox(
        "Human-in-the-loop approval",
        value=True,
        help="When the router escalates a bill (high/critical priority or large dollar impact) or the critic asks "
        "for a person, the LangGraph run pauses (interrupt) so you can dismiss false positives or reject before "
        "the letter is drafted. A letter that fails the reviewer/judge at the revision cap also pauses for you.",
    )
    st.markdown(
        "On Streamlit Community Cloud, add `OPENAI_API_KEY` and optional `OPENAI_BASE_URL` "
        "under **App settings → Secrets**. The graph still runs without a key."
    )
    with st.expander("Ask BillCheck (agent mode)"):
        st.caption("gpt-4o-mini calls the LangChain tools (CMS prices, NCCI edits, policy search) to answer. Offline: a deterministic tool router.")
        agent_q = st.text_input("Question", placeholder="Is 80053 billed with 82040 an NCCI pair? What is Medicare's allowed amount for 99214?")
        if st.button("Ask", key="agent_ask") and agent_q.strip():
            from billcheck.tool_agent import agent_query

            with st.spinner("Agent is calling tools…"):
                st.session_state["agent_answer"] = agent_query(agent_q, use_llm=use_llm)
        ans = st.session_state.get("agent_answer")
        if ans:
            st.markdown(ans.get("answer") or "")
            st.caption(f"source: {ans.get('source')} · tools: {', '.join(ans.get('tools_used') or []) or '—'}")
    st.markdown("Rates and NCCI edits come from a committed public CMS extract (no CPT descriptors). Do not paste real patient bills. The prefilled example is fictional.")
    try:
        from billcheck import loki_push, otel_tracing
        from billcheck import tracing as ls_tracing

        _telemetry = (["Loki"] if loki_push.enabled() else []) + [
            t["name"].capitalize() for t in otel_tracing.targets()
        ] + (["LangSmith"] if ls_tracing.wanted() else [])
        st.caption("Telemetry: " + (", ".join(_telemetry) if _telemetry else "off (no keys)") + ". Only redacted text is traced.")
    except Exception:
        pass

tab_text, tab_pdf, tab_img = st.tabs(["Paste a bill", "Upload a PDF", "Photo / scan (gpt-4o-mini vision)"])
text = ""
pdf_path = None
image_bytes = None
image_mime = ""
with tab_text:
    text = st.text_area("Itemized bill text", value=EXAMPLE, height=220)
with tab_pdf:
    uploaded = st.file_uploader("Text-based PDF only (no OCR in this version)", type=["pdf"])
    if uploaded is not None:
        tmp = Path("/tmp") / f"billcheck_{uploaded.name}"
        tmp.write_bytes(uploaded.getvalue())
        pdf_path = str(tmp)
        st.caption(f"Loaded {uploaded.name} ({len(uploaded.getvalue())} bytes).")
with tab_img:
    st.caption("LLM feature: a photo or scan is read by gpt-4o-mini vision, turned into bill text, then reviewed like a pasted bill. "
               "The image itself goes to the LLM provider before redaction is possible: use synthetic bills only.")
    img = st.file_uploader("Bill photo or scan", type=["png", "jpg", "jpeg", "webp"], disabled=not has_key)
    consent = st.checkbox("I understand the image is sent to the LLM provider", value=False, disabled=not has_key)
    if not has_key:
        st.info("Photo intake needs OPENAI_API_KEY.")
    if img is not None and consent:
        image_bytes = img.getvalue()
        image_mime = img.type or "image/png"

if st.button("Review bill", type="primary"):
    if image_bytes:
        from billcheck.vision import review_image

        with st.spinner("Reading the image with gpt-4o-mini vision, then running the review graph…"):
            result = review_image(image_bytes, image_mime, use_llm=True, hitl=hitl, route="app_image")
        st.session_state["result"] = result
        st.session_state["chat"] = []
    elif not (text.strip() or pdf_path):
        st.error("Paste bill text or upload a PDF.")
    else:
        with st.spinner("Running the review graph…"):
            result = run_review(text=text if not pdf_path else "", pdf_path=pdf_path, use_llm=use_llm, source="app", hitl=hitl)
        st.session_state["result"] = result
        st.session_state["chat"] = []

def _recent_reviews_panel() -> None:
    """Review history via the SQLAlchemy store (Neon when DATABASE_URL is set, else local SQLite)."""
    try:
        from billcheck import store

        rows = store.list_reviews(10)
        if not rows:
            return
        label = "Neon Postgres" if store.backend() == "postgresql" else "local SQLite"
        with st.expander(f"Recent reviews ({label} memory, metadata only)"):
            import pandas as pd

            cols = ["created_at", "route", "status", "n_lines", "n_flagged", "letter_source", "latency_ms", "tokens_total", "summary"]
            st.dataframe(pd.DataFrame(rows)[cols], width="stretch", hide_index=True)
            st.caption("Stored: ids, counts, flag names, latency and tokens. Never bill text, names or letters.")
    except Exception:
        pass


def _human_panel(result: dict) -> None:
    """Approve / dismiss / reject a review paused by the LangGraph interrupt."""
    pending = result.get("pending_human") or {}
    tid = result.get("thread_id")
    st.warning(
        "Paused for your decision (human-in-the-loop). "
        + ("High-priority flags need approval before the letter is drafted." if pending.get("stage") == "flags"
           else "The letter did not pass the reviewer/judge within the revision cap.")
    )
    if pending.get("reasons"):
        st.caption("Why: " + "; ".join(str(r) for r in pending["reasons"]))
    if pending.get("assigned_reviewer"):
        st.caption(f"Assigned reviewer (round robin): {pending['assigned_reviewer']}")
    brief_p = pending.get("llm_brief")
    if isinstance(brief_p, dict):
        brief_p = brief_p.get("summary")
    if brief_p:
        st.markdown(f"**Triage brief:** {brief_p}")
    sug = pending.get("suggestion") or {}
    if sug:
        st.info(
            f"Suggestion ({sug.get('source')}) - you decide, nothing is applied automatically: "
            + (f"dismiss {', '.join(sug.get('suggested_dismiss_line_ids') or [])}. " if sug.get("suggested_dismiss_line_ids") else "")
            + (sug.get("suggested_note") or "")
        )
    with st.form(f"hitl_{tid}_{pending.get('stage')}"):
        dismiss: list[str] = []
        letter_override = None
        if pending.get("stage") == "flags":
            import pandas as pd

            items = pending.get("items") or []
            view = [
                {
                    "line": i.get("line_id"),
                    "code": i.get("code"),
                    "flags": ", ".join(i.get("flags") or []),
                    "priority": i.get("priority"),
                    "dollar impact": i.get("dollar_impact"),
                    "seen before": i.get("repeat_hits"),
                    "critic": "; ".join(f"{(c or {}).get('verdict')} ({(c or {}).get('confidence')})" for c in i.get("critic") or []),
                }
                for i in items
            ]
            st.dataframe(pd.DataFrame(view), width="stretch", hide_index=True)
            for i in items:
                for e in i.get("explanations") or []:
                    if e:
                        st.markdown(f"- {e}")
            dismiss = st.multiselect("Dismiss flags on these lines (false positives)", [i.get("line_id") for i in items])
        else:
            judge = pending.get("judge") or {}
            if judge.get("scores"):
                st.write("Judge scores:", judge["scores"])
            if (pending.get("review") or {}).get("issues"):
                st.write("Reviewer issues:", pending["review"]["issues"])
            letter_override = st.text_area("Edit the letter (optional)", value=pending.get("letter") or "", height=260)
        note = st.text_input("Note for the audit trail (optional)", max_chars=500)
        c_ok, c_no = st.columns(2)
        approve = c_ok.form_submit_button("Approve and continue", type="primary")
        reject = c_no.form_submit_button("Reject")
    if approve or reject:
        decision = {"approved": bool(approve), "dismiss_line_ids": dismiss, "note": note}
        if letter_override is not None and letter_override.strip() != (pending.get("letter") or "").strip():
            decision["letter_override"] = letter_override
        with st.spinner("Resuming the review graph…"):
            st.session_state["result"] = resume_with_decision(tid, decision, source="app") or result
        st.rerun()


def _agent_panels(result: dict) -> None:
    """Router, memory, critic, explanations and judge output."""
    routing = result.get("routing") or {}
    if routing:
        st.subheader("Router: lanes and priority")
        st.caption(
            f"Path: {routing.get('path')} · bill priority: {routing.get('bill_priority')} · "
            f"dollar impact: {_fmt_money(routing.get('dollar_impact_total'))} · lanes: {', '.join(routing.get('lanes') or []) or '—'}"
        )
        if routing.get("queue"):
            import pandas as pd

            st.dataframe(
                pd.DataFrame(routing["queue"])[["line_id", "code", "flags", "lanes", "priority", "priority_score", "dollar_impact", "repeat_hits"]],
                width="stretch", hide_index=True,
            )
        brief = routing.get("llm_brief") or {}
        if brief.get("summary"):
            st.markdown(f"**Triage brief ({brief.get('source')}):** {brief['summary']}")
            for q in brief.get("questions_for_reviewer") or []:
                st.markdown(f"- {q}")
        if routing.get("assigned_reviewer"):
            st.caption(f"Assigned reviewer (round robin): {routing['assigned_reviewer']}")
    checks = result.get("extract_checks") or {}
    if checks.get("samples", 0) >= 2:
        if checks.get("agree"):
            st.caption(f"Extraction self-check: two gpt-4o-mini samples agree ({checks.get('n_lines')} lines); regex agrees: {checks.get('regex_agree')}.")
        else:
            st.warning("Extraction self-check: the two gpt-4o-mini samples disagree - " + "; ".join(checks.get("diffs") or []))
    rag = result.get("rag_findings") or {}
    if rag.get("rewrite") == "llm":
        st.caption("Policy search queries (LLM rewrite + HyDE, fused with RRF): " + " | ".join(q[:80] for q in rag.get("queries") or []))
    recall = (result.get("memory_recall") or {}).get("hits") or []
    if recall:
        st.caption(f"Long-term memory: {len(recall)} earlier finding(s) at this provider for these codes ({(result.get('memory_recall') or {}).get('backend')}).")
    critic = result.get("critic") or {}
    if critic.get("assessments"):
        with st.expander(f"Critic agent ({critic.get('source')}): {critic.get('summary')}"):
            st.dataframe(
                critic["assessments"], width="stretch", hide_index=True,
                column_config={"rationale": st.column_config.TextColumn("rationale", width="large")},
            )
            # Tables clip long cell text, so list each rationale in full underneath.
            for a in critic["assessments"]:
                if a.get("rationale"):
                    st.markdown(f"- **{a.get('line_id')} · {a.get('flag')}**: {a['rationale']}")
            if critic.get("error"):
                st.caption(f"LLM critic fell back to rules: {critic['error']}")
    expl = result.get("explanations") or {}
    if expl.get("items"):
        st.subheader(f"Why each line was flagged ({expl.get('source')})")
        for e in expl["items"]:
            st.markdown(f"- **{e.get('line_id')} · {e.get('flag')}**: {e.get('explanation')}")
    judge = result.get("judge") or {}
    if judge.get("scores"):
        with st.expander(f"LLM-as-a-judge ({judge.get('source')}): mean {judge.get('mean')} / 5, {'pass' if judge.get('passed') else 'fail'}"):
            st.dataframe(
                [{"criterion": k, "score": v, "rationale": (judge.get("rationales") or {}).get(k)} for k, v in judge["scores"].items()],
                width="stretch", hide_index=True,
                column_config={"rationale": st.column_config.TextColumn("rationale", width="large")},
            )
            for k, v in (judge.get("rationales") or {}).items():
                if k in judge["scores"] and v:
                    st.markdown(f"- **{k}**: {v}")
    hd = result.get("human_decision") or {}
    if any(isinstance(v, dict) and v.get("requested") for v in hd.values()):
        st.caption("Human decisions: " + "; ".join(
            f"{stage}: {'approved' if v.get('approved') else 'rejected'}" + (f", dismissed {v.get('dismiss_line_ids')}" if v.get("dismiss_line_ids") else "")
            for stage, v in hd.items() if isinstance(v, dict) and v.get("requested")
        ))
    elif (hd.get("flags") or {}).get("required") and not (hd.get("flags") or {}).get("requested"):
        st.info("The router/critic recommend a human look at this bill (human-in-the-loop is off).")


result = st.session_state.get("result")
if not result:
    _recent_reviews_panel()
    st.stop()

if result.get("blocked"):
    st.error(result.get("letter") or "Blocked by the safety guard.")
    _recent_reviews_panel()
    st.stop()

if result.get("status") == "awaiting_human":
    _agent_panels(result)
    _human_panel(result)
    st.stop()

if result.get("status") == "rejected_by_human":
    st.error("You rejected this review; no letter was finalized.")

bill = result.get("bill") or {}
locked = result.get("locked") or {}
review = result.get("review") or {}

c1, c2, c3, c4 = st.columns(4)
c1.metric("Hospital", bill.get("hospital_name") or "—")
c2.metric("Lines", len((bill.get("lines") or [])))
c3.metric("Billed total", _fmt_money(locked.get("billed_total")))
c4.metric("Status", result.get("status") or "—")
st.caption(
    f"Extract: {bill.get('extract_method') or '—'} · "
    f"Letter: {result.get('letter_source') or '—'} · "
    f"Revisions: {result.get('revisions') or 0} · "
    f"Grounding: {review.get('grounding_score', '—')}"
)
_llm_problems = [
    f"{label} fell back to the rule-based path because the gpt-4o-mini call failed: {err}"
    for label, err in (
        ("Extraction", bill.get("extract_error")),
        ("Letter drafting", result.get("letter_error")),
    )
    if err
]
if _llm_problems:
    st.warning(
        "\n\n".join(_llm_problems)
        + "\n\nCheck OPENAI_API_KEY and OPENAI_BASE_URL in the app's secrets. "
        "The figures and flags above do not depend on the LLM."
    )
for note in (result.get("classifier_findings") or {}).get("notes") or []:
    st.caption(note)

st.subheader("Line review")
rows = locked.get("lines") or []
if rows:
    import pandas as pd

    view = []
    for r in rows:
        view.append(
            {
                "line": r.get("line_id"),
                "code": r.get("code"),
                "units": r.get("units"),
                "billed": r.get("billed"),
                "sample cash": r.get("cash"),
                "sample Medicare allowed": r.get("medicare_avg_allowed"),
                "robust z": r.get("robust_z"),
                "classifier P(flag)": r.get("flag_probability"),
                "flags": ", ".join(r.get("flags") or []) or "none",
            }
        )
    st.dataframe(pd.DataFrame(view), width="stretch", hide_index=True)
else:
    st.warning("No line items were extracted. Try the sample format: CODE UNITS CHARGE description.")

if locked.get("ptp") or locked.get("mue") or locked.get("duplicates"):
    st.subheader("Edit checks (CMS practitioner NCCI, code numbers only)")
    if locked.get("ptp"):
        st.write("PTP pairs:", locked["ptp"])
    if locked.get("mue"):
        st.write("MUE unit limits:", locked["mue"])
    if locked.get("duplicates"):
        st.write("Duplicates:", locked["duplicates"])

_agent_panels(result)

st.subheader("Inquiry letter (draft)")
st.text_area("Letter", value=result.get("letter") or "", height=320)
if review and not review.get("passed") and result.get("status") == "human_review":
    st.warning("The revision cap was reached; a template letter was used and the case is marked for human review.")

comms = result.get("comms") or {}
summary = comms.get("patient_summary") or {}
if summary:
    st.subheader(f"A patient-friendly summary ✨ ({summary.get('source')})")
    st.markdown(f"**{summary.get('headline')}**\n\n{summary.get('summary')}")
    c_steps, c_call = st.columns(2)
    with c_steps:
        st.markdown("**Next steps**\n" + "\n".join(f"1. {x}" for x in summary.get("next_steps") or []))
    with c_call:
        st.markdown("**Phone call script**\n" + "\n".join(f"- {x}" for x in summary.get("call_script") or []))
payer_letter = comms.get("payer_letter") or {}
if payer_letter.get("letter"):
    with st.expander(f"Letter to the payer ({(comms.get('payer') or {}).get('payer_type')}, {payer_letter.get('source')})"):
        st.text_area("Payer letter", value=payer_letter["letter"], height=300)

st.subheader("Ask about this bill")
st.caption("Multi-turn Q&A grounded in this review (tool-calling agent with the review's facts; deterministic answers offline).")
chat = st.session_state.setdefault("chat", [])
for turn in chat:
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])
question = st.chat_input("e.g. Why was L2 flagged? What should I ask about the duplicate?")
if question:
    from billcheck.tool_agent import bill_chat

    with st.spinner("Thinking…"):
        ans = bill_chat(result, question, chat, use_llm=use_llm)
    chat.extend([{"role": "user", "content": question}, {"role": "assistant", "content": ans.get("answer") or ""}])
    st.rerun()

passages = (result.get("rag_findings") or {}).get("passages") or locked.get("passages") or []
if passages:
    st.subheader("Retrieved references")
    for p in passages:
        st.markdown(f"- **{p.get('rule_id')}** — [{p.get('source_url')}]({p.get('source_url')})  \n  {p.get('passage')[:280]}…")

st.caption("Flags recommend review only. Sample rates are not a patient's official bill or a commercial allowed amount.")
_recent_reviews_panel()
