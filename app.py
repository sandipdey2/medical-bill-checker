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
    )
    for name in names:
        try:
            val = st.secrets.get(name)
        except Exception:
            val = None
        if val and not os.environ.get(name):
            os.environ[name] = str(val)


_copy_secrets_to_env()

import streamlit as st  # noqa: E402

from billcheck.agents import run_review  # noqa: E402
from billcheck.config import DISCLAIMER, llm_configured, model_name  # noqa: E402

st.set_page_config(page_title="BillCheck", page_icon="🧾", layout="wide")

EXAMPLE = """Hospital: Riverside Demo Hospital
Account: DEMO-1001
Service date: 2026-03-15
Payer: Sample Health Plan
Code Units Charge Description as billed
99213 1 175.00 office visit as billed
71045 1 1200.00 chest imaging as billed
80053 1 90.00 lab panel as billed
36415 1 25.00 blood draw as billed
"""


def _fmt_money(v):
    if v is None:
        return "—"
    try:
        return f"${float(v):.2f}"
    except (TypeError, ValueError):
        return "—"


st.title("Medical Bill & Insurance Claim Checker")
st.caption("Educational review of itemized bills against sample public-style reference rates and coding edits.")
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
    st.markdown(
        "On Streamlit Community Cloud, add `OPENAI_API_KEY` and optional `OPENAI_BASE_URL` "
        "under **App settings → Secrets**. The graph still runs without a key."
    )
    st.markdown("Sample data only — fictional hospitals, no real patient information.")

tab_text, tab_pdf = st.tabs(["Paste a bill", "Upload a PDF"])
text = ""
pdf_path = None
with tab_text:
    text = st.text_area("Itemized bill text", value=EXAMPLE, height=220)
with tab_pdf:
    uploaded = st.file_uploader("Text-based PDF only (no OCR in this version)", type=["pdf"])
    if uploaded is not None:
        tmp = Path("/tmp") / f"billcheck_{uploaded.name}"
        tmp.write_bytes(uploaded.getvalue())
        pdf_path = str(tmp)
        st.caption(f"Loaded {uploaded.name} ({len(uploaded.getvalue())} bytes).")

if st.button("Review bill", type="primary"):
    if not (text.strip() or pdf_path):
        st.error("Paste bill text or upload a PDF.")
    else:
        with st.spinner("Running the review graph…"):
            result = run_review(text=text if not pdf_path else "", pdf_path=pdf_path, use_llm=use_llm)
        st.session_state["result"] = result

result = st.session_state.get("result")
if not result:
    st.stop()

if result.get("blocked"):
    st.error(result.get("letter") or "Blocked by the safety guard.")
    st.stop()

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
    st.dataframe(pd.DataFrame(view), use_container_width=True, hide_index=True)
else:
    st.warning("No line items were extracted. Try the sample format: CODE UNITS CHARGE description.")

if locked.get("ptp") or locked.get("mue") or locked.get("duplicates"):
    st.subheader("Edit checks (illustrative sample tables)")
    if locked.get("ptp"):
        st.write("PTP (illustrative):", locked["ptp"])
    if locked.get("mue"):
        st.write("MUE (illustrative):", locked["mue"])
    if locked.get("duplicates"):
        st.write("Duplicates:", locked["duplicates"])

st.subheader("Inquiry letter (draft)")
st.text_area("Letter", value=result.get("letter") or "", height=320)
if review and not review.get("passed") and result.get("status") == "human_review":
    st.warning("The revision cap was reached; a template letter was used and the case is marked for human review.")

passages = (result.get("rag_findings") or {}).get("passages") or locked.get("passages") or []
if passages:
    st.subheader("Retrieved references")
    for p in passages:
        st.markdown(f"- **{p.get('rule_id')}** — [{p.get('source_url')}]({p.get('source_url')})  \n  {p.get('passage')[:280]}…")

st.caption("Flags recommend review only. Sample rates are not a patient's official bill or a commercial allowed amount.")
