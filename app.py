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

from billcheck.agents import run_review  # noqa: E402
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
    st.markdown(
        "On Streamlit Community Cloud, add `OPENAI_API_KEY` and optional `OPENAI_BASE_URL` "
        "under **App settings → Secrets**. The graph still runs without a key."
    )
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
            result = run_review(text=text if not pdf_path else "", pdf_path=pdf_path, use_llm=use_llm, source="app")
        st.session_state["result"] = result

def _recent_reviews_panel() -> None:
    """Review history from Neon Postgres. Hidden unless DATABASE_URL is configured; never fails the page."""
    try:
        from billcheck import memory

        if not memory.configured():
            return
        with st.expander("Recent reviews (Neon memory, metadata only)"):
            rows = memory.list_reviews(10)
            if not rows:
                st.caption("No reviews stored yet, or the database is unreachable.")
                return
            import pandas as pd

            cols = ["created_at", "route", "status", "n_lines", "n_flagged", "letter_source", "latency_ms", "tokens_total", "summary"]
            st.dataframe(pd.DataFrame(rows)[cols], use_container_width=True, hide_index=True)
            st.caption("Stored: ids, counts, flag names, latency and tokens. Never bill text, names or letters.")
    except Exception:
        pass


result = st.session_state.get("result")
if not result:
    _recent_reviews_panel()
    st.stop()

if result.get("blocked"):
    st.error(result.get("letter") or "Blocked by the safety guard.")
    _recent_reviews_panel()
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
    st.dataframe(pd.DataFrame(view), use_container_width=True, hide_index=True)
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
_recent_reviews_panel()
