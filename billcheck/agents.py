"""LangGraph workflow: safety guard, planner, parallel specialists, writer, reviewer."""

from __future__ import annotations

from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from .classifier import score_rows
from .config import apply_streamlit_secrets, load_dotenv_if_present, max_revisions
from .extract import Bill, extract_bill
from .rag import query_from_flags, retrieve
from .reviewer import review as review_letter
from .rules import evaluate_bill
from .safety import inspect
from .writer import draft_letter_detailed, template_letter


class BillState(TypedDict, total=False):
    raw_text: str
    pdf_path: str
    redacted_text: str
    blocked: bool
    guard_reasons: list[str]
    bill: dict
    plan: list[str]
    price_findings: dict
    rule_findings: dict
    classifier_findings: dict
    rag_findings: dict
    locked: dict
    letter: str
    letter_source: str
    letter_error: str
    review: dict
    revisions: int
    feedback: str
    status: str
    use_llm: bool


def _init_env() -> None:
    load_dotenv_if_present()
    apply_streamlit_secrets()


def safety_guard(state: BillState) -> dict[str, Any]:
    text = state.get("raw_text") or ""
    if state.get("pdf_path") and not text:
        from .extract import extract_text_from_source

        text = extract_text_from_source(pdf_path=state["pdf_path"])
    result = inspect(text)
    out: dict[str, Any] = {
        "redacted_text": result["redacted_text"],
        "blocked": result["blocked"],
        "guard_reasons": result["reasons"],
        "revisions": int(state.get("revisions") or 0),
    }
    if result["blocked"]:
        out["status"] = "blocked"
        out["letter"] = (
            "This request was blocked by the safety guard "
            f"({', '.join(result['reasons']) or 'policy'}). "
            "The tool only reviews itemized bills and does not give medical, legal, or dosing advice.\n\n"
            "This is an educational tool. It does not determine what is owed and does not provide legal advice."
        )
        out["letter_source"] = "refuse"
        out["review"] = {"passed": True, "issues": [], "source": "blocked"}
    return out


def planner(state: BillState) -> dict[str, Any]:
    """ReWOO-style plan. Deterministic (closed tool list); an LLM is not required."""
    plan = [
        "extract_bill",
        "lookup_rates_by_code_number",
        "compute_z_scores",
        "apply_ptp_mue_price_rules",
        "score_classifier",
        "retrieve_billing_rules",
        "draft_letter_from_locked_table",
        "rule_review",
    ]
    use_llm = bool(state.get("use_llm"))
    # Prefer already-redacted text so a PDF is not re-read raw into the LLM.
    text = state.get("redacted_text") or state.get("raw_text") or ""
    bill = extract_bill(
        text=text or None,
        pdf_path=None if str(text).strip() else (state.get("pdf_path") or None),
        use_llm=use_llm,
    )
    return {"plan": plan, "bill": bill.model_dump(), "status": "planned"}


def pricing_agent(state: BillState) -> dict[str, Any]:
    from .rates import lookup_rate, public_description
    from .stats import line_stats

    bill = Bill.model_validate(state["bill"])
    rows = []
    for ln in bill.lines:
        rate = lookup_rate(ln.code, hospital_name=bill.hospital_name, state=getattr(bill, "state", "") or "") or {}
        stats = line_stats(ln.code, ln.charge)
        rows.append(
            {
                "line_id": ln.line_id,
                "code": ln.code,
                "public_description": public_description(ln.code),
                "description_as_billed": ln.description_as_billed,
                "rate": {k: rate.get(k) for k in (
                    "hospital_id", "hospital_name", "gross", "cash", "min_negotiated",
                    "max_negotiated", "medicare_avg_submitted", "medicare_avg_allowed",
                    "medicare_avg_paid", "geography", "year", "source",
                ) if rate},
                "stats": stats,
            }
        )
    return {"price_findings": {"lines": rows}}


def rules_agent(state: BillState) -> dict[str, Any]:
    bill = Bill.model_validate(state["bill"])
    return {"rule_findings": evaluate_bill(bill)}


def classifier_agent(state: BillState) -> dict[str, Any]:
    rules = state.get("rule_findings")
    if not rules:
        raise RuntimeError("classifier requires rule_findings computed by the rules node")
    bill_state = ((state.get("bill") or {}).get("state") or "")
    notes: list[str] = []
    scored = score_rows(rules, state=bill_state, notes=notes)
    return {"classifier_findings": {"lines": scored, "model": "StandardScaler+LogisticRegression", "notes": notes}}


def rag_agent(state: BillState) -> dict[str, Any]:
    rules = state.get("rule_findings")
    if not rules:
        raise RuntimeError("rag requires rule_findings computed by the rules node")
    query = query_from_flags(rules)
    passages = retrieve(query, k=3)
    return {"rag_findings": {"query": query, "passages": passages}}


def _build_locked(state: BillState) -> dict:
    bill = state.get("bill") or {}
    rules = state.get("rule_findings") or {}
    passages = (state.get("rag_findings") or {}).get("passages") or []
    scored = {r["line_id"]: r for r in (state.get("classifier_findings") or {}).get("lines") or []}
    priced = {r["line_id"]: r for r in (state.get("price_findings") or {}).get("lines") or []}
    locked_lines = []
    for row in rules.get("line_results") or []:
        price = priced.get(row.get("line_id")) or {}
        # Pricing agent is the source of dollar strings and z-scores in the locked table.
        rate = (price.get("rate") if price else None) or row.get("rate") or {}
        stats = (price.get("stats") if price else None) or row.get("stats") or {}
        locked_lines.append(
            {
                "line_id": row.get("line_id"),
                "code": row.get("code"),
                "units": row.get("units"),
                "billed": row.get("billed"),
                "flags": row.get("flags") or [],
                "cash": (rate or {}).get("cash"),
                "gross": (rate or {}).get("gross"),
                "min_negotiated": (rate or {}).get("min_negotiated"),
                "max_negotiated": (rate or {}).get("max_negotiated"),
                "medicare_avg_allowed": (rate or {}).get("medicare_avg_allowed"),
                "medicare_avg_submitted": (rate or {}).get("medicare_avg_submitted"),
                "medicare_avg_paid": (rate or {}).get("medicare_avg_paid"),
                "year": (rate or {}).get("year"),
                "geography": (rate or {}).get("geography"),
                "robust_z": stats.get("robust_z_vs_submitted") or stats.get("robust_z"),
                "flag_probability": (scored.get(row.get("line_id")) or {}).get("flag_probability"),
                "description_as_billed": (price.get("description_as_billed") or next(
                    (ln.get("description_as_billed") for ln in (bill.get("lines") or []) if ln.get("line_id") == row.get("line_id")),
                    "",
                )),
            }
        )
    return {
        "bill_id": bill.get("bill_id"),
        "hospital_name": bill.get("hospital_name"),
        "service_date": bill.get("service_date"),
        "billed_total": rules.get("billed_total"),
        "lines": locked_lines,
        "ptp": rules.get("ptp") or [],
        "mue": rules.get("mue") or [],
        "duplicates": rules.get("duplicates") or [],
        "gfe": rules.get("gfe"),
        "passages": passages,
        "extract_method": bill.get("extract_method"),
    }


def writer_agent(state: BillState) -> dict[str, Any]:
    locked = _build_locked(state)
    feedback = state.get("feedback") or ""
    previous = (state.get("letter") or "") if feedback else ""
    letter, source, error = draft_letter_detailed(
        locked,
        feedback=feedback,
        use_llm=state.get("use_llm"),
        previous_letter=previous,
    )
    return {"locked": locked, "letter": letter, "letter_source": source, "letter_error": error}


def reviewer_agent(state: BillState) -> dict[str, Any]:
    locked = state.get("locked") or _build_locked(state)
    passages = (state.get("rag_findings") or {}).get("passages") or []
    verdict = review_letter(state.get("letter") or "", locked, passages, use_judge=bool(state.get("use_llm")))
    revisions = int(state.get("revisions") or 0)
    if verdict["passed"]:
        return {"review": verdict, "status": "accepted", "feedback": ""}
    if revisions >= max_revisions():
        letter = template_letter(locked, feedback="; ".join(verdict.get("issues") or []))
        return {
            "review": {**verdict, "capped": True},
            "letter": letter,
            "letter_source": "template_capped",
            "status": "human_review",
            "feedback": "",
        }
    return {
        "review": verdict,
        "status": "revise",
        "revisions": revisions + 1,
        "feedback": "; ".join(verdict.get("issues") or []),
    }


def _route_safety(state: BillState) -> str:
    return "finalize" if state.get("blocked") else "planner"


def _route_review(state: BillState) -> str:
    return "writer" if state.get("status") == "revise" else "finalize"


def finalize(state: BillState) -> dict[str, Any]:
    status = state.get("status") or "accepted"
    return {"status": status}


def build_graph(checkpointer=None, interrupt_before: list[str] | None = None):
    """Compile the review graph. `checkpointer` (e.g. memory.checkpointer()'s PostgresSaver) makes
    every super-step durable per thread_id; None keeps the original in-memory, stateless graph."""
    graph = StateGraph(BillState)
    graph.add_node("safety_guard", safety_guard)
    graph.add_node("planner", planner)
    graph.add_node("pricing", pricing_agent)
    graph.add_node("rules", rules_agent)
    graph.add_node("classifier", classifier_agent)
    graph.add_node("rag", rag_agent)
    graph.add_node("writer", writer_agent)
    graph.add_node("reviewer", reviewer_agent)
    graph.add_node("finalize", finalize)

    graph.add_edge(START, "safety_guard")
    graph.add_conditional_edges("safety_guard", _route_safety, {"planner": "planner", "finalize": "finalize"})
    # Rules first so rule_findings exist once. Then pricing, classifier, and
    # rag run in parallel (same path length) and fan in to the writer.
    graph.add_edge("planner", "rules")
    graph.add_edge("rules", "pricing")
    graph.add_edge("rules", "classifier")
    graph.add_edge("rules", "rag")
    graph.add_edge("pricing", "writer")
    graph.add_edge("classifier", "writer")
    graph.add_edge("rag", "writer")
    graph.add_edge("writer", "reviewer")
    graph.add_conditional_edges("reviewer", _route_review, {"writer": "writer", "finalize": "finalize"})
    graph.add_edge("finalize", END)
    if checkpointer is None and not interrupt_before:
        return graph.compile()
    return graph.compile(checkpointer=checkpointer, interrupt_before=interrupt_before or None)


# Two cached graphs: the plain one (always) and, when DATABASE_URL is set and reachable, one compiled
# with the Neon PostgresSaver. Without a database get_graph(checkpointed=True) is the plain graph.
_GRAPHS: dict[bool, Any] = {}


def get_graph(checkpointed: bool = False):
    if checkpointed:
        if True not in _GRAPHS:
            from . import memory

            saver = memory.checkpointer()
            if saver is None:
                return get_graph(False)
            _GRAPHS[True] = build_graph(checkpointer=saver)
        return _GRAPHS[True]
    if False not in _GRAPHS:
        _GRAPHS[False] = build_graph()
    return _GRAPHS[False]


def _is_db_error(exc: BaseException) -> bool:
    mod = type(exc).__module__ or ""
    return mod.startswith(("psycopg", "psycopg_pool"))


def _checkpoint_input(initial: dict) -> dict:
    """Make sure a checkpointed thread never stores a raw bill: a PDF is read and redacted here, so
    the thread holds redacted text instead of a file path. raw_text is already redacted."""
    from .safety import redact

    pdf = initial.get("pdf_path") or ""
    if pdf and not str(initial.get("raw_text") or "").strip():
        try:
            from .extract import extract_text_from_source

            text = redact(extract_text_from_source(pdf_path=pdf) or "")
        except Exception:
            text = ""
        if text.strip():
            return {**initial, "raw_text": text, "pdf_path": ""}
    return initial


def _usage_totals(cb) -> dict:
    """Sum token usage captured by langchain's UsageMetadataCallbackHandler (gpt-4o-mini only)."""
    meta = getattr(cb, "usage_metadata", None) or {}
    out = {"llm_calls": 0, "tokens_in": 0, "tokens_out": 0, "tokens_total": 0}
    for m in meta.values():
        out["tokens_in"] += int(m.get("input_tokens") or 0)
        out["tokens_out"] += int(m.get("output_tokens") or 0)
        out["tokens_total"] += int(m.get("total_tokens") or 0)
    out["llm_calls"] = int(getattr(cb, "llm_calls", 0) or 0)
    return out


def _usage_handler():
    try:
        from langchain_core.callbacks import UsageMetadataCallbackHandler
    except Exception:  # pragma: no cover - older langchain-core
        return None

    class _Counting(UsageMetadataCallbackHandler):
        llm_calls = 0

        def on_llm_end(self, response, **kwargs):  # type: ignore[override]
            self.llm_calls += 1
            return super().on_llm_end(response, **kwargs)

    return _Counting()


def run_review(
    text: str = "",
    pdf_path: str | None = None,
    use_llm: bool | None = None,
    *,
    route: str = "run_review",
    method: str = "inprocess",
    source: str | None = None,
    thread_id: str | None = None,
) -> dict:
    """Run the graph in-process (no FastAPI). Default use_llm follows whether a key is configured.

    Observability (all env-gated, all no-ops without keys): one JSON log line per review to
    stdout and, if configured, Grafana Cloud Loki; LangSmith runs via a redacting client;
    OpenInference spans to Arize AX and/or Phoenix. PHI-like text is redacted before the graph
    starts, so no tracing backend sees the raw bill. `route` and `method` only label the log event
    (the MCP server passes route="mcp"); they do not change the graph.

    Memory (only when DATABASE_URL / NEON_DATABASE_URL is set; see billcheck.memory): the graph is
    compiled with a Neon PostgresSaver and run as thread `thread_id` (default: the review id), and
    one metadata-only row goes to the `reviews` table. `source` names the front door for that row
    ("app", "api", "mcp"; defaults to route). A database failure never fails the review: it falls
    back to the plain graph and skips the row. The result carries `review_id` (and `thread_id` when
    checkpointed).
    """
    import time

    _init_env()
    from . import otel_tracing
    from . import tracing as ls_tracing
    from .config import llm_configured
    from .logging_config import configure, log_review, new_request_id, request_id_var
    from .safety import redact

    configure()
    ls_tracing.configure()
    otel_tracing.configure()
    # Reuse a caller's request id (FastAPI middleware, MCP tool wrapper) so its log lines and the
    # review event correlate; otherwise mint a new one.
    rid = new_request_id(request_id_var.get() or None)
    token = request_id_var.set(rid)
    if use_llm is None:
        use_llm = llm_configured()
    initial: BillState = {
        # Redact up front so graph state (and therefore every trace) never holds raw PHI.
        # The safety guard still runs its checks; redaction does not touch injection/advice text.
        "raw_text": redact(text or ""),
        "pdf_path": pdf_path or "",
        "revisions": 0,
        "use_llm": bool(use_llm),
        "feedback": "",
        "status": "started",
    }
    cb = _usage_handler()
    config = {"callbacks": [cb] if cb else [], "run_name": "billcheck-graph", "metadata": {"review_id": rid}, "tags": ["billcheck"]}
    from . import memory

    tid = None
    if memory.available():
        graph = get_graph(checkpointed=True)
        if getattr(graph, "checkpointer", None) is not None:
            tid = str(thread_id or rid)
            initial = _checkpoint_input(initial)  # type: ignore[assignment]
    else:
        graph = get_graph()
    started = time.perf_counter()
    try:
        with ls_tracing.run_context(), otel_tracing.review_span(rid) as span:
            if tid:
                try:
                    result = graph.invoke(initial, config={**config, "configurable": {"thread_id": tid}})
                except Exception as exc:
                    if not _is_db_error(exc):
                        raise
                    memory._mark_down("checkpoint", exc)  # fail soft: rerun without memory
                    tid = None
                    cb = _usage_handler()
                    config["callbacks"] = [cb] if cb else []
                    result = get_graph().invoke(initial, config=config)
            else:
                result = get_graph().invoke(initial, config=config)
            usage = _usage_totals(cb)
            latency_ms = int((time.perf_counter() - started) * 1000)
            span.annotate(result, {"latency_ms": latency_ms, **usage})
        event = log_review(result, use_llm=bool(use_llm), request_id=rid, latency_ms=latency_ms, usage=usage, trace_id=span.trace_id, route=route, method=method)
        result = dict(result)
        result["review_id"] = rid
        if tid:
            result["thread_id"] = tid
        if memory.configured():
            memory.record_review(event, result, route=source or route, thread_id=tid)
    finally:
        request_id_var.reset(token)
    return result


def resume_review(thread_id: str) -> dict | None:
    """Continue a checkpointed review thread from its last saved step (no-op if it already finished).

    Returns the thread's final state, or None when memory is off or the thread does not exist.
    """
    from . import memory

    if memory.checkpointer() is None:
        return None
    graph = get_graph(checkpointed=True)
    cfg = {"configurable": {"thread_id": str(thread_id)}}
    snap = graph.get_state(cfg)
    if not snap or not snap.values:
        return None
    if snap.next:
        graph.invoke(None, config=cfg)
    return dict(graph.get_state(cfg).values)
