"""LangGraph workflow: safety guard, planner, parallel specialists, router, critic, explainer,
human gate, writer, reviewer, LLM judge and escalation (see build_graph for the edges)."""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from .classifier import score_rows
from .config import apply_streamlit_secrets, load_dotenv_if_present, max_revisions
from .extract import Bill
from .reviewer import review as review_letter
from .rules import evaluate_bill
from .safety import inspect
from .schemas import BillState, HumanDecision
from .writer import draft_letter_detailed, template_letter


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
        "extract_bill_self_consistency",
        "lookup_rates_by_code_number",
        "compute_z_scores",
        "apply_ptp_mue_price_rules",
        "score_classifier",
        "rewrite_queries_and_retrieve_billing_rules",
        "route_by_flag_type_and_priority",
        "recall_long_term_memory",
        "critic_review_findings",
        "explain_flags_grounded",
        "human_gate_high_priority",
        "draft_letter_from_locked_table",
        "rule_review",
        "llm_judge_rubric",
        "patient_summary_call_script_payer_letter",
    ]
    use_llm = bool(state.get("use_llm"))
    # Prefer already-redacted text so a PDF is not re-read raw into the LLM.
    text = state.get("redacted_text") or state.get("raw_text") or ""
    from .extract import extract_with_checks

    bill, checks = extract_with_checks(
        text=text or None,
        pdf_path=None if str(text).strip() else (state.get("pdf_path") or None),
        use_llm=use_llm,
    )
    return {"plan": plan, "bill": bill.model_dump(), "extract_checks": checks, "status": "planned"}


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
    # LCEL RunnableBranch: with the LLM, gpt-4o-mini rewrites the flags into 2-4 queries + a HyDE passage,
    # each goes through the LangChain PolicyRetriever (TF-IDF) and the lists are fused (RRF). Without it,
    # flags -> deterministic query -> retriever.
    from .rag import multi_query_retrieve

    out = multi_query_retrieve(dict(rules), k=3, use_llm=bool(state.get("use_llm")))
    return {"rag_findings": {**out, "retriever": "langchain:PolicyRetriever(tfidf)" + ("+multi_query_rrf" if out.get("rewrite") == "llm" else "")}}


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
    # The router builds the locked table; the human gate may have dismissed flags on it.
    locked = state.get("locked") or _build_locked(state)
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
    verdict = review_letter(state.get("letter") or "", locked, passages, use_judge=False)  # LLM judge is its own node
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


# ---------------------------------------------------------------------------------------------
# Router, long-term memory, critic, explainer, human gate
# ---------------------------------------------------------------------------------------------


def triage(state: BillState) -> dict[str, Any]:
    """Router node: build the locked table, recall long-term memory, route by content and priority."""
    from . import store
    from .router import assign_reviewer, llm_triage, route

    locked = _build_locked(state)
    codes = [str(r.get("code")) for r in locked.get("lines") or [] if r.get("flags")]
    if codes:
        recall = store.recall(locked.get("hospital_name"), codes)
    else:
        recall = {"provider_key": store.provider_key(locked.get("hospital_name")), "backend": store.backend(), "hits": []}
    decision = route(locked, recall)
    checks = state.get("extract_checks") or {}
    if checks.get("agree") is False:  # self-consistency: the two extraction samples disagree
        decision.reasons.append("extraction samples disagree (self-consistency check)")
        decision.requires_human = True
    # LLM feature 16: case brief, may only raise priority; then round-robin reviewer assignment
    decision, brief = llm_triage(decision, checks, use_llm=bool(state.get("use_llm")))
    routing = {**decision.model_dump(), "llm_brief": brief, "assigned_reviewer": assign_reviewer(decision)}
    return {"locked": locked, "routing": routing, "memory_recall": recall}


def _route_triage(state: BillState) -> str:
    """Content-based: a clean bill skips the critic and explainer (no LLM spend on nothing)."""
    return "critic" if (state.get("routing") or {}).get("path") == "flagged" else "writer"


def critic_agent(state: BillState) -> dict[str, Any]:
    from .critic import critique

    return {"critic": critique(state.get("locked") or {}, state.get("routing"), state.get("memory_recall"), use_llm=bool(state.get("use_llm")))}


def explainer_agent(state: BillState) -> dict[str, Any]:
    from .explainer import explain

    bill_state = (state.get("bill") or {}).get("state") or ""
    return {"explanations": explain(state.get("locked") or {}, state.get("routing"), use_llm=bool(state.get("use_llm")), state=bill_state)}


def apply_dismissals(locked: dict, line_ids: list[str]) -> dict:
    """Remove flags a human dismissed (kept as dismissed_flags for the audit trail)."""
    ids = {str(i) for i in line_ids or []}
    if not ids:
        return locked
    out = dict(locked)
    lines = []
    for row in locked.get("lines") or []:
        if str(row.get("line_id")) in ids and row.get("flags"):
            row = {**row, "dismissed_flags": list(row.get("flags") or []), "flags": []}
        lines.append(row)
    out["lines"] = lines
    for key in ("ptp", "mue", "duplicates"):
        out[key] = [h for h in locked.get(key) or [] if str(h.get("line_id")) not in ids]
    return out


def _human_items(state: BillState) -> list[dict]:
    routing = state.get("routing") or {}
    critic = state.get("critic") or {}
    verdicts = {(a.get("line_id"), a.get("flag")): a for a in critic.get("assessments") or []}
    expl = {(e.get("line_id"), e.get("flag")): e.get("explanation") for e in (state.get("explanations") or {}).get("items") or []}
    queue = routing.get("queue") or []

    def item(q: dict) -> dict:
        return {
            **q,
            "critic": [verdicts.get((q.get("line_id"), f)) for f in q.get("flags") or []],
            "explanations": [expl.get((q.get("line_id"), f)) for f in q.get("flags") or []],
        }

    picked = [
        item(q) for q in queue
        if q.get("priority") in ("high", "critical")
        or any((verdicts.get((q.get("line_id"), f)) or {}).get("verdict") == "needs_human" for f in q.get("flags") or [])
    ]
    return picked or [item(q) for q in queue]


def human_gate(state: BillState) -> dict[str, Any]:
    """Human-in-the-loop gate before the letter. Pauses the graph (LangGraph interrupt) when the router
    escalated the bill (high/critical priority or large dollar impact) or the critic asked for a person,
    and hitl is on. The reviewer can dismiss false-positive lines or reject the review."""
    routing = state.get("routing") or {}
    critic = state.get("critic") or {}
    needs = bool(routing.get("requires_human") or critic.get("needs_human"))
    if not needs:
        return {"human_decision": {"flags": {"required": False}}}
    if not state.get("hitl"):
        return {"human_decision": {"flags": {"required": True, "requested": False}}}
    payload = {
        "stage": "flags",
        "bill_priority": routing.get("bill_priority"),
        "dollar_impact_total": routing.get("dollar_impact_total"),
        "reasons": (routing.get("reasons") or []) + (["critic asked for a human"] if critic.get("needs_human") else []),
        "items": _human_items(state),
        "instructions": "Approve to draft the letter. List line ids in dismiss_line_ids to drop false-positive flags. approved=false stops the review.",
    }
    # LLM feature 11: a suggested decision for the reviewer (shown, never applied automatically)
    from .hitl_assist import suggest_flags_decision

    payload["suggestion"] = suggest_flags_decision(payload["items"], use_llm=bool(state.get("use_llm")))
    payload["assigned_reviewer"] = routing.get("assigned_reviewer")
    payload["llm_brief"] = (routing.get("llm_brief") or {}).get("summary")
    decision = HumanDecision.model_validate(interrupt(payload) or {})
    record = {"required": True, "requested": True, **decision.model_dump(exclude={"letter_override"})}
    if not decision.approved:
        return {"human_decision": {"flags": record}, "status": "rejected_by_human"}
    return {
        "locked": apply_dismissals(state.get("locked") or {}, decision.dismiss_line_ids),
        "human_decision": {"flags": record},
        "status": "human_approved",
    }


def _route_human(state: BillState) -> str:
    return "finalize" if state.get("status") == "rejected_by_human" else "writer"


def _route_review(state: BillState) -> str:
    status = state.get("status")
    if status == "revise":
        return "writer"
    if status == "human_review":  # rule reviewer hit the revision cap
        return "escalate"
    return "judge"


# ---------------------------------------------------------------------------------------------
# LLM-as-a-judge and escalation
# ---------------------------------------------------------------------------------------------


def judge_node(state: BillState) -> dict[str, Any]:
    """Rubric judge (billcheck.judge). Low score -> revise with the judge's rationale, or escalate at the cap."""
    from .judge import evaluate

    verdict = evaluate(
        state.get("letter") or "",
        state.get("locked") or {},
        rule_review=state.get("review"),
        critic=state.get("critic"),
        explanations=state.get("explanations"),
        use_llm=bool(state.get("use_llm")),
    )
    revisions = int(state.get("revisions") or 0)
    if verdict["passed"]:
        return {"judge": verdict, "status": "accepted", "feedback": ""}
    if revisions >= max_revisions():
        return {"judge": verdict, "status": "escalate", "feedback": ""}
    return {"judge": verdict, "status": "revise", "revisions": revisions + 1, "feedback": verdict.get("feedback") or "judge_below_threshold"}


def _route_judge(state: BillState) -> str:
    status = state.get("status")
    if status == "revise":
        return "writer"
    if status == "escalate":
        return "escalate"
    return "comms"


def escalate(state: BillState) -> dict[str, Any]:
    """The letter failed the rule reviewer or the judge at the revision cap. With hitl a person approves,
    edits or rejects the letter (LangGraph interrupt); without it the case is marked human_review."""
    reason = "judge_below_threshold" if state.get("status") == "escalate" else "reviewer_revision_cap"
    if not state.get("hitl"):
        return {"status": "human_review"}
    review = state.get("review") or {}
    payload = {
        "stage": "letter",
        "reason": reason,
        "letter": state.get("letter") or "",
        "review": {"passed": review.get("passed"), "issues": review.get("issues") or []},
        "judge": {k: (state.get("judge") or {}).get(k) for k in ("scores", "rationales", "mean", "passed", "source")},
        "instructions": "Approve as is, approve with letter_override (edited letter), or approved=false to reject.",
    }
    from .hitl_assist import suggest_letter_note

    payload["suggestion"] = suggest_letter_note(payload["letter"], payload["review"]["issues"], state.get("judge"), use_llm=bool(state.get("use_llm")))
    payload["assigned_reviewer"] = (state.get("routing") or {}).get("assigned_reviewer")
    decision = HumanDecision.model_validate(interrupt(payload) or {})
    human = {**(state.get("human_decision") or {}), "letter": {"requested": True, "reason": reason, **decision.model_dump(exclude={"letter_override"}), "edited": bool((decision.letter_override or "").strip())}}
    if not decision.approved:
        return {"human_decision": human, "status": "rejected_by_human"}
    out: dict[str, Any] = {"human_decision": human, "status": "human_approved"}
    if (decision.letter_override or "").strip():
        from .safety import redact

        locked = state.get("locked") or {}
        letter = redact(decision.letter_override.strip())
        passages = (state.get("rag_findings") or {}).get("passages") or []
        out.update({"letter": letter, "letter_source": "human_edited", "review": review_letter(letter, locked, passages, use_judge=False)})
    return out


def comms_node(state: BillState) -> dict[str, Any]:
    """Patient summary + phone call script (LLM feature 13) and a payer-specific letter variant (10).
    Runs after the letter is accepted (judge pass) or a human approved an escalated letter."""
    if state.get("status") in ("rejected_by_human", "blocked") or not (state.get("letter") or "").strip():
        return {}
    from .comms import build_comms

    return {"comms": build_comms(state.get("locked") or {}, state.get("bill") or {}, state.get("explanations"),
                                 state.get("routing"), use_llm=bool(state.get("use_llm")))}


def finalize(state: BillState) -> dict[str, Any]:
    status = state.get("status") or "accepted"
    return {"status": status}


SPECIALISTS = ("pricing", "classifier", "rag")


def build_graph(checkpointer=None, interrupt_before: list[str] | None = None):
    """Compile the review graph.

    safety_guard -(blocked)-> finalize
    safety_guard -> planner -> rules -> {pricing | classifier | rag} (parallel) -> triage
    triage -(clean bill)-> writer            triage -(flagged)-> critic -> explainer -> human_gate
    human_gate -(approved / not needed)-> writer      human_gate -(rejected)-> finalize
    writer -> reviewer -(revise)-> writer | -(cap)-> escalate | -(accepted)-> judge
    judge -(pass)-> comms | -(low score)-> writer | -(low score at cap)-> escalate -> comms
    comms (patient summary, call script, payer letter; skipped when rejected) -> finalize

    checkpointer (memory.checkpointer()'s PostgresSaver or an InMemorySaver) makes every super-step
    durable per thread_id and is required for the human-in-the-loop interrupts (hitl=True)."""
    graph = StateGraph(BillState)
    graph.add_node("safety_guard", safety_guard)
    graph.add_node("planner", planner)
    graph.add_node("pricing", pricing_agent)
    graph.add_node("rules", rules_agent)
    graph.add_node("classifier", classifier_agent)
    graph.add_node("rag", rag_agent)
    graph.add_node("triage", triage)
    graph.add_node("critic", critic_agent)
    graph.add_node("explainer", explainer_agent)
    graph.add_node("human_gate", human_gate)
    graph.add_node("writer", writer_agent)
    graph.add_node("reviewer", reviewer_agent)
    graph.add_node("judge", judge_node)
    graph.add_node("escalate", escalate)
    graph.add_node("comms", comms_node)
    graph.add_node("finalize", finalize)

    graph.add_edge(START, "safety_guard")
    graph.add_conditional_edges("safety_guard", _route_safety, {"planner": "planner", "finalize": "finalize"})
    # Rules first so rule_findings exist once. Then pricing, classifier and rag run in parallel and
    # fan in to the router (triage).
    graph.add_edge("planner", "rules")
    for name in SPECIALISTS:
        graph.add_edge("rules", name)
        graph.add_edge(name, "triage")
    graph.add_conditional_edges("triage", _route_triage, {"critic": "critic", "writer": "writer"})
    graph.add_edge("critic", "explainer")
    graph.add_edge("explainer", "human_gate")
    graph.add_conditional_edges("human_gate", _route_human, {"writer": "writer", "finalize": "finalize"})
    graph.add_edge("writer", "reviewer")
    graph.add_conditional_edges("reviewer", _route_review, {"writer": "writer", "judge": "judge", "escalate": "escalate"})
    graph.add_conditional_edges("judge", _route_judge, {"writer": "writer", "escalate": "escalate", "comms": "comms"})
    graph.add_edge("escalate", "comms")
    graph.add_edge("comms", "finalize")
    graph.add_edge("finalize", END)
    if checkpointer is None and not interrupt_before:
        return graph.compile()
    return graph.compile(checkpointer=checkpointer, interrupt_before=interrupt_before or None)


# Cached graphs: the plain one (always); one compiled with the Neon PostgresSaver when DATABASE_URL
# is set and reachable; and the human-in-the-loop graph (PostgresSaver, else a process-wide
# InMemorySaver so HITL also works with no database, e.g. on Streamlit Cloud without Neon).
_GRAPHS: dict[Any, Any] = {}
_HITL_SAVER: Any = None


def get_hitl_graph():
    global _HITL_SAVER
    from . import memory

    saver = memory.checkpointer() if memory.available() else None
    key = "hitl_pg" if saver is not None else "hitl_mem"
    if key not in _GRAPHS:
        if saver is None:
            from langgraph.checkpoint.memory import InMemorySaver

            _HITL_SAVER = _HITL_SAVER or InMemorySaver()
            saver = _HITL_SAVER
        _GRAPHS[key] = build_graph(checkpointer=saver)
    return _GRAPHS[key]


def pending_interrupt(graph, thread_id: str) -> dict | None:
    """The payload of the interrupt a thread is paused on, or None."""
    snap = graph.get_state({"configurable": {"thread_id": str(thread_id)}})
    for task in getattr(snap, "tasks", ()) or ():
        for intr in getattr(task, "interrupts", ()) or ():
            return dict(intr.value) if isinstance(intr.value, dict) else {"value": intr.value}
    return None


def _hitl_result(graph, thread_id: str) -> dict:
    snap = graph.get_state({"configurable": {"thread_id": str(thread_id)}})
    result = dict(snap.values or {})
    pending = pending_interrupt(graph, thread_id)
    if pending is not None:
        result["status"] = "awaiting_human"
        result["pending_human"] = pending
    result["thread_id"] = str(thread_id)
    return result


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


# Recent full results (in-process, newest last) so the bill Q&A chat (API / MCP) can talk about a review
# by id. Holds redacted graph state only; never persisted.
_RECENT: dict[str, dict] = {}
_RECENT_MAX = 50


def remember_result(result: dict) -> None:
    rid = str(result.get("review_id") or result.get("thread_id") or "")
    if not rid:
        return
    _RECENT.pop(rid, None)
    _RECENT[rid] = result
    while len(_RECENT) > _RECENT_MAX:
        _RECENT.pop(next(iter(_RECENT)))


def recent_result(review_id: str) -> dict | None:
    return _RECENT.get(str(review_id))


def run_review(
    text: str = "",
    pdf_path: str | None = None,
    use_llm: bool | None = None,
    *,
    route: str = "run_review",
    method: str = "inprocess",
    source: str | None = None,
    thread_id: str | None = None,
    hitl: bool = False,
) -> dict:
    """Run the graph in-process (no FastAPI). Default use_llm follows whether a key is configured.

    Observability (all env-gated, all no-ops without keys): one JSON log line per review to
    stdout and, if configured, Grafana Cloud Loki; LangSmith runs via a redacting client;
    OpenInference spans to Arize AX and/or Phoenix. PHI-like text is redacted before the graph
    starts, so no tracing backend sees the raw bill. route and method only label the log event
    (the MCP server passes route="mcp"); they do not change the graph.

    Memory: with DATABASE_URL / NEON_DATABASE_URL the graph is compiled with a Neon PostgresSaver and
    run as thread thread_id (default: the review id). One metadata-only row goes to the reviews table
    and the final flags go to long-term memory through billcheck.store (SQLAlchemy: Neon when
    configured, local SQLite otherwise). A database failure never fails the review.

    Human in the loop (hitl=True): the graph runs on a checkpointer (Neon, else in-process memory).
    If the router/critic escalate the bill, or the letter fails at the revision cap, the run pauses and
    the result has status="awaiting_human", pending_human (what to decide) and thread_id. Continue it
    with resume_with_decision(thread_id, {...}).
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
    initial: dict[str, Any] = {
        # Redact up front so graph state (and therefore every trace) never holds raw PHI.
        # The safety guard still runs its checks; redaction does not touch injection/advice text.
        "raw_text": redact(text or ""),
        "pdf_path": pdf_path or "",
        "revisions": 0,
        "use_llm": bool(use_llm),
        "hitl": bool(hitl),
        "feedback": "",
        "status": "started",
    }
    cb = _usage_handler()
    config = {"callbacks": [cb] if cb else [], "run_name": "billcheck-graph", "metadata": {"review_id": rid}, "tags": ["billcheck"]}
    from . import memory, store

    tid = None
    if hitl:
        graph = get_hitl_graph()
        tid = str(thread_id or rid)
        initial = _checkpoint_input(initial)
    elif memory.available():
        graph = get_graph(checkpointed=True)
        if getattr(graph, "checkpointer", None) is not None:
            tid = str(thread_id or rid)
            initial = _checkpoint_input(initial)
    else:
        graph = get_graph()
    started = time.perf_counter()
    try:
        with ls_tracing.run_context(), otel_tracing.review_span(rid) as span:
            if tid:
                try:
                    result = graph.invoke(initial, config={**config, "configurable": {"thread_id": tid}})
                    if hitl:
                        result = _hitl_result(graph, tid)
                except Exception as exc:
                    if not _is_db_error(exc):
                        raise
                    memory._mark_down("checkpoint", exc)  # fail soft: rerun without memory (and without HITL)
                    tid = None
                    cb = _usage_handler()
                    config["callbacks"] = [cb] if cb else []
                    result = get_graph().invoke({**initial, "hitl": False}, config=config)
            else:
                result = get_graph().invoke(initial, config=config)
            result = {k: v for k, v in dict(result).items() if not k.startswith("__")}
            usage = _usage_totals(cb)
            latency_ms = int((time.perf_counter() - started) * 1000)
            span.annotate(result, {"latency_ms": latency_ms, **usage})
        event = log_review(result, use_llm=bool(use_llm), request_id=rid, latency_ms=latency_ms, usage=usage, trace_id=span.trace_id, route=route, method=method)
        result["review_id"] = rid
        if tid:
            result["thread_id"] = tid
        store.record_review(event, result, route=source or route, thread_id=tid)
        if result.get("status") != "awaiting_human":
            result["memory_saved"] = store.remember_findings(result, rid)
        remember_result(result)
    finally:
        request_id_var.reset(token)
    return result


def resume_with_decision(thread_id: str, decision: dict | HumanDecision | None = None, *, source: str = "app") -> dict | None:
    """Resume a review paused by human_gate / escalate with a human decision.

    decision: {"approved": bool, "dismiss_line_ids": [...], "note": str, "letter_override": str|None}.
    Returns the new result (possibly awaiting_human again at the letter stage), the final state if the
    thread already finished, or None if the thread is unknown.
    """
    import time

    from langgraph.types import Command

    from . import store
    from .logging_config import log_review

    _init_env()
    graph = get_hitl_graph()
    tid = str(thread_id)
    cfg = {"configurable": {"thread_id": tid}}
    snap = graph.get_state(cfg)
    if not snap or not snap.values:
        return None
    pending = pending_interrupt(graph, tid)
    if pending is None:
        return {**_hitl_result(graph, tid), "review_id": tid}
    d = decision if isinstance(decision, HumanDecision) else HumanDecision.model_validate(decision or {})
    store.record_human_decision(tid, str(pending.get("stage") or "flags"), d.model_dump())
    started = time.perf_counter()
    cb = _usage_handler()
    graph.invoke(Command(resume=d.model_dump()), config={**cfg, "callbacks": [cb] if cb else [], "run_name": "billcheck-graph-resume"})
    result = _hitl_result(graph, tid)
    result["review_id"] = tid
    usage = _usage_totals(cb)
    event = log_review(result, use_llm=bool(result.get("use_llm")), request_id=tid,
                       latency_ms=int((time.perf_counter() - started) * 1000), usage=usage, route="resume")
    store.record_review(event, result, route=source, thread_id=tid, upsert=True)
    if result.get("status") != "awaiting_human":
        result["memory_saved"] = store.remember_findings(result, tid)
    remember_result(result)
    return result


def pending_review(thread_id: str) -> dict | None:
    """What a paused HITL thread is waiting on (None if it is not paused)."""
    return pending_interrupt(get_hitl_graph(), str(thread_id))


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
