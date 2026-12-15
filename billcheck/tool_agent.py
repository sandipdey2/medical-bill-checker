"""Tool-calling agents (LLM features 12 and 14), built with LangGraph's prebuilt ReAct agent.

* agent_query (14, "agent mode"): a free-form question about codes, prices, NCCI edits or billing
  policy. gpt-4o-mini decides which LangChain @tools to call (lookup_price, check_ncci, search_policy),
  reads the results and answers. Exposed by the API (POST /agent) and the MCP server (ask_billcheck).
* bill_chat (12): multi-turn Q&A about one finished review. Same agent, plus a per-review tool
  (get_review_facts) that returns the locked table rows, flags, explanations and judge verdict.
  Exposed in the Streamlit app (chat box under a review), the API (POST /reviews/{id}/chat) and MCP.

Guardrails: the question goes through the safety guard first (prompt injection, diagnosis or dosing
requests are refused); the step count is capped (params llm_features.agent_max_steps); answers with a
forbidden phrase, or (for bill chat) a dollar amount that is not in the locked table, are replaced by
the deterministic answer. Offline, a deterministic tool router answers from the same tools.
"""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import StructuredTool

from .config import DISCLAIMER, FORBIDDEN_PHRASES

CODE_RE = re.compile(r"\b([A-Z]\d{4}|\d{5})\b")
LINE_RE = re.compile(r"\bL\d{1,3}\b")

AGENT_SYSTEM = (
    "You are BillCheck's research assistant for US medical billing. Use the tools to look up CMS reference "
    "prices (lookup_price), NCCI procedure-to-procedure pairs and medically-unlikely-edit unit caps "
    "(check_ncci), and paraphrased public billing rules (search_policy). Call tools before answering any "
    "factual question; quote numbers exactly as the tools return them and say which tool/rule they came "
    "from. Code numbers only: do not invent official CPT descriptors. Never say anyone was overcharged or "
    "that something is fraud; never give legal, medical or dosing advice. Keep answers under 180 words."
)

CHAT_SYSTEM = AGENT_SYSTEM + (
    " You are answering questions about ONE reviewed bill. Call get_review_facts first to read the review "
    "(lines, flags, reference amounts, explanations). Only use dollar amounts that appear in get_review_facts. "
    "A flag means a line is worth asking the provider about, not an error."
)


def _max_steps() -> int:
    from .llm import feature_cfg

    try:
        return max(1, min(int(feature_cfg().get("agent_max_steps") or 6), 12))
    except (TypeError, ValueError):
        return 6


def build_agent(tools: list, system: str, model=None):
    """LangGraph prebuilt ReAct agent: gpt-4o-mini bound to LangChain tools."""
    from langgraph.prebuilt import create_react_agent

    from .llm import chat_model

    return create_react_agent(model or chat_model(), tools, prompt=system)


def _bad(text: str) -> bool:
    low = (text or "").lower()
    return any(p in low for p in FORBIDDEN_PHRASES) or "overcharg" in low


def _history_messages(history: list[dict] | None) -> list:
    out = []
    for turn in (history or [])[-6:]:
        role, content = str(turn.get("role") or ""), str(turn.get("content") or "")[:2000]
        if role == "user":
            out.append(HumanMessage(content))
        elif role == "assistant":
            out.append(AIMessage(content))
    return out


def _run(agent, messages: list, name: str) -> tuple[str, list[str]]:
    from .llm import run_config

    res = agent.invoke({"messages": messages}, config=run_config(name, recursion_limit=2 * _max_steps() + 1))
    msgs = res.get("messages") or []
    tools_used = [m.name for m in msgs if getattr(m, "type", "") == "tool" and getattr(m, "name", None)]
    final = next((m for m in reversed(msgs) if getattr(m, "type", "") == "ai" and str(m.content).strip()), None)
    return (str(final.content).strip() if final is not None else ""), tools_used


def _guard(question: str) -> dict | None:
    from .safety import inspect

    g = inspect(question or "")
    if g["blocked"]:
        return {"answer": "I can only help with questions about itemized bills, codes, reference prices and billing rules. "
                          "I can't give medical, legal or dosing advice.", "source": "refused", "reasons": g["reasons"], "tools_used": []}
    return None


# ---- 14: agent mode ------------------------------------------------------------------------


def deterministic_agent_answer(question: str) -> dict[str, Any]:
    from .tools import check_ncci, lookup_price, search_policy

    codes = list(dict.fromkeys(CODE_RE.findall((question or "").upper())))[:6]
    parts, used = [], []
    for code in codes:
        p = lookup_price.invoke({"code": code})
        used.append("lookup_price")
        rate = p.get("rate") or {}
        if p.get("found") and rate.get("medicare_avg_allowed") is not None:
            parts.append(f"{code}: CMS Medicare average allowed {float(rate['medicare_avg_allowed']):.2f} USD ({rate.get('year')} {rate.get('geography')}).")
        else:
            parts.append(f"{code}: no CMS reference row in the sample.")
    if len(codes) >= 2:
        n = check_ncci.invoke({"codes": codes})
        used.append("check_ncci")
        parts.append(f"NCCI: {len(n.get('ptp') or [])} PTP pair(s), {len(n.get('mue') or [])} MUE hit(s) for these codes at 1 unit each.")
    pol = search_policy.invoke({"query": question or "billing review", "k": 1})
    used.append("search_policy")
    if pol:
        parts.append(f"Related rule {pol[0].get('rule_id')}: {str(pol[0].get('passage'))[:240]} ({pol[0].get('source_url')})")
    return {"answer": " ".join(parts) or "Ask about a code number, a price or an NCCI edit.", "source": "deterministic", "tools_used": used}


def agent_query(question: str, *, use_llm: bool = False, agent=None) -> dict[str, Any]:
    from .llm import use_feature
    from .safety import redact
    from .tools import LANGCHAIN_TOOLS

    question = redact(str(question or "")[:2000])
    refused = _guard(question)
    if refused:
        return refused
    if not use_feature("agent", use_llm, agent):
        return deterministic_agent_answer(question)
    try:
        answer, used = _run(agent or build_agent(LANGCHAIN_TOOLS, AGENT_SYSTEM), [HumanMessage(question)], "agent_query")
    except Exception as exc:
        from .llm_errors import describe_llm_error

        return {**deterministic_agent_answer(question), "source": "deterministic_fallback", "error": describe_llm_error(exc)}
    if not answer or _bad(answer):
        return {**deterministic_agent_answer(question), "source": "deterministic_fallback", "error": "empty_or_forbidden"}
    return {"answer": answer, "source": "llm_agent", "tools_used": used}


# ---- 12: bill Q&A chat ---------------------------------------------------------------------


def review_facts(result: dict, line_id: str = "") -> dict[str, Any]:
    locked = result.get("locked") or {}
    lines = locked.get("lines") or []
    if line_id:
        lines = [r for r in lines if str(r.get("line_id")).upper() == str(line_id).upper()]
    keep = ("line_id", "code", "units", "billed", "flags", "dismissed_flags", "medicare_avg_allowed", "cash", "max_negotiated", "year", "geography", "robust_z")
    expl = [e for e in (result.get("explanations") or {}).get("items") or [] if not line_id or str(e.get("line_id")).upper() == str(line_id).upper()]
    return {
        "bill_id": locked.get("bill_id"), "hospital_name": locked.get("hospital_name"), "billed_total": locked.get("billed_total"),
        "status": result.get("status"), "lines": [{k: r.get(k) for k in keep} for r in lines],
        "ptp": locked.get("ptp") or [], "mue": locked.get("mue") or [], "duplicates": locked.get("duplicates") or [],
        "explanations": [{k: e.get(k) for k in ("line_id", "flag", "explanation")} for e in expl],
        "priority": (result.get("routing") or {}).get("bill_priority"),
        "judge_mean": (result.get("judge") or {}).get("mean"),
        "references": [{k: p.get(k) for k in ("rule_id", "source_url")} for p in locked.get("passages") or []],
    }


def review_tool(result: dict) -> StructuredTool:
    def get_review_facts(line_id: str = "") -> dict:
        """Facts from this bill's review: lines, flags, reference amounts, NCCI hits, explanations. Optional line_id (e.g. L2)."""
        return review_facts(result, line_id)

    return StructuredTool.from_function(get_review_facts, name="get_review_facts")


def deterministic_chat_answer(result: dict, question: str) -> dict[str, Any]:
    facts = review_facts(result)
    q = (question or "").upper()
    ids = set(LINE_RE.findall(q))
    codes = set(CODE_RE.findall(q))
    picked = [e for e in facts["explanations"] if e.get("line_id") in ids]
    if not picked and codes:
        lid = {r["line_id"] for r in facts["lines"] if str(r.get("code")) in codes}
        picked = [e for e in facts["explanations"] if e.get("line_id") in lid]
        if not picked and lid:
            return {"answer": f"Line(s) {', '.join(sorted(lid))} with code(s) {', '.join(sorted(codes))} had no review flags.", "source": "deterministic", "tools_used": ["get_review_facts"]}
    if picked:
        return {"answer": " ".join(e["explanation"] for e in picked), "source": "deterministic", "tools_used": ["get_review_facts"]}
    flagged = [r for r in facts["lines"] if r.get("flags")]
    if not flagged:
        return {"answer": "No line on this bill crossed a review threshold.", "source": "deterministic", "tools_used": ["get_review_facts"]}
    listing = "; ".join(f"{r['line_id']} code {r['code']}: {', '.join(r['flags'])}" for r in flagged)
    return {"answer": f"Flagged for review: {listing}. Ask about a line id (e.g. {flagged[0]['line_id']}) for details.",
            "source": "deterministic", "tools_used": ["get_review_facts"]}


def bill_chat(result: dict, question: str, history: list[dict] | None = None, *, use_llm: bool = False, agent=None) -> dict[str, Any]:
    from .llm import use_feature
    from .reviewer import _amounts_in_text, allowed_amount_strings
    from .safety import redact
    from .tools import LANGCHAIN_TOOLS

    question = redact(str(question or "")[:2000])
    refused = _guard(question)
    if refused:
        return refused
    if not result or not result.get("locked"):
        return {"answer": "Run a review first, then ask about it.", "source": "deterministic", "tools_used": []}
    if not use_feature("chat", use_llm, agent):
        return deterministic_chat_answer(result, question)
    try:
        agent = agent or build_agent([review_tool(result), *LANGCHAIN_TOOLS], CHAT_SYSTEM)
        answer, used = _run(agent, [*_history_messages(history), HumanMessage(question)], "bill_chat")
    except Exception as exc:
        from .llm_errors import describe_llm_error

        return {**deterministic_chat_answer(result, question), "source": "deterministic_fallback", "error": describe_llm_error(exc)}
    locked = result.get("locked") or {}
    extra = _amounts_in_text(answer) - allowed_amount_strings(locked)
    # prices fetched with lookup_price for other codes are allowed too
    extra = {a for a in extra if a not in json.dumps(review_facts(result), default=str)}
    if not answer or _bad(answer):
        return {**deterministic_chat_answer(result, question), "source": "deterministic_fallback", "error": "empty_or_forbidden"}
    out = {"answer": answer, "source": "llm_agent", "tools_used": used}
    if extra and "lookup_price" not in used:
        return {**deterministic_chat_answer(result, question), "source": "deterministic_fallback", "error": "unexpected_amount"}
    return out


DISCLAIMER_SHORT = DISCLAIMER.split(". ")[0] + "."
__all__ = ["agent_query", "bill_chat", "build_agent", "review_tool", "SystemMessage"]
