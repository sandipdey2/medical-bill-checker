"""BillCheck MCP server: the third front door to the same LangGraph and tools.

Streamlit (app.py) and FastAPI (billcheck.api) call `run_review` in-process. This module exposes the
same code paths to MCP clients (Claude Desktop, Cursor, the MCP Inspector) with the official `mcp`
Python SDK (FastMCP). Nothing is reimplemented here: each tool is a thin wrapper.

    review_bill    -> billcheck.agents.run_review (safety guard, PHI redaction, full graph)
    lookup_price   -> billcheck.rates.lookup_rate + public_description, billcheck.rules.evaluate_line
    check_ncci     -> billcheck.rules.evaluate_bill (PTP pairs, MUE unit caps, duplicates)
    search_policy  -> billcheck.rag.retrieve (TF-IDF over paraphrased public billing rules)
    explain_flags  -> thresholds from params.yaml via billcheck.rules._thresholds
    recent_reviews -> billcheck.store.list_reviews (review history: Neon with DATABASE_URL, else SQLite; metadata only)
    get_review     -> billcheck.store.get_review + memory.thread_history (checkpointed steps, Neon only)
    ask_billcheck  -> billcheck.tool_agent.agent_query (LangGraph ReAct agent over the tools above;
                      deterministic answer without a key)
    ask_about_bill -> run_review, then billcheck.tool_agent.bill_chat (one grounded chat turn about that review)
    review_bill_image -> billcheck.vision.review_image (opt-in gpt-4o-mini vision intake, then
                      run_review on the extracted text; needs a key)

The two memory tools read the SQLAlchemy store (Neon when DATABASE_URL / NEON_DATABASE_URL is set,
else local SQLite); configured=true means Neon.

Resources: billcheck://flags, billcheck://disclaimer, billcheck://model-card.

Run (requires `pip install -r requirements-mcp.txt`; the Streamlit app never imports this module):

    python -m billcheck.mcp_server                                        # stdio (default)
    python -m billcheck.mcp_server --transport streamable-http --port 8765  # http://127.0.0.1:8765/mcp

Every tool call writes one allow-listed `event="mcp_tool"` JSON line with `route="mcp"` (tool name,
status, latency; never arguments or results), and review_bill also writes the normal
`event="review"` line with `route="mcp"`, so both show up in Loki / Grafana. Logs go to stderr
because the stdio transport uses stdout for JSON-RPC. The HTTP transport has no authentication and
binds to 127.0.0.1 by default; do not expose it on a public interface.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from functools import wraps
from typing import Any, Callable

from mcp.server.fastmcp import FastMCP

from .config import DISCLAIMER
from .paths import repo_root

SERVER_NAME = "billcheck"
MAX_BILL_CHARS = 100_000
MAX_CODES = 200
MAX_QUERY_CHARS = 2_000
MAX_K = 10
_CODE_OK = re.compile(r"^(?:[A-Z]\d{4}|\d{5}|\d{4}[A-Z])$")
# Graph-state keys that are never returned to an MCP client. raw_text/redacted_text are the
# (already redacted) bill text; pdf_path is a local file path; feedback is internal loop state.
_DROP_KEYS = ("raw_text", "redacted_text", "pdf_path", "feedback", "letter_error")

_STATE: dict[str, str] = {"method": "mcp"}

INSTRUCTIONS = (
    "BillCheck reviews itemized US medical bills against public CMS Medicare reference prices and "
    "NCCI coding edits. Flags mean 'recommended for review', never 'overcharge' or 'fraud'. "
    "It does not give medical, legal, insurance, or dosing advice. " + DISCLAIMER
)

mcp = FastMCP(SERVER_NAME, instructions=INSTRUCTIONS)


def _jsonable(obj: Any) -> Any:
    """Plain JSON types only (numpy/pandas scalars to Python, NaN to None)."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_jsonable(v) for v in obj]
    if hasattr(obj, "item") and not isinstance(obj, (str, bytes)):
        try:
            obj = obj.item()
        except Exception:
            pass
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    return str(obj)


def _norm_code(code: str) -> str:
    c = str(code or "").strip().upper()
    if not _CODE_OK.match(c):
        raise ValueError(f"not a CPT/HCPCS code number: {c[:12]!r} (expected 5 digits or a letter + 4 digits)")
    return c


def _logged(tool: str) -> Callable:
    """Log one route="mcp" event per call: tool name, status, latency, result count. No arguments."""

    def deco(fn: Callable) -> Callable:
        @wraps(fn)
        def wrapper(*args, **kwargs):
            from .logging_config import log_tool_call, new_request_id, request_id_var

            rid = new_request_id()
            token = request_id_var.set(rid)
            started = time.perf_counter()
            try:
                out = fn(*args, **kwargs)
            except Exception as exc:
                log_tool_call(
                    tool, "error", int((time.perf_counter() - started) * 1000),
                    method=_STATE["method"], exc_type=type(exc).__name__, request_id=rid,
                )
                raise
            else:
                n = None
                if isinstance(out, dict) and isinstance(out.get("results"), list):
                    n = len(out["results"])
                log_tool_call(
                    tool, "ok", int((time.perf_counter() - started) * 1000),
                    method=_STATE["method"], n_results=n, request_id=rid,
                )
                return out
            finally:
                request_id_var.reset(token)

        return wrapper

    return deco


# ---------------------------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------------------------


@mcp.tool()
@_logged("review_bill")
def review_bill(bill_text: str, use_llm: bool = False) -> dict[str, Any]:
    """Review an itemized medical bill (plain text) with the full BillCheck graph.

    Runs billcheck.agents.run_review: PHI redaction, the rule-based safety guard (prompt injection and
    medical/dosing-advice requests are refused), extraction, NCCI and price rules, the markup-outlier
    classifier, policy retrieval, the locked-table letter writer and the reviewer loop.
    use_llm=False (default) is fully offline (regex extraction, template letter). use_llm=True uses
    gpt-4o-mini only if OPENAI_API_KEY is configured on the server. Returns flags, the locked
    reference table, the cited policy passages and a draft review letter. No bill text is echoed back.
    """
    from .agents import run_review
    from .safety import redact_obj

    text = str(bill_text or "")
    if not text.strip():
        raise ValueError("bill_text is empty")
    if len(text) > MAX_BILL_CHARS:
        raise ValueError(f"bill_text is longer than {MAX_BILL_CHARS} characters")
    result = run_review(text=text, use_llm=bool(use_llm), route="mcp", method=_STATE["method"], source="mcp")
    bill = dict(result.get("bill") or {})
    out = {
        "status": result.get("status"),
        "blocked": bool(result.get("blocked")),
        "guard_reasons": result.get("guard_reasons") or [],
        "plan": result.get("plan") or [],
        "extract_method": bill.get("extract_method"),
        "locked": result.get("locked") or {},
        "rule_source": (result.get("rule_findings") or {}).get("source"),
        "classifier_notes": (result.get("classifier_findings") or {}).get("notes") or [],
        "letter": result.get("letter") or "",
        "letter_source": result.get("letter_source"),
        "review": result.get("review") or {},
        "revisions": int(result.get("revisions") or 0),
        "review_id": result.get("review_id"),
        "disclaimer": DISCLAIMER,
    }
    routing = result.get("routing") or {}
    out["routing"] = {k: routing.get(k) for k in ("path", "lanes", "bill_priority", "dollar_impact_total", "requires_human", "reasons", "assigned_reviewer")}
    out["triage_brief"] = (routing.get("llm_brief") or {}).get("summary")
    out["explanations"] = (result.get("explanations") or {}).get("items") or []
    out["judge"] = {k: (result.get("judge") or {}).get(k) for k in ("passed", "mean", "source")}
    comms = result.get("comms") or {}
    out["patient_summary"] = comms.get("patient_summary") or {}
    out["payer_letter"] = {k: (comms.get("payer_letter") or {}).get(k) for k in ("payer_type", "source", "letter")}
    if result.get("thread_id"):
        out["thread_id"] = result["thread_id"]
    for key in _DROP_KEYS:
        out.pop(key, None)
    # Every string passes through the same redactor used for traces (second pass; the graph
    # input was already redacted by run_review).
    return _jsonable(redact_obj(out))


@mcp.tool()
@_logged("lookup_price")
def lookup_price(cpt_code: str, state: str = "", billed: float | None = None) -> dict[str, Any]:
    """Look up the CMS Medicare reference price for one CPT/HCPCS code number.

    Uses billcheck.rates.lookup_rate (state-level row when `state` is given, e.g. "CA" or "California",
    otherwise National). If `billed` is given, also runs billcheck.rules.evaluate_line to show the
    billed-to-allowed ratio, robust z and which price flags would fire. Official CPT descriptors are
    not included (licensing); only public HCPCS II / sample descriptions.
    """
    from .extract import LineItem
    from .rates import lookup_rate, normalize_state, public_description
    from .rules import evaluate_line

    code = _norm_code(cpt_code)
    rate = lookup_rate(code, state=state or "")
    out: dict[str, Any] = {
        "code": code,
        "state_requested": state or None,
        "state_used": normalize_state(state) if state else None,
        "found": bool(rate),
        "public_description": public_description(code),
        "rate": rate or None,
    }
    if billed is not None:
        if float(billed) < 0:
            raise ValueError("billed must be >= 0")
        line = LineItem(line_id="L1", code=code, units=1, charge=float(billed))
        ev = evaluate_line(line, state=state or "")
        out["billed_check"] = {
            "billed": ev["billed"],
            "ratios": ev["ratios"],
            "robust_z_vs_submitted": (ev.get("stats") or {}).get("robust_z_vs_submitted"),
            "flags": ev["flags"],
        }
    return _jsonable(out)


@mcp.tool()
@_logged("check_ncci")
def check_ncci(codes: list[str], units: dict[str, float] | None = None, modifiers: dict[str, list[str]] | None = None) -> dict[str, Any]:
    """Check a set of code numbers against CMS practitioner NCCI edits.

    Runs billcheck.rules.evaluate_bill on the codes and returns PTP (procedure-to-procedure) pairs,
    MUE (medically unlikely units) hits and duplicate lines. `units` maps a code to its billed units
    (default 1). `modifiers` maps a code to modifiers such as ["59"]; a modifier only clears a PTP
    pair whose modifier indicator is 1. Price flags are not part of this tool; use review_bill.
    """
    from .extract import Bill, LineItem
    from .rules import evaluate_bill

    if not codes:
        raise ValueError("codes is empty")
    if len(codes) > MAX_CODES:
        raise ValueError(f"at most {MAX_CODES} codes")
    units = {str(k).strip().upper(): float(v) for k, v in (units or {}).items()}
    modifiers = {str(k).strip().upper(): [str(m).strip().upper() for m in v] for k, v in (modifiers or {}).items()}
    lines = []
    for i, raw in enumerate(codes, start=1):
        code = _norm_code(raw)
        lines.append(
            LineItem(
                line_id=f"L{i}", code=code, units=units.get(code, 1.0), charge=0.0,
                modifiers=modifiers.get(code, []),
            )
        )
    result = evaluate_bill(Bill(bill_id="mcp-ncci", lines=lines))
    hits = (result.get("ptp") or []) + (result.get("mue") or []) + (result.get("duplicates") or [])
    return _jsonable(
        {
            "codes": [ln.code for ln in lines],
            "ptp": result.get("ptp") or [],
            "mue": result.get("mue") or [],
            "duplicates": result.get("duplicates") or [],
            "any_edit": bool(hits),
            "source": result.get("source"),
            "results": hits,
            "note": "Code numbers only. An edit means 'review this pair or unit count', not a denial or an error finding.",
        }
    )


@mcp.tool()
@_logged("ask_billcheck")
def ask_billcheck(question: str, use_llm: bool = False) -> dict[str, Any]:
    """Agent mode: answer a billing question (code prices, NCCI pairs / unit caps, billing rules).

    With use_llm=True (and a key on the server) gpt-4o-mini runs a LangGraph ReAct agent over the
    LangChain tools lookup_price, check_ncci and search_policy; otherwise a deterministic tool router
    answers. Medical / legal / dosing questions are refused. The question is PHI-redacted first."""
    from .safety import redact_obj
    from .tool_agent import agent_query

    q = str(question or "")[:MAX_QUERY_CHARS]
    if not q.strip():
        raise ValueError("question is empty")
    return _jsonable(redact_obj(agent_query(q, use_llm=bool(use_llm))))


@mcp.tool()
@_logged("ask_about_bill")
def ask_about_bill(bill_text: str, question: str, use_llm: bool = False) -> dict[str, Any]:
    """Review a bill, then answer one question about that review (bill Q&A chat, one turn).

    The answer comes from the review's own facts (lines, flags, reference amounts, explanations) via a
    tool-calling agent when use_llm=True, else from the deterministic explanations."""
    from .agents import run_review
    from .safety import redact_obj
    from .tool_agent import _guard, bill_chat

    text = str(bill_text or "")
    if not text.strip() or len(text) > MAX_BILL_CHARS:
        raise ValueError("bill_text is empty or too long")
    q = str(question or "")[:MAX_QUERY_CHARS]
    refused = _guard(q)  # refuse unsafe questions before spending a full review on them
    if refused:
        return _jsonable(redact_obj({**refused, "review_id": None, "status": "not_run"}))
    result = run_review(text=text, use_llm=bool(use_llm), route="mcp", method=_STATE["method"], source="mcp")
    ans = bill_chat(result, q, use_llm=bool(use_llm))
    return _jsonable(redact_obj({**ans, "review_id": result.get("review_id"), "status": result.get("status")}))


@mcp.tool()
@_logged("review_bill_image")
def review_bill_image(image_base64: str, mime_type: str = "image/png", use_llm: bool = True) -> dict[str, Any]:
    """Review a photo or scan of an itemized bill (PNG / JPEG / WebP, base64, max 6 MB).

    gpt-4o-mini vision extracts the line items (needs a key on the server), then the bill goes through
    the same graph as review_bill. The raw image is sent to the LLM provider; use only synthetic or
    consented images."""
    import base64

    from .safety import redact_obj
    from .vision import review_image

    data = base64.b64decode(str(image_base64 or ""), validate=True)
    result = review_image(data, mime_type, use_llm=bool(use_llm), route="mcp_image")
    keep = ("status", "vision", "letter", "letter_source", "review_id")
    out = {k: result.get(k) for k in keep}
    out["flags"] = [{"line_id": r.get("line_id"), "code": r.get("code"), "flags": r.get("flags")} for r in (result.get("locked") or {}).get("lines") or [] if r.get("flags")]
    out["patient_summary"] = (result.get("comms") or {}).get("patient_summary") or {}
    out["disclaimer"] = DISCLAIMER
    return _jsonable(redact_obj(out))


@mcp.tool()
@_logged("search_policy")
def search_policy(query: str, k: int = 3) -> dict[str, Any]:
    """Search BillCheck's billing-rule passages (paraphrased public CMS / No Surprises Act guidance).

    Uses billcheck.rag.retrieve (the same TF-IDF retriever the graph's rag node uses, k=3 there).
    Returns passages with rule_id, title, source_url and cosine score. The query is PHI-redacted first.
    """
    from .rag import retrieve
    from .safety import redact

    q = redact(str(query or ""))[:MAX_QUERY_CHARS]
    k = max(1, min(int(k), MAX_K))
    return _jsonable({"query": q, "k": k, "results": retrieve(q, k=k)})


@mcp.tool()
@_logged("recent_reviews")
def recent_reviews(limit: int = 10) -> dict[str, Any]:
    """List the most recent BillCheck reviews from the review store, newest first.

    Metadata only: review id, time, front door (app/api/mcp), status, line and flag counts, flag
    names, letter source, latency and token counts, and a one-line summary built from those numbers.
    Never bill text, names, account numbers or letters. The store is Neon Postgres when the server has
    DATABASE_URL (configured=true), else the local SQLite file (backend="sqlite").
    """
    from . import memory, store

    limit = max(1, min(int(limit or 10), 50))
    rows = store.list_reviews(limit)
    return _jsonable({"configured": memory.configured(), "backend": store.backend(), "results": rows})


@mcp.tool()
@_logged("get_review")
def get_review(review_id: str) -> dict[str, Any]:
    """Fetch one stored review (metadata only) by its review_id, plus its checkpointed graph steps
    when the review ran with Neon memory (thread history: step, next node, status). Without
    DATABASE_URL the row comes from the local SQLite store and there are no checkpointed steps."""
    from . import memory, store

    rid = str(review_id or "").strip()
    if not re.match(r"^[A-Za-z0-9._-]{1,64}$", rid):
        raise ValueError("review_id must be 1-64 characters of letters, digits, '.', '_' or '-'")
    row = store.get_review(rid)
    out: dict[str, Any] = {"configured": memory.configured(), "backend": store.backend(), "found": row is not None, "review": row}
    if row and row.get("thread_id") and memory.configured():
        try:
            out["thread_steps"] = memory.thread_history(row["thread_id"], limit=30)
        except Exception as exc:  # memory is fail-soft; the row is still useful
            out["thread_steps_error"] = type(exc).__name__
    return _jsonable(out)


def _flag_catalog() -> dict[str, Any]:
    from .rules import _thresholds

    ratio_flag, z_flag = _thresholds()
    return {
        "thresholds": {"ratio_flag": ratio_flag, "robust_z_flag": z_flag, "source": "params.yaml flags (defaults in billcheck/config.py)"},
        "flags": {
            "HIGH_ALLOWED_RATIO": f"billed / Medicare average allowed >= {ratio_flag:g}x",
            "HIGH_ROBUST_Z": f"robust (median/MAD) z of billed vs the state-level Medicare submitted distribution >= {z_flag:g} (high side only)",
            "ABOVE_MAX_NEGOTIATED": "billed above the max negotiated rate (sample hospital tables only)",
            "ABOVE_CASH": "billed above the cash price (sample hospital tables only)",
            "PTP": "NCCI procedure-to-procedure pair billed together without a clearing modifier",
            "MUE": "units above the NCCI medically unlikely edit cap",
            "DUPLICATE": "same code, units, charge and modifiers on two lines",
            "PPDR_THRESHOLD": "bill total >= good-faith estimate + $400 (numeric threshold only, not a legal eligibility decision)",
        },
        "meaning": "A flag means the line is recommended for review. It is not an overcharge, error or fraud finding.",
        "displayed_flags_come_from": "billcheck.rules (deterministic); the classifier flag_probability is a secondary score",
    }


@mcp.tool()
@_logged("explain_flags")
def explain_flags() -> dict[str, Any]:
    """List every BillCheck flag, what triggers it and the current thresholds from params.yaml."""
    return _jsonable(_flag_catalog())


# ---------------------------------------------------------------------------------------------
# Resources
# ---------------------------------------------------------------------------------------------


@mcp.resource("billcheck://flags", name="flags", description="Flag definitions and thresholds", mime_type="application/json")
def flags_resource() -> str:
    return json.dumps(_jsonable(_flag_catalog()), indent=2)


@mcp.resource("billcheck://disclaimer", name="disclaimer", description="Educational-use disclaimer", mime_type="text/plain")
def disclaimer_resource() -> str:
    return DISCLAIMER


@mcp.resource("billcheck://model-card", name="model-card", description="Markup-outlier classifier model card", mime_type="text/markdown")
def model_card_resource() -> str:
    root = repo_root()
    parts = []
    sub = root / "docs" / "SUBMISSION.md"
    if sub.is_file():
        text = sub.read_text(encoding="utf-8")
        m = re.search(r"^## Model card.*?(?=^## |\Z)", text, flags=re.S | re.M)
        if m:
            parts.append(m.group(0).strip())
    metrics = root / "reports" / "train_metrics.json"
    if metrics.is_file():
        data = json.loads(metrics.read_text(encoding="utf-8"))
        keep = {k: data.get(k) for k in ("roc_auc", "average_precision", "precision", "recall", "f1", "threshold", "n", "C")}
        parts.append("## Held-out metrics (reports/train_metrics.json)\n\n```json\n" + json.dumps(keep, indent=2) + "\n```")
    return "\n\n".join(parts) or "Model card not found in this checkout (see docs/SUBMISSION.md)."


# ---------------------------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m billcheck.mcp_server", description="BillCheck MCP server")
    parser.add_argument("--transport", choices=("stdio", "streamable-http"), default="stdio")
    parser.add_argument("--host", default="127.0.0.1", help="streamable-http bind address (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="streamable-http port (default 8765)")
    args = parser.parse_args(argv)

    # stdout belongs to JSON-RPC on stdio; keep BillCheck's JSON logs on stderr for every transport.
    # run_review loads .env / Streamlit secrets itself, so use_llm=True picks up OPENAI_API_KEY.
    os.environ.setdefault("BILLCHECK_LOG_STREAM", "stderr")
    _STATE["method"] = f"mcp-{args.transport}"
    if args.transport == "streamable-http":
        mcp.settings.host = args.host
        mcp.settings.port = args.port
    mcp.run(transport=args.transport)


if __name__ == "__main__":
    main()
