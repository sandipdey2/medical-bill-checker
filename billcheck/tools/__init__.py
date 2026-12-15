"""LangChain tools (@tool) over BillCheck's deterministic data: CMS prices, NCCI edits, policy search.

The grounded explanation agent (billcheck.explainer) invokes these to collect evidence before the
LLM writes anything, and any LangChain agent can bind them (llm.bind_tools(LANGCHAIN_TOOLS)). The
MCP server exposes the same capabilities to external MCP clients.
"""

from __future__ import annotations

from typing import Any

from langchain_core.tools import tool


def _norm(code: str) -> str:
    return str(code or "").strip().upper()[:10]


@tool
def lookup_price(code: str, state: str = "") -> dict[str, Any]:
    """Look up the CMS Medicare reference price row (allowed, submitted, paid; year and geography) for one CPT/HCPCS code number."""
    from ..rates import lookup_rate, public_description

    code = _norm(code)
    rate = lookup_rate(code, state=state or "") or {}
    keep = ("medicare_avg_allowed", "medicare_avg_submitted", "medicare_avg_paid", "cash", "max_negotiated", "year", "geography", "source")
    return {"code": code, "found": bool(rate), "public_description": public_description(code), "rate": {k: rate.get(k) for k in keep if k in rate}}


@tool
def check_ncci(codes: list[str], units: dict[str, float] | None = None) -> dict[str, Any]:
    """Check code numbers against CMS practitioner NCCI edits: procedure-to-procedure (PTP) pairs and medically unlikely edit (MUE) unit caps."""
    from ..extract import Bill, LineItem
    from ..rules import evaluate_bill

    units = {_norm(k): float(v) for k, v in (units or {}).items()}
    lines = [LineItem(line_id=f"L{i}", code=_norm(c), units=units.get(_norm(c), 1.0), charge=0.0) for i, c in enumerate(codes[:50], start=1)]
    if not lines:
        return {"ptp": [], "mue": [], "duplicates": []}
    res = evaluate_bill(Bill(bill_id="tool-ncci", lines=lines))
    return {"ptp": res.get("ptp") or [], "mue": res.get("mue") or [], "duplicates": res.get("duplicates") or []}


@tool
def search_policy(query: str, k: int = 3) -> list[dict[str, Any]]:
    """Search paraphrased public CMS / No Surprises Act billing-rule passages (TF-IDF retriever). Returns rule_id, title, passage, source_url."""
    from ..rag import policy_retriever
    from ..safety import redact

    docs = policy_retriever(k=max(1, min(int(k), 5))).invoke(redact(str(query or ""))[:500])
    return [{**d.metadata, "passage": d.page_content} for d in docs]


LANGCHAIN_TOOLS = [lookup_price, check_ncci, search_policy]
