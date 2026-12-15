"""One place to build LLM clients. gpt-4o-mini only, via the OpenAI-compatible base URL (Vocareum).

* LangChain: chat_model() returns a ChatOpenAI; structured_model(Schema) wraps it with
  with_structured_output so a chain returns a validated Pydantic object.
* Pydantic AI: pydantic_ai_model() returns an OpenAIChatModel on the same key and base URL.

Nothing here runs unless a caller decides to use the LLM (llm_configured() and use_llm).
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from .config import llm_configured, model_name, openai_api_key, openai_base_url, params_section

# Extra LLM features (params.yaml llm_features). Each one has a deterministic offline fallback.
FEATURE_DEFAULTS: dict[str, Any] = {
    "self_consistency": True,   # second extraction sample + diff (planner)
    "query_rewrite": True,      # multi-query policy retrieval (rag node)
    "triage_brief": True,       # LLM case brief, may only raise priority (triage node)
    "hitl_suggestion": True,    # suggested dismissals / note for the human gate
    "payer_letter": True,       # payer-specific letter variant (comms node)
    "patient_summary": True,    # patient summary + phone call script (comms node)
    "chat": True,               # multi-turn bill Q&A (app / API / MCP)
    "agent": True,              # tool-calling agent mode (API / MCP)
    "vision_intake": True,      # photo / scanned bill intake (gpt-4o-mini vision)
    "agent_max_steps": 6,
    "synth_llm_bills": 4,       # llm_eval: LLM-written synthetic bills
}


def feature_cfg() -> dict[str, Any]:
    return {**FEATURE_DEFAULTS, **params_section("llm_features")}


def feature_on(name: str) -> bool:
    """A feature flag from params.yaml llm_features. BILLCHECK_LLM_FEATURES=off turns all extras off;
    BILLCHECK_LLM_FEATURES_OFF=a,b turns off named ones."""
    import os

    if os.environ.get("BILLCHECK_LLM_FEATURES", "").strip().lower() in ("0", "off", "false", "no"):
        return False
    off = {x.strip() for x in os.environ.get("BILLCHECK_LLM_FEATURES_OFF", "").split(",") if x.strip()}
    return name not in off and bool(feature_cfg().get(name, False))


def use_feature(name: str, use_llm: bool | None, model=None) -> bool:
    """True when a feature should call an LLM: an injected (mock) model, or use_llm + key + flag on."""
    if model is not None:
        return True
    return bool(use_llm) and llm_configured() and feature_on(name)


def run_config(name: str, **extra: Any) -> dict[str, Any]:
    """RunnableConfig with a stable run_name and tags so LangSmith groups every BillCheck chain."""
    return {"run_name": f"billcheck-{name}", "tags": ["billcheck", name], **extra}


def chat_model(temperature: float = 0.0, **kwargs: Any):
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=model_name(),
        temperature=temperature,
        api_key=openai_api_key(),
        base_url=openai_base_url(),
        **kwargs,
    )


def structured_model(schema: type, temperature: float = 0.0, **kwargs: Any):
    """ChatOpenAI(...).with_structured_output(schema): a Runnable that returns a schema instance.

    function_calling mode is used because it works through OpenAI-compatible proxies that do not
    accept strict json_schema response formats."""
    return chat_model(temperature, **kwargs).with_structured_output(schema, method="function_calling")


def pydantic_ai_model():
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    return OpenAIChatModel(model_name(), provider=OpenAIProvider(base_url=openai_base_url(), api_key=openai_api_key()))


def run_agent_sync(agent, prompt: str, **kwargs: Any):
    """agent.run_sync, but safe when called from inside a running event loop (e.g. an MCP tool)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return agent.run_sync(prompt, **kwargs)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(lambda: asyncio.run(agent.run(prompt, **kwargs))).result()
