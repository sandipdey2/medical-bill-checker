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

from .config import model_name, openai_api_key, openai_base_url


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
