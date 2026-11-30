"""Optional LangSmith tracing. Off unless LANGSMITH_API_KEY (or LANGCHAIN_API_KEY) is set.

The langsmith package is optional (requirements-mlops.txt). Missing packages or keys are a no-op.
"""

from __future__ import annotations

import os

KEY_VARS = ("LANGSMITH_API_KEY", "LANGCHAIN_API_KEY")
DEFAULT_PROJECT = "billcheck-agents"


def configure(env=None) -> dict | None:
    env = os.environ if env is None else env
    key = next((env.get(k) for k in KEY_VARS if env.get(k)), None)
    if not key:
        return None
    if str(env.get("LANGSMITH_TRACING", env.get("LANGCHAIN_TRACING_V2", "true"))).lower() in ("false", "0", "no", "off"):
        return None
    env.setdefault("LANGSMITH_API_KEY", str(key).strip())
    project = env.get("LANGSMITH_PROJECT") or DEFAULT_PROJECT
    endpoint = env.get("LANGSMITH_ENDPOINT")
    env["LANGSMITH_TRACING"] = env["LANGCHAIN_TRACING_V2"] = "true"
    env["LANGSMITH_PROJECT"] = env["LANGCHAIN_PROJECT"] = str(project)
    if endpoint:
        env["LANGSMITH_ENDPOINT"] = str(endpoint)
    try:
        from langsmith import utils as ls_utils

        ls_utils.get_env_var.cache_clear()
    except Exception:
        pass
    return {"project": str(project), "endpoint": endpoint or "https://api.smith.langchain.com"}


def enabled() -> bool:
    return bool(os.environ.get("LANGSMITH_API_KEY") or os.environ.get("LANGCHAIN_API_KEY")) and str(
        os.environ.get("LANGSMITH_TRACING", "true")
    ).lower() not in ("false", "0", "no", "off")
