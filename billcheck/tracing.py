"""Optional LangSmith tracing for the LangGraph run. Off unless LANGSMITH_API_KEY (or LANGCHAIN_API_KEY) is set.

Gating: a key turns it on; LANGSMITH_TRACING / LANGCHAIN_TRACING_V2 = false turns it off.
Every run goes through a langsmith.Client whose hide_inputs/hide_outputs hooks apply
billcheck.safety.redact_obj, so LangSmith only ever receives redacted payloads.
Missing packages or keys are a no-op.
"""

from __future__ import annotations

import contextlib
import logging
import os

log = logging.getLogger("billcheck.langsmith")
KEY_VARS = ("LANGSMITH_API_KEY", "LANGCHAIN_API_KEY")
DEFAULT_PROJECT = "billcheck-agents"
_OFF = ("false", "0", "no", "off")
_STATE: dict = {"config": None, "client": None}


def _flag_off(env) -> bool:
    raw = env.get("LANGSMITH_TRACING", env.get("LANGCHAIN_TRACING_V2", "true"))
    return str(raw).strip().lower() in _OFF


def wanted(env=None) -> bool:
    env = os.environ if env is None else env
    return bool(next((env.get(k) for k in KEY_VARS if env.get(k)), None)) and not _flag_off(env)


def configure(env=None) -> dict | None:
    env = os.environ if env is None else env
    if not wanted(env):
        return None
    key = next(env.get(k) for k in KEY_VARS if env.get(k))
    env.setdefault("LANGSMITH_API_KEY", str(key).strip())
    project = env.get("LANGSMITH_PROJECT") or env.get("LANGCHAIN_PROJECT") or DEFAULT_PROJECT
    endpoint = env.get("LANGSMITH_ENDPOINT")
    env["LANGSMITH_TRACING"] = env["LANGCHAIN_TRACING_V2"] = "true"
    env["LANGSMITH_PROJECT"] = env["LANGCHAIN_PROJECT"] = str(project)
    if endpoint:
        env["LANGSMITH_ENDPOINT"] = str(endpoint)
    with contextlib.suppress(Exception):
        from langsmith import utils as ls_utils

        ls_utils.get_env_var.cache_clear()
    cfg = {"project": str(project), "endpoint": endpoint or "https://api.smith.langchain.com"}
    _STATE["config"] = cfg
    return cfg


def enabled() -> bool:
    return wanted() and _STATE["config"] is not None


def client():
    """A cached langsmith.Client that redacts every input and output before upload."""
    if _STATE["client"] is not None:
        return _STATE["client"]
    try:
        from langsmith import Client

        from .safety import redact_obj

        _STATE["client"] = Client(hide_inputs=redact_obj, hide_outputs=redact_obj)
    except Exception as e:  # pragma: no cover - depends on optional package state
        log.warning("LangSmith client unavailable (%s); tracing stays off", type(e).__name__)
        return None
    return _STATE["client"]


@contextlib.contextmanager
def run_context():
    """Route LangChain/LangGraph runs inside this block to the redacting client."""
    if not enabled():
        yield None
        return
    c = client()
    if c is None:
        yield None
        return
    try:
        from langsmith.run_helpers import tracing_context
    except Exception:
        yield None
        return
    with tracing_context(enabled=True, client=c, project_name=_STATE["config"]["project"]):
        yield c


def flush() -> None:
    c = _STATE["client"]
    if c is not None:
        with contextlib.suppress(Exception):
            c.flush()
