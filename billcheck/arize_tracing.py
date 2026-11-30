"""Optional Arize AX tracing. Off unless ARIZE_SPACE_ID and ARIZE_API_KEY are set.

Packages live in requirements-mlops.txt. Missing packages or keys are a no-op. Content is hidden by default.
"""

from __future__ import annotations

import contextlib
import logging
import os

log = logging.getLogger("billcheck.arize")
DEFAULT_PROJECT = "billcheck-agents"
SPAN_NAME = "billcheck-review"
_OFF = ("0", "false", "no", "off")
HIDE_FLAGS = (
    "hide_inputs",
    "hide_outputs",
    "hide_input_messages",
    "hide_output_messages",
    "hide_prompts",
    "hide_choices",
    "hide_llm_invocation_parameters",
)
_STATE: dict = {"config": None, "provider": None, "instrumentor": None}


def wanted(env=None) -> bool:
    env = os.environ if env is None else env
    return bool(env.get("ARIZE_SPACE_ID") and env.get("ARIZE_API_KEY") and str(env.get("BILLCHECK_ARIZE", "1")).strip().lower() not in _OFF)


def enabled() -> bool:
    return _STATE["config"] is not None


def capture_content(env=None) -> bool:
    env = os.environ if env is None else env
    return str(env.get("BILLCHECK_ARIZE_CAPTURE_CONTENT", "0")).strip().lower() in ("1", "true", "yes", "on")


def configure(env=None) -> dict | None:
    env = os.environ if env is None else env
    if _STATE["config"] is not None:
        return _STATE["config"]
    if not wanted(env):
        return None
    try:
        from arize.otel import register
        from openinference.instrumentation import TraceConfig
        from openinference.instrumentation.langchain import LangChainInstrumentor
    except ImportError as e:
        log.warning("Arize tracing requested but packages are missing (%s); tracing stays off", getattr(e, "name", "import"))
        return None
    project = env.get("ARIZE_PROJECT_NAME") or DEFAULT_PROJECT
    try:
        provider = register(
            space_id=env["ARIZE_SPACE_ID"].strip(),
            api_key=env["ARIZE_API_KEY"].strip(),
            project_name=project,
            verbose=False,
        )
        instrumentor = LangChainInstrumentor()
        hide = not capture_content(env)
        instrumentor.instrument(tracer_provider=provider, config=TraceConfig(**{k: hide for k in HIDE_FLAGS}))
    except Exception as e:
        log.warning("Arize tracing could not start (%s); tracing stays off", type(e).__name__)
        return None
    _STATE.update(provider=provider, instrumentor=instrumentor, config={"project": project, "content_hidden": not capture_content(env)})
    return _STATE["config"]


class _Noop:
    def annotate(self, res) -> None:
        pass


class _Live:
    def __init__(self, span):
        self.span = span

    def annotate(self, res) -> None:
        try:
            self.span.set_attribute("billcheck.status", str((res or {}).get("status") or "unknown"))
            self.span.set_attribute("billcheck.revisions", int((res or {}).get("revisions") or 0))
            self.span.set_attribute("billcheck.letter_source", str((res or {}).get("letter_source") or "none"))
            self.span.set_attribute("billcheck.blocked", bool((res or {}).get("blocked")))
        except Exception:
            pass


@contextlib.contextmanager
def review_span():
    if not enabled():
        yield _Noop()
        return
    try:
        from opentelemetry import trace

        tracer = trace.get_tracer("billcheck", tracer_provider=_STATE["provider"])
        cm = tracer.start_as_current_span(SPAN_NAME, attributes={"openinference.span.kind": "AGENT"})
    except Exception:
        yield _Noop()
        return
    with cm as span:
        yield _Live(span)


def shutdown() -> None:
    inst, provider = _STATE["instrumentor"], _STATE["provider"]
    with contextlib.suppress(Exception):
        if inst is not None:
            inst.uninstrument()
    with contextlib.suppress(Exception):
        if provider is not None:
            provider.shutdown()
    _STATE.update(config=None, provider=None, instrumentor=None)
