"""Optional OpenInference / OpenTelemetry tracing to Arize AX and/or Arize Phoenix.

Each backend is env-gated and independent; with no keys (or no packages) this is a no-op.

- Arize AX:  ARIZE_SPACE_ID + ARIZE_API_KEY  (OTLP/HTTP to https://otlp.arize.com/v1/traces).
             BILLCHECK_ARIZE=0 turns it off.
- Phoenix:   PHOENIX_COLLECTOR_ENDPOINT (local http://localhost:6006 or a Phoenix Cloud space URL),
             plus PHOENIX_API_KEY for Phoenix Cloud. BILLCHECK_PHOENIX=0 turns it off.

One TracerProvider feeds every enabled backend. LangChain (which covers LangGraph nodes and
every ChatOpenAI call) is instrumented with OpenInference; the raw OpenAI SDK instrumentor is
opt-in (BILLCHECK_OTEL_OPENAI=1) because each OpenAI call already appears as a LangChain LLM span.

PHI: the graph only ever holds redacted text (run_review redacts before invoke), and every span
is passed through billcheck.safety.redact_obj again at export. BILLCHECK_TRACE_CONTENT=0 hides
prompts and outputs entirely (metadata, latency and token counts are still sent).
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import sys

log = logging.getLogger("billcheck.otel")
DEFAULT_PROJECT = "billcheck-agents"
SPAN_NAME = "billcheck-review"
ARIZE_ENDPOINT = "https://otlp.arize.com/v1/traces"
_OFF = ("0", "false", "no", "off")
HIDE_FLAGS = (
    "hide_inputs",
    "hide_outputs",
    "hide_input_messages",
    "hide_output_messages",
    "hide_prompts",
    "hide_choices",
)
# Kept on `sys` so it survives app.py purging stale billcheck.* modules after a git pull:
# OpenTelemetry instrumentors are process-wide singletons and must not be wired twice.
_STATE: dict = getattr(sys, "_billcheck_otel_state", None) or {
    "config": None,
    "provider": None,
    "instrumentors": [],
    "stats": {},
}
sys._billcheck_otel_state = _STATE  # type: ignore[attr-defined]


def _on(env, name: str, default: str = "1") -> bool:
    return str(env.get(name, default)).strip().lower() not in _OFF


def _traces_url(endpoint: str) -> str:
    url = endpoint.strip().rstrip("/")
    return url if url.endswith("/v1/traces") else url + "/v1/traces"


def _parse_headers(raw: str) -> dict:
    out = {}
    for part in (raw or "").split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            if k.strip():
                out[k.strip()] = v.strip()
    return out


def targets(env=None) -> list[dict]:
    """Enabled export targets as {name, endpoint, headers}. Never logs header values."""
    env = os.environ if env is None else env
    out: list[dict] = []
    if env.get("ARIZE_SPACE_ID") and env.get("ARIZE_API_KEY") and _on(env, "BILLCHECK_ARIZE"):
        out.append(
            {
                "name": "arize",
                "endpoint": _traces_url(env.get("ARIZE_OTLP_ENDPOINT") or ARIZE_ENDPOINT),
                "headers": {"space_id": env["ARIZE_SPACE_ID"].strip(), "api_key": env["ARIZE_API_KEY"].strip()},
            }
        )
    if env.get("PHOENIX_COLLECTOR_ENDPOINT") and _on(env, "BILLCHECK_PHOENIX"):
        headers = _parse_headers(env.get("PHOENIX_CLIENT_HEADERS", ""))
        if env.get("PHOENIX_API_KEY"):
            headers.setdefault("authorization", f"Bearer {env['PHOENIX_API_KEY'].strip()}")
        out.append({"name": "phoenix", "endpoint": _traces_url(env["PHOENIX_COLLECTOR_ENDPOINT"]), "headers": headers})
    return out


def project_name(env=None) -> str:
    env = os.environ if env is None else env
    return env.get("ARIZE_PROJECT_NAME") or env.get("PHOENIX_PROJECT_NAME") or DEFAULT_PROJECT


def capture_content(env=None) -> bool:
    env = os.environ if env is None else env
    return _on(env, "BILLCHECK_TRACE_CONTENT")


def enabled() -> bool:
    return _STATE["config"] is not None


def stats() -> dict:
    """Per-backend export counts (spans_ok / spans_failed / batches) for verification."""
    return {k: dict(v) for k, v in _STATE["stats"].items()}


def _redacted_span(span):
    from opentelemetry.sdk.trace import ReadableSpan

    from .safety import redact_obj

    attrs = {}
    for k, v in (span.attributes or {}).items():
        if isinstance(v, str):
            try:
                parsed = json.loads(v) if v[:1] in "{[" else None
            except ValueError:
                parsed = None
            v = json.dumps(redact_obj(parsed), default=str) if parsed is not None else redact_obj(v)
        elif isinstance(v, tuple):
            v = tuple(redact_obj(x) if isinstance(x, str) else x for x in v)
        attrs[k] = v
    return ReadableSpan(
        name=span.name,
        context=span.context,
        parent=span.parent,
        resource=span.resource,
        attributes=attrs,
        events=span.events,
        links=span.links,
        kind=span.kind,
        status=span.status,
        start_time=span.start_time,
        end_time=span.end_time,
        instrumentation_scope=span.instrumentation_scope,
    )


def _exporter(target: dict):
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult

    inner = OTLPSpanExporter(endpoint=target["endpoint"], headers=target["headers"], timeout=10)
    counts = _STATE["stats"].setdefault(target["name"], {"spans_ok": 0, "spans_failed": 0, "batches": 0})

    class RedactingExporter(SpanExporter):
        def export(self, spans):
            try:
                result = inner.export([_redacted_span(s) for s in spans])
            except Exception:
                result = SpanExportResult.FAILURE
            counts["batches"] += 1
            counts["spans_ok" if result == SpanExportResult.SUCCESS else "spans_failed"] += len(spans)
            return result

        def shutdown(self):
            inner.shutdown()

        def force_flush(self, timeout_millis: int = 30000) -> bool:
            return True

    return RedactingExporter()


def configure(env=None) -> dict | None:
    env = os.environ if env is None else env
    if _STATE["config"] is not None:
        return _STATE["config"]
    tgts = targets(env)
    if not tgts:
        return None
    try:
        from openinference.instrumentation import TraceConfig
        from openinference.instrumentation.langchain import LangChainInstrumentor
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError as e:
        log.warning("Tracing requested but packages are missing (%s); tracing stays off", getattr(e, "name", "import"))
        return None
    project = project_name(env)
    try:
        provider = TracerProvider(
            resource=Resource.create(
                {
                    "service.name": "billcheck",
                    "model_id": project,  # Arize AX project key
                    "openinference.project.name": project,  # Phoenix / Arize project
                }
            )
        )
        for t in tgts:
            provider.add_span_processor(BatchSpanProcessor(_exporter(t)))
        hide = not capture_content(env)
        cfg = TraceConfig(**{k: hide for k in HIDE_FLAGS})
        instrumentors = []
        lc = LangChainInstrumentor()
        lc.instrument(tracer_provider=provider, config=cfg)
        instrumentors.append(lc)
        if _on(env, "BILLCHECK_OTEL_OPENAI", "0"):
            with contextlib.suppress(ImportError):
                from openinference.instrumentation.openai import OpenAIInstrumentor

                oi = OpenAIInstrumentor()
                oi.instrument(tracer_provider=provider, config=cfg)
                instrumentors.append(oi)
    except Exception as e:
        log.warning("Tracing could not start (%s); tracing stays off", type(e).__name__)
        return None
    _STATE.update(
        provider=provider,
        instrumentors=instrumentors,
        config={"project": project, "backends": [t["name"] for t in tgts], "content_captured": not hide},
    )
    return _STATE["config"]


class _Noop:
    trace_id = ""

    def annotate(self, res, extra=None) -> None:
        pass


class _Live:
    def __init__(self, span):
        self.span = span
        self.trace_id = format(span.get_span_context().trace_id, "032x")

    def annotate(self, res, extra=None) -> None:
        res = res or {}
        try:
            self.span.set_attribute("billcheck.status", str(res.get("status") or "unknown"))
            self.span.set_attribute("billcheck.revisions", int(res.get("revisions") or 0))
            self.span.set_attribute("billcheck.letter_source", str(res.get("letter_source") or "none"))
            self.span.set_attribute(
                "billcheck.extract_method", str((res.get("bill") or {}).get("extract_method") or "none")
            )
            self.span.set_attribute("billcheck.blocked", bool(res.get("blocked")))
            for k, v in (extra or {}).items():
                if isinstance(v, (str, int, float, bool)):
                    self.span.set_attribute(f"billcheck.{k}", v)
        except Exception:
            pass


@contextlib.contextmanager
def review_span(review_id: str = ""):
    if not enabled():
        yield _Noop()
        return
    try:
        from opentelemetry import trace

        tracer = trace.get_tracer("billcheck", tracer_provider=_STATE["provider"])
        cm = tracer.start_as_current_span(
            SPAN_NAME, attributes={"openinference.span.kind": "AGENT", "billcheck.review_id": review_id}
        )
    except Exception:
        yield _Noop()
        return
    with cm as span:
        yield _Live(span)


def flush(timeout_millis: int = 15000) -> bool:
    provider = _STATE["provider"]
    if provider is None:
        return True
    try:
        return bool(provider.force_flush(timeout_millis))
    except Exception:
        return False


def shutdown() -> None:
    for inst in _STATE["instrumentors"]:
        with contextlib.suppress(Exception):
            inst.uninstrument()
    if _STATE["provider"] is not None:
        with contextlib.suppress(Exception):
            _STATE["provider"].shutdown()
    _STATE.update(config=None, provider=None, instrumentors=[], stats={})
