"""Env gating and PHI safety for Loki push, LangSmith and OpenInference tracing."""

from __future__ import annotations

import json

import pytest

from billcheck import loki_push, otel_tracing, tracing
from billcheck.safety import redact_obj

PHI_BILL = (
    "Hospital: Riverside Demo Hospital\n"
    "Patient: Jane Q Example\n"
    "MRN: 1234567\n"
    "Phone: (555) 123-4567\n"
    "Code Units Charge Description as billed\n"
    "99213 1 175.00 office visit as billed\n"
)


def test_loki_off_without_env():
    assert loki_push.target({}) is None
    assert loki_push.push({"event": "review"}, env={}) is None


def test_loki_native_mode_and_kill_switch():
    env = {"LOKI_URL": "https://logs.example.net/", "LOKI_USER": "123", "LOKI_API_KEY": "k"}
    t = loki_push.target(env)
    assert t["mode"] == "loki" and t["url"] == "https://logs.example.net/loki/api/v1/push"
    assert loki_push.target({**env, "BILLCHECK_LOKI": "0"}) is None
    assert loki_push.target({"LOKI_URL": "x", "LOKI_USER": "1"}) is None  # incomplete


def test_loki_otlp_mode():
    env = {
        "GRAFANA_OTLP_ENDPOINT": "https://otlp.example.net/otlp",
        "GRAFANA_INSTANCE_ID": "1",
        "GRAFANA_CLOUD_TOKEN": "glc_x",
    }
    t = loki_push.target(env)
    assert t["mode"] == "otlp" and t["url"].endswith("/otlp/v1/logs")


@pytest.mark.parametrize("mode", ["loki", "otlp"])
def test_loki_payload_carries_json_line(mode):
    ev = {"event": "review", "status": "ok", "n_flagged": 2}
    p = loki_push.build_payload(ev, mode, "test", ts_ns=1)
    raw = json.dumps(p)
    assert "billcheck" in raw
    if mode == "loki":
        line = p["streams"][0]["values"][0][1]
        assert p["streams"][0]["stream"]["service_name"] == "billcheck"
    else:
        line = p["resourceLogs"][0]["scopeLogs"][0]["logRecords"][0]["body"]["stringValue"]
    assert json.loads(line) == ev


def test_otel_targets_gating():
    assert otel_tracing.targets({}) == []
    arize = otel_tracing.targets({"ARIZE_SPACE_ID": "s", "ARIZE_API_KEY": "k"})
    assert [t["name"] for t in arize] == ["arize"] and arize[0]["endpoint"].endswith("/v1/traces")
    assert otel_tracing.targets({"ARIZE_SPACE_ID": "s", "ARIZE_API_KEY": "k", "BILLCHECK_ARIZE": "0"}) == []
    assert otel_tracing.targets({"ARIZE_SPACE_ID": "s"}) == []
    px = otel_tracing.targets({"PHOENIX_COLLECTOR_ENDPOINT": "http://localhost:6006", "PHOENIX_API_KEY": "p"})
    assert px[0]["endpoint"] == "http://localhost:6006/v1/traces"
    assert px[0]["headers"]["authorization"] == "Bearer p"
    assert otel_tracing.targets({"PHOENIX_COLLECTOR_ENDPOINT": "http://x", "BILLCHECK_PHOENIX": "off"}) == []


def test_otel_configure_noop_without_keys():
    otel_tracing.shutdown()
    assert otel_tracing.configure({}) is None
    assert not otel_tracing.enabled()
    with otel_tracing.review_span("r1") as span:
        assert span.trace_id == ""


def test_langsmith_gating():
    assert not tracing.wanted({})
    assert tracing.wanted({"LANGSMITH_API_KEY": "k"})
    assert not tracing.wanted({"LANGSMITH_API_KEY": "k", "LANGCHAIN_TRACING_V2": "false"})
    assert tracing.configure({}) is None


def test_redact_obj_nested_and_drops_paths():
    out = redact_obj({"raw_text": PHI_BILL, "pdf_path": "/tmp/x.pdf", "msgs": [{"content": "MRN: 99"}], "n": 3})
    blob = json.dumps(out)
    assert "Jane" not in blob and "1234567" not in blob and "555" not in blob and "/tmp/x.pdf" not in blob
    assert out["raw_text"].startswith("[BILL-TEXT len=") and out["n"] == 3
    assert "[NAME-REDACTED]" in json.dumps(redact_obj({"prompt": PHI_BILL}))


def test_span_attributes_redacted_at_export():
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    mem = InMemorySpanExporter()
    p = TracerProvider()
    p.add_span_processor(SimpleSpanProcessor(mem))
    with p.get_tracer("t").start_as_current_span("s") as s:
        s.set_attribute("input.value", json.dumps({"raw_text": PHI_BILL}))
        s.set_attribute("llm.prompt", "Patient: Jane Q Example\nMRN: 1234567")
    red = otel_tracing._redacted_span(mem.get_finished_spans()[0])
    blob = json.dumps(dict(red.attributes))
    assert "Jane" not in blob and "1234567" not in blob


def test_run_review_logs_and_pushes_allow_listed_event(monkeypatch):
    from billcheck.agents import run_review

    sent = []
    monkeypatch.setenv("LOKI_URL", "https://logs.example.invalid")
    monkeypatch.setenv("LOKI_USER", "1")
    monkeypatch.setenv("LOKI_API_KEY", "k")
    monkeypatch.setattr(loki_push, "_send", lambda tgt, payload: sent.append(payload) or 204)
    res = run_review(text=PHI_BILL, use_llm=False)
    loki_push.flush(5)
    assert res["status"]
    assert "Jane" not in res.get("raw_text", "")
    assert len(sent) == 1
    line = json.loads(sent[0]["streams"][0]["values"][0][1])
    assert line["event"] == "review" and line["review_id"] and "latency_ms" in line
    assert line["extract_method"] and line["n_lines"] == 1
    blob = json.dumps(sent[0])
    assert "Jane" not in blob and "office visit" not in blob and "Riverside" not in blob


def test_run_review_without_keys_pushes_nothing(monkeypatch):
    from billcheck.agents import run_review

    called = []
    monkeypatch.setattr(loki_push, "_send", lambda *a: called.append(a) or 204)
    run_review(text=PHI_BILL, use_llm=False)
    loki_push.flush(5)
    assert called == []
