from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture
def sample_bill_text() -> str:
    return (
        "Hospital: Riverside Demo Hospital\n"
        "Account: DEMO-TEST-1\n"
        "Service date: 2026-03-15\n"
        "Payer: Sample Health Plan\n"
        "Code Units Charge Description as billed\n"
        "99213 1 175.00 office visit as billed\n"
        "71045 1 1200.00 chest imaging as billed\n"
        "80053 1 90.00 lab panel as billed\n"
        "36415 1 25.00 blood draw as billed\n"
    )


@pytest.fixture(autouse=True)
def _isolate_optional_services(monkeypatch, request):
    """Unit tests must not send traces or call live vendors unless they opt in."""
    for name in (
        "LANGSMITH_API_KEY",
        "LANGCHAIN_API_KEY",
        "LANGSMITH_TRACING",
        "LANGCHAIN_TRACING_V2",
        "ARIZE_SPACE_ID",
        "ARIZE_API_KEY",
        "PHOENIX_COLLECTOR_ENDPOINT",
        "PHOENIX_API_KEY",
        "LOKI_URL",
        "LOKI_USER",
        "LOKI_API_KEY",
        "GRAFANA_OTLP_ENDPOINT",
        "GRAFANA_INSTANCE_ID",
        "GRAFANA_CLOUD_TOKEN",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
    monkeypatch.setenv("BILLCHECK_LOG_JSON", "0")
    if request.node.get_closest_marker("vocareum") is None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
        monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    if request.node.get_closest_marker("neon") is None:
        # Offline tests never touch a database, even if .env or the shell has DATABASE_URL.
        monkeypatch.setenv("BILLCHECK_MEMORY", "0")
    # The SQLAlchemy store (reviews + long-term memory) falls back to SQLite; keep it per-test and
    # out of the repo so tests never see each other's memory.
    if request.node.get_closest_marker("neon") is None:
        tmp = request.getfixturevalue("tmp_path")
        monkeypatch.setenv("BILLCHECK_SQLITE_PATH", str(tmp / "billcheck_test.db"))
