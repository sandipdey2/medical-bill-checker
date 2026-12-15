"""End-to-end MCP check with the official SDK *client*: spawns `python -m billcheck.mcp_server` over stdio.

Unlike tests/test_mcp_server.py (in-memory session), this goes through a real subprocess and JSON-RPC over
stdin/stdout, exactly as Claude Desktop or Cursor would. Offline (no key): every tool is called with real
arguments by scripts/mcp_client_demo.py. Skips when the optional `mcp` package is not installed.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

pytest.importorskip("mcp")

ROOT = Path(__file__).resolve().parents[1]


def _demo():
    spec = importlib.util.spec_from_file_location("mcp_client_demo", ROOT / "scripts" / "mcp_client_demo.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules["mcp_client_demo"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_stdio_client_calls_every_tool_offline(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("NEON_DATABASE_URL", raising=False)
    monkeypatch.setenv("BILLCHECK_SQLITE_PATH", str(tmp_path / "mcp.db"))
    out = tmp_path / "results.json"
    rc = _demo().main(["--json", str(out)])
    import json

    data = json.loads(out.read_text())
    called = {r["tool"] for r in data["results"]}
    assert {"review_bill", "lookup_price", "check_ncci", "search_policy", "explain_flags", "recent_reviews",
            "get_review", "ask_billcheck", "ask_about_bill", "review_bill_image"} <= called
    failed = [r for r in data["results"] if not r["ok"]]
    assert rc == 0 and not failed, failed
