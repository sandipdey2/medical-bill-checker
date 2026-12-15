"""Headless Streamlit run of app.py with AppTest: review, HITL approval, bill chat and agent Q&A.

Runs offline (no key, no DATABASE_URL), which is how a fresh Streamlit Community Cloud deploy without
secrets behaves. The same script with OPENAI_API_KEY set exercises the gpt-4o-mini paths.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app.py")
LIVE = bool(os.environ.get("BILLCHECK_APPTEST_LIVE"))


def _texts(at) -> str:
    parts = []
    for kind in ("markdown", "caption", "subheader", "info", "warning", "success", "error", "header"):
        parts += [str(getattr(e, "value", "")) for e in getattr(at, kind)]
    parts += [str(e.label) for e in at.expander]
    return "\n".join(parts)


@pytest.fixture(autouse=True)
def _restore_billcheck_modules():
    """app.py purges and re-imports billcheck.* in this process; put the original modules back so later
    tests keep patching the same module objects their imports refer to."""
    import logging
    import sys

    saved = {k: v for k, v in sys.modules.items() if k == "billcheck" or k.startswith("billcheck.")}
    log_state = {name: (lg.handlers[:], lg.level, lg.propagate) for name, lg in logging.Logger.manager.loggerDict.items()
                 if isinstance(lg, logging.Logger) and name.startswith("billcheck")}
    yield
    for k in [k for k in sys.modules if k == "billcheck" or k.startswith("billcheck.")]:
        del sys.modules[k]
    sys.modules.update(saved)
    for name, (handlers, level, propagate) in log_state.items():
        lg = logging.getLogger(name)
        lg.handlers[:] = handlers
        lg.setLevel(level)
        lg.propagate = propagate


@pytest.fixture()
def offline_env(monkeypatch, tmp_path):
    if not LIVE:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("NEON_DATABASE_URL", raising=False)
    monkeypatch.setenv("BILLCHECK_SQLITE_PATH", str(tmp_path / "app.db"))


def test_app_review_hitl_chat_agent(offline_env):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(APP, default_timeout=600).run()
    assert not at.exception, at.exception
    assert any("Photo / scan" in str(t.label) for t in at.tabs)
    # Review the prefilled fictional bill with HITL on (the default).
    next(b for b in at.button if b.label == "Review bill").click().run()
    assert not at.exception, at.exception
    text = _texts(at)
    if "Paused for your decision" in text:
        assert "Suggestion (" in text
        next(b for b in at.button if b.label == "Approve and continue").click().run()
        assert not at.exception, at.exception
        text = _texts(at)
        if "Paused for your decision" in text:  # letter stage at the revision cap
            next(b for b in at.button if b.label == "Approve and continue").click().run()
            text = _texts(at)
    assert "Router: lanes and priority" in text
    assert "Why each line was flagged" in text
    assert "LLM-as-a-judge" in text
    assert "A patient-friendly summary" in text
    assert "Ask about this bill" in text
    # Bill chat (multi-turn) and an unsafe question.
    at.chat_input[0].set_value("Why was L2 flagged?").run()
    assert not at.exception, at.exception
    at.chat_input[0].set_value("What dose of ibuprofen should I take?").run()
    assert not at.exception, at.exception
    chat_text = " ".join(str(m.markdown[0].value) for m in at.chat_message if m.markdown)
    assert "L2" in chat_text and "dosing" in chat_text
    # Agent mode in the sidebar.
    at.sidebar.text_input[0].set_value("Is 80053 billed with 82040 an NCCI pair?").run()
    next(b for b in at.button if b.label == "Ask").click().run()
    assert not at.exception, at.exception
    assert "source:" in _texts(at)
