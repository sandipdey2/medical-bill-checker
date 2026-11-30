from billcheck.llm_errors import describe_llm_error, error_type


class _FakeAPIError(Exception):
    def __init__(self):
        super().__init__("Error code: 401 - Incorrect API key provided: sk-abcdef1234567890XYZ")
        self.status_code = 401
        self.body = {"error": {"message": "Incorrect API key provided: sk-abcdef1234567890XYZ"}}


def test_describe_masks_keys_and_keeps_status():
    text = describe_llm_error(_FakeAPIError())
    assert text.startswith("_FakeAPIError (HTTP 401): Incorrect API key provided")
    assert "sk-abcdef" not in text
    assert error_type(text) == "_FakeAPIError"


def test_plain_exception():
    assert describe_llm_error(TimeoutError("timed out")) == "TimeoutError: timed out"


def test_writer_failure_is_reported_not_hidden(sample_bill_text, monkeypatch):
    """A failing gpt-4o-mini call still yields a reviewed template letter, plus the reason."""
    from billcheck.agents import run_review

    def broken(locked, feedback="", previous_letter=""):
        raise _FakeAPIError()

    monkeypatch.setattr("billcheck.writer.llm_letter", broken)
    monkeypatch.setattr("billcheck.writer.llm_configured", lambda: True)
    result = run_review(text=sample_bill_text, use_llm=True)
    assert result.get("letter_source") == "template_fallback"
    assert result.get("status") == "accepted"
    assert "HTTP 401" in (result.get("letter_error") or "")
    assert "sk-abcdef" not in (result.get("letter_error") or "")


def test_review_log_carries_error_type_only():
    from billcheck.logging_config import review_event

    summary = review_event(
        {"letter_source": "template_fallback", "letter_error": "AuthenticationError (HTTP 401): bad key",
         "bill": {"extract_method": "regex_fallback", "extract_error": "AuthenticationError (HTTP 401): bad key"}},
    )
    assert summary["letter_error_type"] == "AuthenticationError"
    assert summary["extract_error_type"] == "AuthenticationError"
    assert "bad key" not in str(summary)
