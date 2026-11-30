import json
import logging

from billcheck.logging_config import JsonFormatter, configure


def test_json_formatter_drops_unknown_fields():
    configure()
    rec = logging.LogRecord("billcheck.api", logging.INFO, __file__, 1, "request", (), None)
    rec.request_id = "abc_123"
    rec.route = "/analyze"
    rec.event = "request"
    rec.patient_name = "should-not-appear"
    rec.api_key = "should-not-appear"
    rec.letter = "should-not-appear"
    line = JsonFormatter().format(rec)
    data = json.loads(line)
    assert data["message"] == "request"
    assert data["request_id"] == "abc_123"
    assert data["route"] == "/analyze"
    assert "patient_name" not in data
    assert "api_key" not in data
    assert "letter" not in data
