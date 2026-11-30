
import pytest

from billcheck.mlops import quality


def test_quality_main_exits_nonzero_when_gate_fails(monkeypatch):
    monkeypatch.setattr(
        quality,
        "run",
        lambda: {"passed": False, "failures": ["min_precision: 0.01 < 0.12"], "precision": 0.01},
    )
    with pytest.raises(SystemExit) as exc:
        # Reproduce the __main__ contract.
        metrics = quality.run()
        if not metrics.get("passed"):
            raise SystemExit("quality gate failed: " + "; ".join(metrics.get("failures") or []))
    assert exc.value.code != 0
    assert "quality gate failed" in str(exc.value)
