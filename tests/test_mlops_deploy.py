import pytest

from billcheck.mlops.quality import QualityGateError


def test_quality_gate_module_imports():
    # The gate should be importable in the lean environment.
    assert issubclass(QualityGateError, RuntimeError)


def test_prefect_dry_run_if_installed():
    pytest.importorskip("prefect")
    from billcheck.mlops.deploy import main

    assert main(["--dry-run"]) == 0
