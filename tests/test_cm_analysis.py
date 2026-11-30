import numpy as np

from billcheck.cm_analysis import expected_calibration_error, wilson_interval, analyze


def test_wilson_interval_reasonable():
    low, high = wilson_interval(18, 20)
    assert 0 <= low <= 0.9 <= high <= 1
    assert high > low


def test_analyze_on_synthetic_scores():
    rng = np.random.default_rng(42)
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
    p = np.clip(y + rng.normal(0, 0.1, size=len(y)), 0, 1)
    report = analyze(y, p, n_boot=50, seed=42)
    assert report["tp"] + report["fn"] == 6
    assert 0 <= report["precision"] <= 1
    low, high = report["recall_wilson"]
    assert low <= report["recall"] + 1e-12
    assert report["recall"] <= high + 1e-12
    assert 0 <= report["ece"] <= 1
    assert "bootstrap" in report


def test_ece_perfect_is_near_zero():
    y = np.array([0, 0, 1, 1], dtype=float)
    p = y.copy()
    assert expected_calibration_error(y, p, n_bins=2) < 1e-9
