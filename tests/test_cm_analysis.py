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

def test_maybe_plots_respects_threshold(tmp_path):
    """Plots must use the analysis threshold, not a hard-coded 0.5 cut."""
    from billcheck.cm_analysis import analyze, maybe_plots

    y = np.array([1, 1, 0, 0, 1, 0])
    # 0.42 and 0.41 sit between 0.40 and 0.50, so the two cuts disagree.
    proba = np.array([0.9, 0.42, 0.41, 0.1, 0.8, 0.05])
    report = analyze(y, proba, threshold=0.40, n_boot=10, seed=42)
    assert (report["tp"], report["fp"], report["tn"], report["fn"]) == (3, 1, 2, 0)

    low_dir, high_dir = tmp_path / "t40", tmp_path / "t50"
    maybe_plots(y, proba, low_dir, threshold=0.40)
    maybe_plots(y, proba, high_dir, threshold=0.50)
    low = (low_dir / "confusion_matrix.png").read_bytes()
    high = (high_dir / "confusion_matrix.png").read_bytes()
    assert low != high
    assert (low_dir / "confusion_matrix.png").is_file()
