import numpy as np
import pandas as pd

from billcheck.drift_stats import bh_adjust, compare_numeric, psi


def test_psi_identical_is_low():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, 200)
    assert psi(x, x) < 0.1


def test_compare_detects_shift():
    rng = np.random.default_rng(1)
    ref = pd.DataFrame({"a": rng.normal(0, 1, 200)})
    cur = pd.DataFrame({"a": rng.normal(3, 1, 200)})
    out = compare_numeric(ref, cur, ["a"], n_bins=8, eps=1e-4, psi_stable=0.1, psi_major=0.25, alpha=0.05)
    row = out["numeric"][0]
    assert row["ks_significant"] is True
    assert row["psi"] > 0.1


def test_bh_adjust_monotonic():
    adj = bh_adjust([0.001, 0.02, 0.8])
    assert adj[0] <= adj[1] <= adj[2] + 1e-12
    assert all(0 <= p <= 1 for p in adj)
