import numpy as np

from billcheck.stats import robust_z_score, welch_t, z_score, line_stats


def test_z_score_and_robust_z():
    values = [10, 12, 11, 13, 10, 12]
    z = z_score(22, values)
    rz = robust_z_score(22, values)
    assert z is not None and z > 3
    assert rz is not None and rz > 3
    assert z_score(11.3, values) is not None
    assert robust_z_score(float(np.median(values)), values) == 0.0 or abs(robust_z_score(float(np.median(values)), values)) < 1e-9


def test_welch_t_separated_groups():
    a = [1, 2, 1.5, 2.2, 1.8]
    b = [10, 11, 9.5, 10.5, 12]
    res = welch_t(a, b)
    assert res is not None
    assert res["p_value"] < 0.05
    assert res["mean_diff"] < 0


def test_line_stats_known_code():
    # 99213 is in the sample rate table
    stats = line_stats("99213", billed=10_000, column="medicare_avg_allowed")
    assert stats["n_reference"] >= 2
    assert stats["robust_z"] is not None
    assert stats["robust_z"] > 3
