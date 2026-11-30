from billcheck.classifier import FEATURE_NAMES, predict_proba, train
from billcheck.synth import make_classifier_training_set


def test_logistic_regression_fits_synthetic_flags():
    X, y = make_classifier_training_set(n=120, seed=42)
    assert X.shape[1] == len(FEATURE_NAMES)
    assert set(y.tolist()) <= {0, 1}
    pipe = train(X, y)
    proba = predict_proba(pipe, X)
    assert proba.shape == (len(y),)
    # should rank flagged rows higher on average
    if y.sum() and (len(y) - y.sum()):
        assert proba[y == 1].mean() > proba[y == 0].mean()
    clf = pipe.named_steps["clf"]
    assert clf.max_iter == 1000
    assert clf.random_state == 42
    assert pipe.named_steps["scaler"].__class__.__name__ == "StandardScaler"



def test_features_do_not_use_contemporaneous_charges_as_lag_ratio():
    from billcheck.classifier import FEATURE_NAMES, features_from_cms_row

    row = {
        "tot_services": 100,
        "tot_providers": 10,
        "tot_benes": 50,
        "tot_bene_day_services": 80,
        "place_of_service": "O",
        "drug_ind": "N",
        "code": "99213",
        "national_tot_services": 1000,
        "medicare_avg_submitted": 9999.0,
        "medicare_avg_allowed": 1.0,
    }
    feats = features_from_cms_row(row)
    assert feats[FEATURE_NAMES.index("lag_ratio")] == 0.0
    with_lag = features_from_cms_row({**row, "lag_ratio": 2.5})
    assert with_lag[FEATURE_NAMES.index("lag_ratio")] == 2.5


def test_committed_model_matches_feature_vector():
    from billcheck.classifier import load_meta, load_model, model_mismatch_reason

    pipe = load_model()
    assert pipe is not None
    meta = load_meta()
    assert int(pipe.n_features_in_) == len(FEATURE_NAMES)
    assert meta.get("feature_names") == list(FEATURE_NAMES)
    assert model_mismatch_reason(pipe, meta) is None


def test_score_rows_skips_mismatched_model_instead_of_crashing():
    import numpy as np

    from billcheck.classifier import score_rows
    from billcheck.cms_data import extract_available

    rng = np.random.default_rng(0)
    stale = train(rng.normal(size=(60, 7)), np.array([0, 1] * 30))  # old 7-feature model
    rules = {"line_results": [{"line_id": "L1", "code": "99213"}, {"line_id": "L2", "code": "71046"}]}
    notes: list[str] = []
    out = score_rows(rules, pipe=stale, state="CA", notes=notes)
    assert [r["flag_probability"] for r in out] == [None, None]
    if extract_available():
        assert notes and "Classifier scores skipped" in notes[0]
