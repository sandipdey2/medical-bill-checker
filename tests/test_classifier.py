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
