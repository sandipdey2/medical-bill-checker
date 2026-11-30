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
