"""params.yaml blocks must actually reach the code that `dvc repro` runs."""

import pytest

from billcheck import classifier, llm_eval
from billcheck.config import load_params
from billcheck.mlops import common, prepare


def test_dvc_params_blocks_exist():
    params = load_params()
    for block in ("prepare", "train", "evaluate", "cm_analysis", "drift_stats", "llm_eval", "deploy"):
        assert isinstance(params.get(block), dict), block
    assert params["train"]["cv_splits"] >= 2


def test_build_pipeline_reads_train_params(monkeypatch):
    monkeypatch.setattr(classifier, "params_section", lambda name: {"C": 2.0, "max_iter": 321, "class_weight": "none"})
    monkeypatch.setattr(classifier, "load_params", lambda: {"seed": 7})
    clf = classifier.build_pipeline().named_steps["clf"]
    assert (clf.C, clf.max_iter, clf.class_weight, clf.random_state) == (2.0, 321, None, 7)


def test_prepare_rejects_unsupported_split(monkeypatch):
    monkeypatch.setattr(prepare, "params_section", lambda name: {"split": "random"})
    with pytest.raises(ValueError, match="by_state"):
        prepare.run()


def test_llm_eval_reads_params(monkeypatch, tmp_path):
    monkeypatch.setattr(llm_eval, "params_section", lambda name: {"n_bills": 3, "seed": 1, "n_letters": 1})
    monkeypatch.setattr(llm_eval, "llm_configured", lambda: False)
    monkeypatch.setattr(llm_eval, "reports_dir", lambda: tmp_path)
    report = llm_eval.run()
    assert report["params"]["n_bills"] == 3
    assert report["letters"]["n"] == 1
    assert (tmp_path / "llm_eval.json").is_file()


def test_mlflow_tracking_uri_defaults_to_local_sqlite(monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    assert common.mlflow_tracking_uri().startswith("sqlite:///")
    assert common.mlflow_tracking_uri().endswith("/mlflow.db")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://dagshub.com/u/r.mlflow")
    assert common.mlflow_tracking_uri() == "https://dagshub.com/u/r.mlflow"
