"""Prefect 3 flow for the local MLOps stages.

    python -m billcheck.mlops.flow

prepare -> train (MLflow if installed) -> quality gate -> welch_stats -> cm_analysis -> drift_stats -> evidently drift -> llm_eval.
A QualityGateError fails fast and is not retried. No Prefect Cloud is required.
"""

from __future__ import annotations

from prefect import flow, get_run_logger, task

from billcheck import cm_analysis, drift_stats, llm_eval
from billcheck.mlops import drift, prepare, quality, train, welch_stats
from billcheck.mlops.quality import QualityGateError
from billcheck.paths import reports_dir

from .common import write_json

TASK_RETRIES = 2
TASK_RETRY_DELAY_SECONDS = 10


def retry_unless_gate_failure(task, task_run, state) -> bool:
    try:
        state.result()
    except QualityGateError:
        return False
    except Exception:
        return True
    return False


_retry = {"retries": TASK_RETRIES, "retry_delay_seconds": TASK_RETRY_DELAY_SECONDS, "retry_condition_fn": retry_unless_gate_failure}


@task(name="prepare", **_retry)
def prepare_task() -> dict:
    return prepare.run()


@task(name="train-mlflow", **_retry)
def train_task() -> dict:
    return train.run()


@task(name="quality-gate", **_retry)
def quality_task() -> dict:
    res = quality.run()
    if not res["passed"]:
        raise QualityGateError(f"quality gate failed: {res['failures']}")
    return res


@task(name="welch-stats", **_retry)
def welch_task() -> dict:
    return welch_stats.run()


@task(name="cm-analysis", **_retry)
def cm_task() -> dict:
    return cm_analysis.run()


@task(name="drift-stats", **_retry)
def drift_stats_task() -> dict:
    return drift_stats.run()


@task(name="drift-evidently", **_retry)
def drift_task() -> dict:
    return drift.run()


@task(name="llm-eval", **_retry)
def eval_task() -> dict:
    return llm_eval.run()


@flow(name="billcheck-mlops-pipeline", log_prints=True)
def billcheck_mlops_pipeline() -> dict:
    log = get_run_logger()
    out = {"prepare": prepare_task()}
    out["train"] = train_task()
    out["quality"] = quality_task()
    out["welch_stats"] = welch_task()
    out["cm_analysis"] = cm_task()
    out["drift_stats"] = drift_stats_task()
    out["drift"] = drift_task()
    out["llm_eval"] = eval_task()
    log.info("train ROC-AUC %s", (out["train"] or {}).get("roc_auc"))
    return out


def main() -> dict:
    state = billcheck_mlops_pipeline(return_state=True)
    record = {"flow": "billcheck-mlops-pipeline", "state": state.name}
    if state.is_completed():
        record["result"] = state.result()
    else:
        record["message"] = state.message
    write_json(reports_dir() / "flow_run.json", record)
    print({"flow_state": record["state"]})
    if not state.is_completed():
        raise SystemExit(1)
    return record


if __name__ == "__main__":
    main()
