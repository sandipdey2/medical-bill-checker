"""Build train/test feature tables from synthetic bills."""

from __future__ import annotations

import json

import pandas as pd
from sklearn.model_selection import train_test_split

from billcheck.classifier import FEATURE_NAMES, features_from_rule_row
from billcheck.config import params_section
from billcheck.extract import Bill
from billcheck.rules import evaluate_bill, load_mue
from billcheck.synth import generate_bills

from .common import processed_dir, write_json


def build_frame(n: int, seed: int) -> pd.DataFrame:
    bills = generate_bills(n=n, seed=seed)
    mue_map = {str(r["code"]): float(r["mue"]) for _, r in load_mue().iterrows()}
    rows = []
    for item in bills:
        bill = Bill.model_validate(item.bill)
        result = evaluate_bill(bill)
        ptp_ids = {h["line_id"] for h in result["ptp"]}
        dup_ids = {h["line_id"] for h in result["duplicates"]}
        for row in result["line_results"]:
            feats = features_from_rule_row(row, ptp_ids, mue_map, dup_ids)
            rec = dict(zip(FEATURE_NAMES, feats))
            rec["y"] = int(bool(row["flagged"]))
            rec["bill_id"] = item.bill_id
            rec["issue"] = item.issue
            rec["code"] = row["code"]
            rec["planted"] = int(row["line_id"] in item.planted_line_ids)
            rows.append(rec)
    return pd.DataFrame(rows)


def run() -> dict:
    cfg = params_section("prepare")
    seed = int(cfg.get("seed") or 42)
    n = int(cfg.get("n_synthetic") or 80)
    test_size = float(cfg.get("test_size") or 0.25)
    frame = build_frame(n=n, seed=seed)
    train, test = train_test_split(frame, test_size=test_size, random_state=seed, stratify=frame["y"])
    dest = processed_dir()
    train_path, test_path = dest / "train.parquet", dest / "test.parquet"
    train.to_parquet(train_path)
    test.to_parquet(test_path)
    summary = {
        "n_synthetic_bills": n,
        "n_train_rows": int(len(train)),
        "n_test_rows": int(len(test)),
        "train_positive_rate": float(train["y"].mean()),
        "test_positive_rate": float(test["y"].mean()),
        "train_path": str(train_path),
        "test_path": str(test_path),
    }
    write_json(dest / "prepare_summary.json", summary)
    return summary


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
