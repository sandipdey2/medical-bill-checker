"""Run a few reviews with whatever observability env is set, then print per-backend send counts.

    python scripts/verify_observability.py [bill.txt ...] [--repeat N] [--out proof.json]

Prints review ids, trace ids, statuses and counts only. Never prints keys, bill text or letters.
With no keys set it still runs (everything is a no-op) and reports that nothing was enabled.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("bills", nargs="*", help="Plain-text bills. Default: the built-in sample bill.")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    from billcheck import loki_push, otel_tracing
    from billcheck import tracing as ls_tracing
    from billcheck.agents import run_review
    from billcheck.sample import SAMPLE_BILL_TEXT

    inputs = [("sample", SAMPLE_BILL_TEXT)] + [(Path(b).name, Path(b).read_text(encoding="utf-8")) for b in args.bills]
    runs = []
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for i in range(args.repeat):
        for name, text in inputs:
            t0 = time.perf_counter()
            res = run_review(text=text, use_llm=not args.no_llm)
            bill = res.get("bill") or {}
            runs.append(
                {
                    "bill": name,
                    "iteration": i,
                    "status": res.get("status"),
                    "extract_method": bill.get("extract_method"),
                    "letter_source": res.get("letter_source"),
                    "n_lines": len(bill.get("lines") or []),
                    "seconds": round(time.perf_counter() - t0, 2),
                }
            )
            print(json.dumps(runs[-1]))
    otel_tracing.flush()
    ls_tracing.flush()
    loki = loki_push.flush(15)
    tgt = loki_push.target()
    report = {
        "started_at_utc": started_at,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "reviews": len(runs),
        "runs": runs,
        "loki": {"mode": tgt["mode"] if tgt else None, **loki},
        "otel": {"config": otel_tracing._STATE["config"], "exports": otel_tracing.stats()},
        "langsmith": {"enabled": ls_tracing.enabled(), "config": ls_tracing._STATE["config"]},
    }
    print(json.dumps({k: v for k, v in report.items() if k != "runs"}, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
