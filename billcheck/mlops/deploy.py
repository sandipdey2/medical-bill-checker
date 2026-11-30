"""Serve the MLOps flow as a scheduled Prefect deployment on this machine.

    python -m billcheck.mlops.deploy --dry-run
    python -m billcheck.mlops.deploy

Uses Prefect 3 flow.serve() / to_deployment. No work pool, Docker, or Prefect Cloud.
"""

from __future__ import annotations

import argparse
import json

from prefect.flows import EntrypointType
from prefect.schedules import Cron

from billcheck.config import params_section

from .flow import billcheck_mlops_pipeline


def build_deployment(name: str | None = None, cron: str | None = None, timezone: str | None = None, paused: bool | None = None):
    cfg = params_section("deploy")
    return billcheck_mlops_pipeline.to_deployment(
        name=name or cfg.get("name") or "weekly-local",
        schedule=Cron(cron or cfg.get("cron") or "0 6 * * 1", timezone=timezone or cfg.get("timezone") or "America/Los_Angeles"),
        tags=list(cfg.get("tags") or ["billcheck"]),
        description=cfg.get("description"),
        paused=cfg.get("paused", False) if paused is None else paused,
        entrypoint_type=EntrypointType.MODULE_PATH,
    )


def describe(dep) -> dict:
    sched = dep.schedules[0].schedule
    return {
        "deployment": f"{billcheck_mlops_pipeline.name}/{dep.name}",
        "cron": sched.cron,
        "timezone": sched.timezone,
        "tags": list(dep.tags),
        "paused": dep.paused,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name")
    ap.add_argument("--cron")
    ap.add_argument("--timezone")
    ap.add_argument("--paused", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    dep = build_deployment(args.name, args.cron, args.timezone, paused=True if args.paused else None)
    info = describe(dep)
    print(json.dumps(info, indent=2))
    if args.dry_run:
        return 0
    from prefect import serve

    serve(dep, pause_on_shutdown=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
