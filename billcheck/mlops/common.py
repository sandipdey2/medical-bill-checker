"""Shared helpers for local MLOps stages."""

from __future__ import annotations

import json
from pathlib import Path

from billcheck.paths import reports_dir, repo_root


def write_json(path: Path, obj: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    return path


def processed_dir() -> Path:
    p = repo_root() / "data" / "processed"
    p.mkdir(parents=True, exist_ok=True)
    return p


def metrics_path(name: str) -> Path:
    return reports_dir() / name
