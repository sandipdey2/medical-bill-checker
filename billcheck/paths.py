"""Resolve the repository root and the committed sample-data directory."""

from __future__ import annotations

from pathlib import Path


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for p in [here.parent, *here.parents]:
        if (p / "data" / "samples").is_dir() and (p / "params.yaml").is_file():
            return p
        if (p / "data" / "samples").is_dir() and (p / "app.py").is_file():
            return p
    return Path.cwd()


def samples_dir() -> Path:
    return repo_root() / "data" / "samples"


def models_dir() -> Path:
    return repo_root() / "models"


def reports_dir() -> Path:
    return repo_root() / "reports"


def processed_dir() -> Path:
    p = repo_root() / "data" / "processed"
    p.mkdir(parents=True, exist_ok=True)
    return p


def raw_dir() -> Path:
    return repo_root() / "data" / "raw"
