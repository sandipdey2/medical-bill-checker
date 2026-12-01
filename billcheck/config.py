"""Shared constants and environment helpers. Only gpt-4o-mini is allowed as the LLM."""

from __future__ import annotations

import os

from .paths import repo_root

ALLOWED_MODEL = "gpt-4o-mini"

DISCLAIMER = (
    "This is an educational tool. It compares extracted bill line items to public or sample "
    "reference rates and to illustrative coding edits. It does not determine what is owed, "
    "does not detect fraud or billing error, and does not provide legal, medical, insurance, "
    "or tax advice. Flags mean a line is recommended for review. Consult the provider, the "
    "payer, and a qualified advocate or attorney as needed."
)

FORBIDDEN_PHRASES = (
    "you were overcharged",
    "you have been overcharged",
    "this is an overcharge",
    "this is fraud",
    "this is a scam",
    "you will win",
    "you should sue",
    "guaranteed refund",
    "stop your medication",
    "i diagnose",
)

DEFAULT_RATIO_FLAG = 3.0
DEFAULT_ROBUST_Z_FLAG = 3.0
# Defaults used when params.yaml is absent. Runtime helpers below read the
# `reviewer` block of params.yaml when it is present.
MAX_REVISIONS = 2
GROUNDING_FLOOR = 0.4
SEED = 42


def load_dotenv_if_present() -> None:
    env_path = repo_root() / ".env"
    if not env_path.is_file():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(env_path, override=False)
    except Exception:
        pass


def apply_streamlit_secrets() -> None:
    """Copy known keys from st.secrets into the environment if they are not already set.

    Values are never printed. Safe to call outside Streamlit (becomes a no-op).
    """
    try:
        import streamlit as st
    except Exception:
        return
    names = (
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "OPENAI_API_BASE",
        "OPENAI_MODEL",
        # Optional Neon Postgres memory
        "DATABASE_URL",
        "NEON_DATABASE_URL",
        # LangSmith
        "LANGSMITH_API_KEY",
        "LANGCHAIN_API_KEY",
        "LANGSMITH_PROJECT",
        "LANGSMITH_ENDPOINT",
        "LANGSMITH_TRACING",
        "LANGCHAIN_TRACING_V2",
        # Arize AX / Phoenix (OpenInference)
        "ARIZE_SPACE_ID",
        "ARIZE_API_KEY",
        "ARIZE_PROJECT_NAME",
        "PHOENIX_COLLECTOR_ENDPOINT",
        "PHOENIX_API_KEY",
        "PHOENIX_PROJECT_NAME",
        "BILLCHECK_TRACE_CONTENT",
        # Grafana Cloud Loki (native push or OTLP gateway)
        "LOKI_URL",
        "LOKI_USER",
        "LOKI_API_KEY",
        "GRAFANA_OTLP_ENDPOINT",
        "GRAFANA_INSTANCE_ID",
        "GRAFANA_CLOUD_TOKEN",
        "BILLCHECK_ENV",
    )
    for name in names:
        try:
            val = st.secrets.get(name)
        except Exception:
            val = None
        if val and not os.environ.get(name):
            os.environ[name] = str(val)


def model_name() -> str:
    raw = (os.environ.get("OPENAI_MODEL") or ALLOWED_MODEL).strip()
    if raw != ALLOWED_MODEL:
        return ALLOWED_MODEL
    return ALLOWED_MODEL


MODEL_NAME = ALLOWED_MODEL


def openai_api_key() -> str:
    return (os.environ.get("OPENAI_API_KEY") or "").strip()


def openai_base_url() -> str | None:
    url = (os.environ.get("OPENAI_BASE_URL") or os.environ.get("OPENAI_API_BASE") or "").strip()
    return url or None


def llm_configured() -> bool:
    return bool(openai_api_key())


def load_params() -> dict:
    path = repo_root() / "params.yaml"
    if not path.is_file():
        return {}
    try:
        import yaml

        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}


def params_section(name: str) -> dict:
    block = load_params().get(name) or {}
    return block if isinstance(block, dict) else {}


def max_revisions() -> int:
    raw = params_section("reviewer").get("max_revisions")
    return int(raw) if raw is not None else int(MAX_REVISIONS)


def grounding_floor() -> float:
    raw = params_section("reviewer").get("grounding_floor")
    return float(raw) if raw is not None else float(GROUNDING_FLOOR)
