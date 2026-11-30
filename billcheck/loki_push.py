"""Optional direct push of review events to Grafana Cloud Loki over HTTP (no Alloy needed).

Two env-gated modes; with neither configured this is a no-op. BILLCHECK_LOKI=0 turns it off.

- Native Loki push:  LOKI_URL (e.g. https://logs-prod-021.grafana.net) + LOKI_USER + LOKI_API_KEY
                     -> POST {LOKI_URL}/loki/api/v1/push with labels service_name and deployment_environment.
- Grafana Cloud OTLP: GRAFANA_OTLP_ENDPOINT (e.g. https://otlp-gateway-prod-us-west-0.grafana.net/otlp)
                     + GRAFANA_INSTANCE_ID (stack id) + GRAFANA_CLOUD_TOKEN (glc_ token with logs:write)
                     -> POST {endpoint}/v1/logs. Grafana Cloud stores these in Loki with
                     service_name="billcheck".

Either way the log line is the same allow-listed JSON written to stdout, so the LogQL in
monitoring/grafana/dashboards/billcheck_logs.json works for both. Sends run on one background
thread with a short timeout so a slow or failing endpoint never blocks or breaks a review.
"""

from __future__ import annotations

import atexit
import base64
import json
import logging
import os
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, wait

log = logging.getLogger("billcheck.loki")
SERVICE = "billcheck"
_OFF = ("0", "false", "no", "off")
_LOCK = threading.Lock()
_STATE: dict = {"executor": None, "futures": [], "stats": {"sent": 0, "failed": 0, "last_status": None}}


def environment(env=None) -> str:
    env = os.environ if env is None else env
    if env.get("BILLCHECK_ENV"):
        return str(env["BILLCHECK_ENV"])
    return "streamlit-cloud" if os.path.isdir("/mount/src") else "local"


def target(env=None) -> dict | None:
    """Return {mode, url, user, token} or None. Values are never logged."""
    env = os.environ if env is None else env
    if str(env.get("BILLCHECK_LOKI", "1")).strip().lower() in _OFF:
        return None
    if env.get("LOKI_URL") and env.get("LOKI_USER") and env.get("LOKI_API_KEY"):
        url = env["LOKI_URL"].strip().rstrip("/")
        if not url.endswith("/loki/api/v1/push"):
            url += "/loki/api/v1/push"
        return {"mode": "loki", "url": url, "user": env["LOKI_USER"].strip(), "token": env["LOKI_API_KEY"].strip()}
    if env.get("GRAFANA_OTLP_ENDPOINT") and env.get("GRAFANA_INSTANCE_ID") and env.get("GRAFANA_CLOUD_TOKEN"):
        url = env["GRAFANA_OTLP_ENDPOINT"].strip().rstrip("/")
        if not url.endswith("/v1/logs"):
            url += "/v1/logs"
        return {
            "mode": "otlp",
            "url": url,
            "user": env["GRAFANA_INSTANCE_ID"].strip(),
            "token": env["GRAFANA_CLOUD_TOKEN"].strip(),
        }
    return None


def enabled() -> bool:
    return target() is not None


def build_payload(event: dict, mode: str, env_name: str, ts_ns: int | None = None) -> dict:
    ts_ns = ts_ns or time.time_ns()
    line = json.dumps(event, separators=(",", ":"), default=str)
    if mode == "loki":
        return {
            "streams": [
                {
                    "stream": {"service_name": SERVICE, "deployment_environment": env_name},
                    "values": [[str(ts_ns), line]],
                }
            ]
        }
    # No per-record attributes: they would become structured metadata and collide with
    # the fields LogQL's `| json` extracts from the body.
    return {
        "resourceLogs": [
            {
                "resource": {
                    "attributes": [
                        {"key": "service.name", "value": {"stringValue": SERVICE}},
                        {"key": "deployment.environment", "value": {"stringValue": env_name}},
                    ]
                },
                "scopeLogs": [
                    {
                        "scope": {"name": "billcheck.loki_push"},
                        "logRecords": [
                            {
                                "timeUnixNano": str(ts_ns),
                                "severityText": str(event.get("level") or "info").upper(),
                                "body": {"stringValue": line},
                            }
                        ],
                    }
                ],
            }
        ]
    }


def _send(tgt: dict, payload: dict) -> int:
    import httpx

    auth = base64.b64encode(f"{tgt['user']}:{tgt['token']}".encode()).decode()
    try:
        resp = httpx.post(
            tgt["url"],
            json=payload,
            headers={"Authorization": f"Basic {auth}", "Content-Type": "application/json"},
            timeout=5.0,
        )
        code = resp.status_code
    except Exception as e:
        code = -1
        log.debug("loki push failed: %s", type(e).__name__)
    with _LOCK:
        st = _STATE["stats"]
        st["last_status"] = code
        st["sent" if 200 <= code < 300 else "failed"] += 1
    return code


def push(event: dict, env=None) -> Future | None:
    """Queue one allow-listed event for Loki. Returns the Future (or None when disabled)."""
    tgt = target(env)
    if tgt is None:
        return None
    payload = build_payload(event, tgt["mode"], environment(env))
    with _LOCK:
        if _STATE["executor"] is None:
            _STATE["executor"] = ThreadPoolExecutor(max_workers=1, thread_name_prefix="billcheck-loki")
        fut = _STATE["executor"].submit(_send, tgt, payload)
        _STATE["futures"] = [f for f in _STATE["futures"] if not f.done()] + [fut]
    return fut


def flush(timeout: float = 10.0) -> dict:
    with _LOCK:
        pending = list(_STATE["futures"])
    if pending:
        wait(pending, timeout=timeout)
    return stats()


def stats() -> dict:
    with _LOCK:
        return dict(_STATE["stats"])


atexit.register(flush, 3.0)
