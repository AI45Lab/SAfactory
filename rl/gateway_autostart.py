"""Auto-start a Safactory gateway that fronts the RL llm_proxy.

The buffer server starts the Gateway before the launcher. Both inherit the
same WT SDK settings and the Gateway routes RL_MODEL to the in-process proxy.

Disable with AIEVOBOX_GATEWAY_AUTOSTART=0 to use an external/manual gateway.
"""
from __future__ import annotations

import logging
import os
import subprocess
import time
import urllib.request
from typing import Any, Dict, Optional

import yaml

logger = logging.getLogger("buffer_server")

_gateway_process: Optional[subprocess.Popen] = None


def autostart_enabled() -> bool:
    val = os.environ.get("AIEVOBOX_GATEWAY_AUTOSTART", "1")
    return str(val).strip().lower() not in ("0", "false", "no")


def storage_type_from_env() -> str:
    storage_type = os.environ.get("STORAGE_TYPE", "cloud").strip().lower()
    if storage_type != "cloud":
        raise ValueError(f"Unsupported STORAGE_TYPE: {storage_type!r}")
    return storage_type


def build_gateway_config() -> Dict[str, Any]:
    """Build a gateway config dict routing to the in-process RL llm_proxy."""
    port = int(os.environ.get("AIEVOBOX_GATEWAY_PORT", "8000"))
    route = os.environ.get("RL_MODEL", "default")
    proxy_host = os.environ.get("LLM_PROXY_HOST", "127.0.0.1")
    proxy_port = os.environ.get("LLM_PROXY_PORT", "18890")
    max_concurrency = int(
        os.environ.get("AIEVOBOX_LLM_MAX_CONCURRENCY")
        or os.environ.get("AIEVOBOX_POOL_SIZE")
        or 256
    )
    return {
        "listen_host": "0.0.0.0",
        "listen_port": port,
        "base_session_path": "/v1/sessions",
        "storage_type": storage_type_from_env(),
        "storage_config": {},
        "llm_routes": {
            route: {
                # llm_proxy exposes POST /v1/chat/completions; gateway appends
                # /chat/completions and forwards the session id via header.
                "base_url": f"http://{proxy_host}:{proxy_port}/v1",
                "api_key": None,
                "supports_stream": False,
                "max_concurrency": max_concurrency,
            }
        },
    }


def _readyz_url() -> str:
    host = os.environ.get("AIEVOBOX_GATEWAY_HOST", "127.0.0.1")
    port = os.environ.get("AIEVOBOX_GATEWAY_PORT", "8000")
    return f"http://{host}:{port}/readyz"


def _wait_ready(url: str, timeout_s: float) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if 200 <= resp.status < 300:
                    return True
        except Exception:
            pass
        time.sleep(1.0)
    return False


def ensure_started(*, aievobox_root: str, config_dir: str) -> Optional[subprocess.Popen]:
    """Start the gateway once (idempotent). Returns the process, or None if disabled."""
    global _gateway_process
    if not autostart_enabled():
        logger.info(
            "gateway autostart disabled (AIEVOBOX_GATEWAY_AUTOSTART=0); "
            "assuming an external gateway at %s",
            os.environ.get("AIEVOBOX_GATEWAY_BASE_URL", "<unset>"),
        )
        return None
    if _gateway_process is not None and _gateway_process.poll() is None:
        return _gateway_process

    cfg = build_gateway_config()
    os.makedirs(config_dir, exist_ok=True)
    cfg_path = os.path.join(config_dir, "gateway.rl.generated.yaml")
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)

    cmd = ["python3", "-m", "gateway", "--config", cfg_path]
    logger.info("Starting gateway: %s (config=%s)", " ".join(cmd), cfg_path)
    _gateway_process = subprocess.Popen(cmd, cwd=aievobox_root)

    ready_url = _readyz_url()
    timeout_s = float(os.environ.get("AIEVOBOX_GATEWAY_READY_TIMEOUT_S", "60"))
    if _wait_ready(ready_url, timeout_s=timeout_s):
        logger.info("gateway ready at %s (pid=%s)", ready_url, _gateway_process.pid)
    else:
        logger.error(
            "gateway did not become ready at %s within %.0fs; check logs/gateway.log",
            ready_url,
            timeout_s,
        )
    return _gateway_process


def stop() -> None:
    global _gateway_process
    if _gateway_process is not None and _gateway_process.poll() is None:
        logger.info("Stopping gateway (pid=%s)", _gateway_process.pid)
        _gateway_process.terminate()
        try:
            _gateway_process.wait(timeout=10)
        except Exception:
            _gateway_process.kill()
    _gateway_process = None
