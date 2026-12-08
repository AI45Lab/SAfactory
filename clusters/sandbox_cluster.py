from __future__ import annotations

import asyncio
import hashlib
import logging
import shlex
import time
import uuid
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path, PurePosixPath
from threading import Event
from typing import Any, Dict, Mapping
from urllib.parse import urlsplit

import httpx

from manager.binding_plan import BindingPlan
from manager.episode_common import safe_path_part
from manager.simulation_config import _build_sandbox_network_policy, _normalize_sandbox_config
from manager.types import PoolEntry

from .base import ClusterBackend, RuntimeConfigurationError

log = logging.getLogger("clusters.sandbox_cluster")


def _validate_harbor_s3_volumes(bundle_root: Any, cfg: Mapping[str, Any]) -> None:
    root = PurePosixPath(bundle_root) if isinstance(bundle_root, str) else PurePosixPath()
    if (
        not root.is_relative_to("/work") or root == PurePosixPath("/work")
        or ".." in root.parts or str(root) != bundle_root or "\0" in str(root)
    ):
        raise RuntimeConfigurationError("Harbor S3 bundle_root must be a normalized directory below /work")

    required = {
        root / "bin": True,
        root / "shared-images": True,
        PurePosixPath(cfg["result_artifact_root"]): False,
    }
    volumes = cfg["volumes"]
    mounts = {
        PurePosixPath(str(volume.get("mountPath") or "")): volume.get("readOnly", False)
        for volume in volumes
    }
    if len(volumes) != len(required) or mounts != required:
        raise RuntimeConfigurationError(
            "Harbor S3 volumes must mount only bundle_root/bin and bundle_root/shared-images read-only "
            "and /sandbox-data/results read-write"
        )
    for volume in volumes:
        subpath = volume.get("subPath")
        source = PurePosixPath(subpath) if isinstance(subpath, str) else PurePosixPath()
        if (
            not source.parts or source.is_absolute() or ".." in source.parts
            or subpath != subpath.strip() or "\\" in subpath or "\0" in subpath
            or (volume.get("name") or "project-default-afs") not in ("project-default-afs", "shared")
        ):
            raise RuntimeConfigurationError("Harbor S3 volumes must use relative AFS subPaths")


def _with_bundle_volumes(cfg: Mapping[str, Any], env_params: Mapping[str, Any]) -> Dict[str, Any]:
    overrides = env_params.get("bundle_volumes")
    if overrides is None:
        return dict(cfg)
    if not isinstance(overrides, Mapping) or set(overrides) != {"bin", "shared_images"}:
        raise RuntimeConfigurationError(
            "env_params.bundle_volumes must contain exactly bin and shared_images"
        )
    if any(not isinstance(overrides[key], str) or not overrides[key].strip() for key in overrides):
        raise RuntimeConfigurationError("env_params.bundle_volumes values must be non-empty strings")
    # Two mounts sharing one subPath passes validation but is always a mistake:
    # bin would shadow shared-images (or the reverse) inside the Sandbox.
    if PurePosixPath(overrides["bin"]) == PurePosixPath(overrides["shared_images"]):
        raise RuntimeConfigurationError(
            "env_params.bundle_volumes bin and shared_images must point at different subPaths"
        )
    root = str(env_params.get("bundle_root") or "").rstrip("/")
    if not root.startswith("/"):
        raise RuntimeConfigurationError("env_params.bundle_root is required for bundle_volumes")
    targets = {
        PurePosixPath(f"{root}/bin"): overrides["bin"],
        PurePosixPath(f"{root}/shared-images"): overrides["shared_images"],
    }
    volumes = [dict(volume) for volume in cfg["volumes"]]
    replaced = 0
    for volume in volumes:
        # _validate_harbor_s3_volumes compares mountPaths as PurePosixPath, so a
        # trailing slash is tolerated there; compare the same way or the override
        # fails with a message that points at nothing.
        mount_path = PurePosixPath(str(volume.get("mountPath") or ""))
        if mount_path in targets:
            volume["subPath"] = str(targets[mount_path])
            replaced += 1
    if replaced != 2:
        raise RuntimeConfigurationError(
            "bundle_volumes requires <bundle_root>/bin and <bundle_root>/shared-images mounts"
        )
    return {**cfg, "volumes": volumes}


def _resolve_harbor_volumes(
    cfg: Mapping[str, Any], env_name: str, env_params: Mapping[str, Any],
) -> Dict[str, Any]:
    """Apply per-row bundle volume overrides for a Harbor S3 episode.

    ``bundle_volumes`` is launcher-side state: it is only meaningful together
    with an S3 ``bundle_source``. Any other combination is rejected instead of
    silently mounting the start config's default subPaths.
    """
    source = env_params.get("bundle_source")
    harbor_s3 = (
        str(env_name) == "harbor"
        and isinstance(source, Mapping)
        and source.get("type") == "s3"
    )
    if harbor_s3:
        resolved = _with_bundle_volumes(cfg, env_params)
        _validate_harbor_s3_volumes(env_params.get("bundle_root"), resolved)
        return resolved
    if env_params.get("bundle_volumes") is not None:
        raise RuntimeConfigurationError(
            "env_params.bundle_volumes requires env_name 'harbor' with "
            "env_params.bundle_source.type 's3'"
        )
    return dict(cfg)


def sandbox_results_setup_command(result_dir: str) -> str:
    """Create a shared results directory and verify it using this instance's UID."""
    path = Path(result_dir)
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError("Sandbox results directory must be an absolute path without '..'")
    target = shlex.quote(str(path))
    ancestors = " ".join(shlex.quote(str(item)) for item in (*reversed(path.parents), path))
    probe = shlex.quote(str(path / ".safactory-write-XXXXXX"))
    return (
        "( "
        f"for directory in {ancestors}; do "
        '[ ! -L "$directory" ] || exit 1; done && '
        # Restrict umask to directory creation; the runner may contain credentials.
        f"(umask 000; mkdir -p -- {target}) && "
        # A different instance may own an already shared directory.
        f"(chmod -- a+rwX {target} 2>/dev/null || true) && "
        f"probe=$(mktemp {probe}) && "
        'printf safactory > "$probe" && rm -- "$probe"'
        " ) || { "
        "printf '%s\\n' SAFACTORY_RESULTS_NOT_WRITABLE >&2; "
        "id >&2; "
        "printf '%s\\n' /proc/self/uid_map /proc/self/gid_map >&2; "
        "cat /proc/self/uid_map /proc/self/gid_map >&2 2>/dev/null || true; "
        f"stat -c '%a %u:%g %n' -- {target} >&2 2>/dev/null || ls -ld -- {target} >&2; "
        f"findmnt -T {target} >&2 2>/dev/null || true; "
        "exit 73; }"
    )


@dataclass(frozen=True, slots=True)
class SandboxCommandOutput:
    exit_code: int
    stdout: str
    stderr: str

    @classmethod
    def from_sdk(cls, result: Any) -> "SandboxCommandOutput":
        logs = getattr(result, "logs", None)

        def stream_text(name: str) -> str:
            values = getattr(logs, name, []) if logs is not None else []
            if isinstance(values, str):
                return values
            return "".join(str(getattr(item, "text", item)) for item in (values or []))

        exit_code = getattr(result, "exit_code", getattr(result, "code", None))
        if exit_code is None:
            raise RuntimeError(f"Sandbox command ended without a completion status: {getattr(result, 'error', None)}")
        return cls(int(exit_code), stream_text("stdout"), stream_text("stderr"))


@dataclass(slots=True)
class SandboxRuntimeHandle:
    """One instance's async execd services, separate from lifecycle clients."""

    id: str
    commands: Any
    files: Any
    _service: Any
    _connection: Any
    cancel_timeout_s: float = 10.0
    _active_commands: set[asyncio.Task] = field(default_factory=set, repr=False)
    _closed: bool = False

    def get_endpoint(self, port: int) -> Any:
        return self._service.get_sandbox_endpoint(
            self.id, port, self._connection.use_server_proxy,
        )

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        tasks = self._active_commands - {asyncio.current_task()}
        for task in tasks:
            task.cancel()
        try:
            await asyncio.wait_for(
                asyncio.gather(*tasks, return_exceptions=True),
                timeout=self.cancel_timeout_s + 1.0,
            )
        finally:
            await self._connection.close_transport_if_owned()


async def run_sandbox_command(sandbox: Any, command: str, *, timeout_s: float) -> SandboxCommandOutput:
    from opensandbox.models.execd import ExecutionHandlers, RunCommandOpts

    execution_id = ""

    async def on_init(event: Any) -> None:
        nonlocal execution_id
        execution_id = str(event.id or "")

    active = getattr(sandbox, "_active_commands", None)
    if getattr(sandbox, "_closed", False) or active:
        raise RuntimeError("Sandbox instance is closed or already running a command")

    async def invoke() -> SandboxCommandOutput:
        try:
            result = await sandbox.commands.run(
                command,
                opts=RunCommandOpts(timeout=timedelta(seconds=float(timeout_s))),
                handlers=ExecutionHandlers(on_init=on_init),
            )
            return SandboxCommandOutput.from_sdk(result)
        except (Exception, asyncio.CancelledError):
            # Losing the SSE stream does not stop the remote process. Finish
            # interruption before another command can start, even if cancelled.
            if execution_id:
                interruption = asyncio.create_task(asyncio.wait_for(
                    sandbox.commands.interrupt(execution_id),
                    timeout=float(getattr(sandbox, "cancel_timeout_s", 10.0)),
                ))
                while not interruption.done():
                    try:
                        await asyncio.shield(interruption)
                    except asyncio.CancelledError:
                        continue
                    except Exception:
                        break
                try:
                    interruption.result()
                except (Exception, asyncio.CancelledError):
                    log.warning("failed to interrupt Sandbox command: sandbox=%s execution=%s", sandbox.id, execution_id, exc_info=True)
            raise

    task = asyncio.create_task(invoke())
    if active is not None:
        active.add(task)
    try:
        return await asyncio.wait_for(task, timeout=max(0.001, float(timeout_s)))
    finally:
        if active is not None:
            active.discard(task)


class SandboxClusterBackend(ClusterBackend):
    """DeepEnv allocator using the lifecycle API and OpenSandbox execd SDK."""

    runtime = "sandbox"

    def __init__(self, *, cluster_cfg: Dict[str, Any] | None = None) -> None:
        self._cluster_cfg = dict(cluster_cfg or {})
        self._sandbox_cfg = dict(self._cluster_cfg.get("sandbox", {}) or {})
        self._env_types = dict(self._cluster_cfg.get("env_types", {}) or {})
        self._resolved_configs: Dict[str, Dict[str, Any]] = {}
        self.startup_concurrency = max(1, int(self._sandbox_cfg.get("startup_concurrency", 8) or 8))
        self._instances: Dict[str, Any] = {}
        self._connection: Any | None = None
        self._service: Any | None = None
        self._manager: Any | None = None
        self._clients: Dict[tuple[Any, ...], tuple[Any, Any, Any]] = {}
        self._instance_managers: Dict[str, Any] = {}

    async def start(self, plan: BindingPlan) -> None:
        if not plan.env_to_image:
            log.warning("empty Sandbox binding plan")
            return
        for env_name in plan.env_to_image:
            cfg = self._config_for_env(env_name)
            if not cfg.get("api_key"):
                key_env = str(cfg.get("api_key_env") or "OPEN_SANDBOX_API_KEY")
                raise ValueError(f"Sandbox API key is required; set {key_env} or sandbox.api_key")
            if not str(cfg.get("project") or cfg.get("extensions", {}).get("project") or "").strip():
                project_env = str(cfg.get("project_env") or "OPEN_SANDBOX_PROJECT")
                raise ValueError(f"Sandbox project is required; set {project_env} or sandbox.project")
            await self._ensure_sdk_clients(cfg)
        log.debug("Sandbox backend ready for %d agent image(s)", len(plan.env_to_image))

    async def allocate(
        self,
        *,
        row_id: Any,
        env_name: str,
        env_id: str,
        image: str,
        env_params: Dict[str, Any],
        group_id: str,
    ) -> PoolEntry:
        cfg = _resolve_harbor_volumes(
            self._config_for_env(env_name), env_name, env_params,
        )
        run_command = str(cfg.get("run_command") or "").strip()
        if not run_command:
            raise ValueError(f"Sandbox run_command is required for agent {env_name!r}")
        command_timeout_s = float(cfg.get("command_timeout_s", 720.0) or 720.0)

        log.info("Creating Sandbox: agent=%s id=%s", env_name, env_id)
        sandbox_id, sandbox = await self._create_sandbox(
            image=image,
            cfg=cfg,
        )
        try:
            endpoint = await asyncio.to_thread(
                sandbox.get_endpoint,
                int(cfg.get("command_port", 44772) or 44772),
            )
            await self._check_gateway_connectivity(
                sandbox, cfg, timeout_s=float(cfg["bootstrap_timeout_s"]),
            )
            resume_session_id = ""
            if (
                env_name == "harbor"
                and cfg["extensions"].get("runtimeClassName") == "kata"
                and env_id in self._cluster_cfg.get("resume_session_ids", ())
            ):
                resume_session_id = env_id
            run_command, runner_path = await self._prepare_instance(sandbox, cfg, resume_session_id)
        except (Exception, asyncio.CancelledError):
            try:
                await self._terminate(sandbox_id, sandbox)
            except Exception:
                log.warning("failed to clean up Sandbox after allocation error", exc_info=True)
            raise

        resource_id = sandbox_id or f"sandbox-{env_id}"
        if isinstance(endpoint, str):
            endpoint_url = endpoint
        elif isinstance(endpoint, Mapping):
            endpoint_url = str(endpoint.get("endpoint") or endpoint.get("url") or "")
        else:
            endpoint_url = str(
                getattr(endpoint, "endpoint", "")
                or getattr(endpoint, "url", "")
                or ""
            )
        if endpoint_url and not endpoint_url.startswith(("http://", "https://")):
            endpoint_url = f"{str(cfg.get('protocol') or 'http')}://{endpoint_url}"
        endpoint_headers = (
            dict(endpoint.get("headers", {}) or {})
            if isinstance(endpoint, Mapping)
            else dict(getattr(endpoint, "headers", {}) or {})
        )
        self._instances[resource_id] = sandbox
        return PoolEntry(
            env_name=str(env_name),
            env_id=str(env_id),
            row_id=row_id,
            image=str(image),
            job_name=resource_id,
            env_params=dict(env_params or {}),
            group_id=str(group_id or ""),
            status="ready",
            runtime=self.runtime,
            runtime_config={
                "command_timeout_s": command_timeout_s,
                "runner_path": runner_path,
                "endpoint": endpoint_url,
                "endpoint_headers": endpoint_headers,
                "env": dict(cfg.get("env", {}) or {}),
                "gateway_base_url": str(cfg.get("gateway_base_url") or ""),
                "result_artifact_root": str(cfg.get("result_artifact_root") or ""),
            },
            runtime_handle=sandbox,
            resource_id=resource_id,
            resource_name=resource_id,
            workdir=str(cfg.get("workdir") or ""),
            run_command=run_command,
            result_mode=str(cfg.get("result_mode") or "json").strip().lower(),
            reuse_container=False,
        )

    async def release(self, entry: PoolEntry, *, succeeded: bool) -> None:
        del succeeded
        if bool(self._config_for_env(entry.env_name).get("cleanup_on_finish", True)):
            await self.remove(entry)
            return
        sandbox = self._instances.pop(entry.resource_id, None) or entry.runtime_handle
        self._instance_managers.pop(entry.resource_id, None)
        if sandbox is not None:
            await sandbox.close()
        log.info("preserving Sandbox instance after run: %s", entry.resource_id)

    async def remove(self, entry: PoolEntry) -> None:
        sandbox = self._instances.pop(entry.resource_id, None) or entry.runtime_handle
        if sandbox is None:
            return
        try:
            await self._terminate(entry.resource_id, sandbox)
        except Exception:
            log.warning("failed to delete Sandbox instance %s", entry.resource_id, exc_info=True)

    async def close(self) -> None:
        instances = {
            **dict.fromkeys(self._instance_managers),
            **self._instances,
        }
        self._instances.clear()
        results = await asyncio.gather(
            *(self._terminate(sandbox_id, sandbox) for sandbox_id, sandbox in instances.items()),
            return_exceptions=True,
        )
        for sandbox_id, result in zip(instances, results):
            if isinstance(result, Exception):
                log.warning("failed to delete Sandbox instance %s during shutdown: %s", sandbox_id, result)
        clients = list(self._clients.values())
        self._clients.clear()
        self._instance_managers.clear()
        self._manager = None
        self._service = None
        self._connection = None
        for connection, _, manager in clients:
            try:
                await asyncio.to_thread(manager.close)
            except Exception:
                log.warning("failed to close Sandbox manager", exc_info=True)
            finally:
                close_transport = getattr(connection, "close_transport_if_owned", None)
                if callable(close_transport):
                    try:
                        await asyncio.to_thread(close_transport)
                    except Exception:
                        log.warning("failed to close Sandbox transport", exc_info=True)

    def _config_for_env(self, env_name: str) -> Dict[str, Any]:
        env_name = str(env_name)
        if env_name in self._resolved_configs:
            return self._resolved_configs[env_name]
        env_cfg = dict(self._env_types.get(env_name, {}) or {})
        # Resolve credentials and validate cross-field constraints after overrides.
        # A backend's configuration is fixed for its lifetime, including release.
        cfg = _normalize_sandbox_config(
            self._sandbox_cfg, agent_overrides=env_cfg.get("sandbox", {}) or {},
        )
        cfg["gateway_base_url"] = cfg["gateway_base_url"] or str(
            self._cluster_cfg.get("gateway_base_url") or ""
        ).strip()
        self._resolved_configs[env_name] = cfg
        return cfg

    async def _create_sandbox(
        self,
        *,
        image: str,
        cfg: Dict[str, Any],
    ) -> tuple[str, Any]:
        extensions = dict(cfg.get("extensions", {}) or {})
        if "environmentId" in extensions or "environment_id" in extensions:
            raise ValueError(
                "Sandbox mode creates instances directly via the API and does not support "
                "extensions.environmentId; configure sandbox.project, image, and volumes instead"
            )
        extensions = {str(key): str(value) for key, value in extensions.items()}
        extensions["project"] = str(extensions.get("project") or cfg.get("project") or "").strip()
        if not extensions["project"]:
            raise ValueError("Sandbox project is required; set OPEN_SANDBOX_PROJECT or sandbox.project")
        connection, _, manager = await self._ensure_sdk_clients(cfg)
        entrypoint = cfg.get("idle_entrypoint") or ["tail", "-f", "/dev/null"]
        if isinstance(entrypoint, str):
            entrypoint = shlex.split(entrypoint)
        metadata = {
            "source": "safactory",
            "runtime": "sandbox",
            **{str(key): str(value) for key, value in dict(cfg.get("metadata", {}) or {}).items()},
        }
        payload: Dict[str, Any] = {
            "image": {"uri": image},
            "entrypoint": list(entrypoint),
            "env": {str(key): str(value) for key, value in dict(cfg.get("env", {}) or {}).items()},
            "metadata": metadata,
            "timeout": int(cfg.get("lifecycle_minutes", 120) or 120) * 60,
            "resourceRequests": dict(cfg.get("resource", {}) or {}),
            "ports": [{
                "containerPort": int(cfg.get("command_port", 44772) or 44772),
                "name": "execd",
                "protocol": "tcp",
                "purpose": "system service",
            }],
            "extensions": extensions,
        }
        policy = _build_sandbox_network_policy(cfg["network"])
        payload["networkPolicy"] = policy
        # Normalization keeps input mounts and adds a writable results volume.
        payload["volumes"] = list(cfg["volumes"])
        deadline = time.monotonic() + float(cfg.get("create_timeout_s", 600.0))
        sandbox_id = ""
        cancelled_create = Event()
        create_task = asyncio.create_task(asyncio.to_thread(
            self._post_sandbox, {**cfg, "_cancelled_create": cancelled_create}, payload,
        ))
        try:
            created = await asyncio.wait_for(
                asyncio.shield(create_task),
                timeout=max(0.001, deadline - time.monotonic()),
            )
            sandbox_id = str(created.get("id") or "").strip()
            if not sandbox_id:
                raise RuntimeError("Sandbox create response did not contain an id")
            self._instance_managers[sandbox_id] = manager
            log.info("Sandbox created: id=%s; waiting for running state", sandbox_id)
            await self._wait_running(
                sandbox_id,
                manager=manager,
                timeout_s=max(0.001, deadline - time.monotonic()),
                poll_interval_s=float(cfg.get("poll_interval_s", 2.0) or 2.0),
            )
            await self._verify_network_policy(
                sandbox_id, cfg, expected=policy,
                timeout_s=max(0.001, deadline - time.monotonic()),
            )
            log.info("Sandbox running: id=%s; connecting execd", sandbox_id)
            sandbox = await asyncio.wait_for(
                self._connect_sandbox(sandbox_id, cfg, connection=connection),
                timeout=max(0.001, deadline - time.monotonic()),
            )
            return sandbox_id, sandbox
        except (Exception, asyncio.CancelledError):
            cancelled_create.set()
            if not sandbox_id and not create_task.cancelled():
                # A cancelled to_thread cannot stop an in-flight create POST.
                # Recover its response before returning so its instance is not orphaned.
                try:
                    created = await asyncio.wait_for(
                        asyncio.shield(create_task),
                        timeout=float(cfg.get("request_timeout_s", 60.0)) + 1.0,
                    )
                    sandbox_id = str(created.get("id") or "")
                except Exception:
                    log.warning("Sandbox create failed before an instance id could be recovered", exc_info=True)
                    create_task.add_done_callback(lambda task: task.exception() if not task.cancelled() else None)
            if sandbox_id:
                self._instance_managers.setdefault(sandbox_id, manager)
                try:
                    await self._terminate(sandbox_id, None)
                except Exception:
                    log.warning("failed to clean up Sandbox %s after creation error", sandbox_id, exc_info=True)
            raise

    async def _verify_network_policy(
        self,
        sandbox_id: str,
        cfg: Mapping[str, Any],
        *,
        expected: Mapping[str, Any],
        timeout_s: float,
    ) -> None:
        # This is a management API, not the SDK's optional egress sidecar API.
        url = f"{cfg['protocol']}://{cfg['domain']}/v1/sandboxes/{sandbox_id}/network-policy"
        headers = {"OPEN-SANDBOX-API-KEY": str(cfg["api_key"])}
        async with asyncio.timeout(timeout_s):
            async with httpx.AsyncClient(
                timeout=min(timeout_s, float(cfg["request_timeout_s"])),
            ) as client:
                for attempt in range(3):
                    response = await client.get(url, headers=headers)
                    if response.status_code in {401, 403, 404, 405, 501}:
                        raise RuntimeConfigurationError(
                            f"Sandbox network policy cannot be verified: HTTP {response.status_code}"
                        )
                    response.raise_for_status()
                    try:
                        actual = response.json()
                    except ValueError as exc:
                        raise RuntimeConfigurationError("Invalid Sandbox network policy response") from exc
                    # Require the policy object we submitted; unknown shapes fail closed.
                    # Keep rule order: the platform documents order-sensitive matching.
                    if actual == dict(expected):
                        return
                    if attempt < 2:
                        await asyncio.sleep(float(cfg["poll_interval_s"]))
        raise RuntimeConfigurationError(
            f"Sandbox {sandbox_id} network policy does not match the global policy"
        )

    async def _check_gateway_connectivity(
        self,
        sandbox: Any,
        cfg: Mapping[str, Any],
        *,
        timeout_s: float,
    ) -> None:
        if not _build_sandbox_network_policy(cfg["network"])["egress"]:
            raise RuntimeConfigurationError(
                "Sandbox network denies all egress; explicitly allow the Gateway in sandbox.network.allow"
            )
        try:
            gateway = urlsplit(str(cfg["gateway_base_url"]))
            if gateway.scheme not in {"http", "https"} or not gateway.hostname:
                raise ValueError("expected an HTTP(S) Gateway URL")
            host, port = gateway.hostname, gateway.port or (443 if gateway.scheme == "https" else 80)
        except ValueError as exc:
            raise RuntimeConfigurationError("Invalid Sandbox gateway_base_url") from exc
        if not _build_sandbox_network_policy({
            "allow": [host], "deny": cfg["network"]["deny"],
        })["egress"]:
            raise RuntimeConfigurationError("Sandbox Gateway is explicitly denied by sandbox.network.deny")

        # Harbor already configures its Python interpreter in the runner command.
        runner = cfg.get("runner_entrypoint") or {}
        argv = shlex.split(str(runner.get("command") or cfg.get("run_command") or ""))
        interpreter = argv[0] if argv and Path(argv[0]).name.startswith("python") else "python3"
        probe = (
            "import socket, sys; "
            "socket.create_connection((sys.argv[1], int(sys.argv[2])), "
            "timeout=float(sys.argv[3])).close()"
        )
        command = shlex.join([interpreter, "-c", probe, host, str(port), str(timeout_s)])
        output = await run_sandbox_command(sandbox, command, timeout_s=timeout_s)
        if output.exit_code in {126, 127}:
            raise RuntimeConfigurationError("Sandbox Gateway probe requires the runner's Python interpreter")
        if output.exit_code != 0:
            raise RuntimeError(f"Sandbox cannot connect to Gateway {host}:{port}: {output.stderr}")

    @staticmethod
    def _post_sandbox(cfg: Mapping[str, Any], payload: Dict[str, Any]) -> Dict[str, Any]:
        # opensandbox==0.1.9 cannot include ports in create_sandbox. The proxy
        # requires the execd port to be declared independently of the image.
        headers = {"OPEN-SANDBOX-API-KEY": str(cfg.get("api_key") or "")}
        cancelled = cfg.get("_cancelled_create")
        with httpx.Client(timeout=float(cfg.get("request_timeout_s", 60.0) or 60.0)) as client:
            if cancelled is not None and cancelled.is_set():
                raise RuntimeError("Sandbox creation cancelled before POST")
            response = client.post(
                f"{cfg['protocol']}://{cfg['domain']}/v1/sandboxes",
                headers=headers,
                json=payload,
            )
            response.raise_for_status()
            created = response.json()
            # The thread can outlive the caller's recovery deadline. It retains
            # responsibility for deleting a late instance using its own client.
            if cancelled is not None and cancelled.is_set() and isinstance(created, dict) and created.get("id"):
                deleted = client.delete(
                    f"{cfg['protocol']}://{cfg['domain']}/v1/sandboxes/{created['id']}",
                    headers=headers,
                )
                if deleted.status_code != 404:
                    deleted.raise_for_status()
        if not isinstance(created, dict):
            raise RuntimeError("Sandbox create response must be an object")
        return created

    async def _ensure_sdk_clients(self, cfg: Mapping[str, Any] | None = None) -> tuple[Any, Any, Any]:
        cfg = cfg if cfg is not None else self._config_for_env("")
        key = tuple(cfg.get(name) for name in (
            "domain", "protocol", "api_key", "request_timeout_s", "use_server_proxy",
        ))
        if key in self._clients:
            return self._clients[key]
        try:
            from opensandbox.config.connection_sync import ConnectionConfigSync
            from opensandbox.sync.adapters.factory import AdapterFactorySync
            from opensandbox.sync.manager import SandboxManagerSync
        except ImportError as exc:
            raise RuntimeError("Sandbox mode requires opensandbox==0.1.9") from exc

        connection = ConnectionConfigSync(
            domain=str(cfg.get("domain") or ""),
            protocol=str(cfg.get("protocol") or "http"),
            api_key=str(cfg.get("api_key") or ""),
            headers={"OPEN-SANDBOX-API-KEY": str(cfg.get("api_key") or "")},
            request_timeout=timedelta(seconds=float(cfg.get("request_timeout_s", 60.0) or 60.0)),
            use_server_proxy=bool(cfg.get("use_server_proxy", True)),
        ).with_transport_if_missing()
        service = AdapterFactorySync(connection).create_sandbox_service()
        manager = SandboxManagerSync.create(connection)
        self._connection = connection
        self._service = service
        self._manager = manager
        clients = (connection, service, manager)
        self._clients[key] = clients
        return clients

    async def _wait_running(
        self,
        sandbox_id: str,
        *,
        timeout_s: float,
        poll_interval_s: float,
        manager: Any | None = None,
    ) -> Dict[str, Any]:
        manager = manager if manager is not None else self._manager
        if manager is None:
            raise RuntimeError("Sandbox manager is not initialized")
        deadline = time.monotonic() + max(0.001, float(timeout_s))
        last_info: Any = None
        while time.monotonic() < deadline:
            last_info = await asyncio.wait_for(
                asyncio.to_thread(manager.get_sandbox_info, sandbox_id),
                timeout=max(0.001, deadline - time.monotonic()),
            )
            status = getattr(last_info, "status", None)
            state = str(getattr(status, "state", "") or "").rsplit(".", 1)[-1].lower()
            if state == "running":
                return {"id": sandbox_id, "state": state, "reason": getattr(status, "reason", "")}
            if state in {"failed", "stopped", "terminated"}:
                raise RuntimeError(
                    f"Sandbox {sandbox_id} entered terminal state: "
                    f"state={state} reason={getattr(status, 'reason', '')!r} "
                    f"message={getattr(status, 'message', '')!r}"
                )
            await asyncio.sleep(min(max(0.1, float(poll_interval_s)), max(0.0, deadline - time.monotonic())))
        status = getattr(last_info, "status", None)
        raise TimeoutError(
            f"Sandbox {sandbox_id} did not become running within {float(timeout_s):.1f}s; "
            f"state={getattr(status, 'state', None)!r} reason={getattr(status, 'reason', None)!r}"
        )

    async def _connect_sandbox(
        self, sandbox_id: str, cfg: Mapping[str, Any], *, connection: Any | None = None,
    ) -> Any:
        try:
            from opensandbox.adapters.factory import AdapterFactory
            from opensandbox.config import ConnectionConfig
            from opensandbox.sync.adapters.factory import AdapterFactorySync
        except ImportError as exc:
            raise RuntimeError("Sandbox mode requires opensandbox==0.1.9") from exc
        connection = connection if connection is not None else self._connection
        if connection is None:
            raise RuntimeError("Sandbox connection is not initialized")

        command_port = int(cfg.get("command_port", 44772) or 44772)
        service = None
        runtime_connection = None
        try:
            # Resolve only the configured execd port. SandboxSync.connect
            # hardcodes 44772 and resolves an unused egress endpoint too.
            service = AdapterFactorySync(connection).create_sandbox_service()
            endpoint = await asyncio.to_thread(
                service.get_sandbox_endpoint, sandbox_id, command_port, connection.use_server_proxy,
            )
            # SDK adapters prepend the protocol even for absolute proxy URLs.
            protocol = connection.protocol
            if "://" in endpoint.endpoint:
                parsed = urlsplit(endpoint.endpoint)
                if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                    raise ValueError("Sandbox execd endpoint must use http or https")
                endpoint = endpoint.model_copy(update={"endpoint": parsed.netloc + parsed.path})
                protocol = parsed.scheme
            runtime_connection = ConnectionConfig(
                domain=connection.domain,
                protocol=protocol,
                api_key=connection.api_key,
                headers=dict(connection.headers),
                request_timeout=connection.request_timeout,
                use_server_proxy=connection.use_server_proxy,
            ).with_transport_if_missing()

            factory = AdapterFactory(runtime_connection)
            sandbox = SandboxRuntimeHandle(
                id=sandbox_id,
                commands=factory.create_command_service(endpoint),
                files=factory.create_filesystem_service(endpoint),
                _service=service,
                _connection=runtime_connection,
                cancel_timeout_s=float(cfg.get("cancel_timeout_s", 10.0)),
            )
            if cfg.get("skip_health_check", False):
                return sandbox
            health = factory.create_health_service(endpoint)
            timeout_s = float(cfg.get("request_timeout_s", 60.0) or 60.0)
            deadline = time.monotonic() + timeout_s
            last_error: Exception | None = None
            while time.monotonic() < deadline:
                try:
                    if await asyncio.wait_for(
                        health.ping(sandbox_id),
                        timeout=max(0.001, deadline - time.monotonic()),
                    ):
                        return sandbox
                except Exception as exc:
                    last_error = exc
                await asyncio.sleep(min(0.2, max(0.0, deadline - time.monotonic())))
            raise TimeoutError(f"Sandbox {sandbox_id} execd was not ready within {timeout_s:.1f}s") from last_error
        except (Exception, asyncio.CancelledError):
            if runtime_connection is not None:
                await runtime_connection.close_transport_if_owned()
            raise

    async def _prepare_instance(
        self, sandbox: Any, cfg: Dict[str, Any], resume_session_id: str = "",
    ) -> tuple[str, str]:
        result_root = str(cfg["result_artifact_root"])
        job_id = str(self._cluster_cfg.get("job_id") or "")
        result_dir = str(Path(result_root) / safe_path_part(job_id)) if job_id else result_root
        runner = cfg.get("runner_entrypoint") or {}
        runner_target = str(runner.get("target") or "")
        runner_path = (
            f"/work/safactory/instances/{sandbox.id}/{Path(runner_target).name}"
            if runner_target else ""
        )
        run_command = str(cfg.get("run_command") or "")
        if runner_path:
            if runner_target not in run_command:
                raise ValueError("Sandbox run_command must reference runner_entrypoint.target")
            run_command = run_command.replace(runner_target, runner_path)

        files = []
        for item in cfg.get("embedded_files") or []:
            source = Path(item["source"])
            if not source.is_file():
                raise FileNotFoundError(f"Sandbox embedded file not found: {source}")
            target = runner_path if item["target"] == runner_target else item["target"]
            files.append((source, PurePosixPath(target)))

        setup = sandbox_results_setup_command(result_dir)
        if resume_session_id:
            # Harbor reuses the job name and would otherwise read previous trials.
            if not job_id or safe_path_part(resume_session_id) != resume_session_id:
                raise RuntimeError("Unsafe Sandbox resume result path")
            job = shlex.quote(result_dir)
            session = shlex.quote("./" + resume_session_id)
            setup += (
                f' && (cd -P {job} && [ "$(pwd -P)" = {job} ]'
                f" && [ ! -L {session} ] && ([ ! -e {session} ] || [ -d {session} ])"
                f" && rm -rf -- {session}"
                f" || {{ echo 'Failed to reset Harbor session' {session} >&2; exit 1; }})"
            )
        if files:
            parents = sorted({str(target.parent) for _, target in files})
            setup += " && " + shlex.join(["mkdir", "-p", "--", *parents])

        timeout_s = float(cfg.get("bootstrap_timeout_s", 120.0))
        async with asyncio.timeout(timeout_s):
            output = await run_sandbox_command(sandbox, setup, timeout_s=timeout_s)
            if output.exit_code == 73:
                raise RuntimeConfigurationError(
                    f"Sandbox {sandbox.id} results directory is not writable: {result_dir}; "
                    f"readOnly=false does not grant AFS filesystem permissions: {output.stderr or output.stdout}"
                )
            if output.exit_code != 0:
                raise RuntimeError(f"Sandbox {sandbox.id} bootstrap failed: {output.stderr or output.stdout}")
            if files:
                await self._upload_embedded_files(sandbox, files, timeout_s)

        log.info("Sandbox ready: id=%s runner=%s results=%s", sandbox.id, runner_path, result_dir)
        return run_command, runner_path

    @staticmethod
    async def _upload_embedded_files(
        sandbox: Any, files: list[tuple[Path, PurePosixPath]], timeout_s: float,
    ) -> None:
        """Stage on the destination filesystem and verify the entire batch before publishing."""
        from opensandbox.models.filesystem import WriteEntry

        uploads, checks, publish = [], [], []
        for source, target in files:
            temporary = target.with_name(f".safactory-{uuid.uuid4().hex}.part")
            data = source.read_bytes()
            uploads.append(WriteEntry(path=str(temporary), data=data, mode=600))

            digest = hashlib.sha256(data).hexdigest()
            mode = (source.stat().st_mode & 0o755) | 0o600
            staged = shlex.quote(str(temporary))
            destination = shlex.quote(str(target))
            checks.append(
                f'[ ! -L {staged} ] && [ -f {staged} ] && '
                f'[ "$(sha256sum < {staged} | cut -d " " -f 1)" = {digest} ] && '
                f"chmod -- {mode:o} {staged} && [ ! -d {destination} ]"
            )
            publish.append(f"mv -f -- {staged} {destination} && [ -r {destination} ]")

        await sandbox.files.write_files(uploads)
        output = await run_sandbox_command(sandbox, " && ".join(checks + publish), timeout_s=timeout_s)
        if output.exit_code != 0:
            raise RuntimeError(
                f"Sandbox {sandbox.id} embedded file verification or install failed: "
                f"{output.stderr or output.stdout or 'missing file or SHA-256 mismatch'}"
            )

    async def _terminate(self, sandbox_id: str, sandbox: Any | None) -> None:
        if sandbox is not None:
            try:
                await sandbox.close()
            except Exception:
                log.debug("failed to close Sandbox client %s", sandbox_id, exc_info=True)
        manager = self._instance_managers.get(sandbox_id) or self._manager
        if manager is not None and sandbox_id:
            try:
                await asyncio.to_thread(manager.kill_sandbox, sandbox_id)
            except Exception as exc:
                # Deletion is idempotent from Safactory's perspective; preserve
                # the first cleanup error for callers that need to report it.
                if "not found" not in str(exc).lower():
                    raise
            self._instance_managers.pop(sandbox_id, None)
