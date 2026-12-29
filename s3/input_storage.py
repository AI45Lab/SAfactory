"""Runtime-independent S3 input preparation for Harbor episodes.

Both the Sandbox and RJob episode runners use this module to validate the
``bundle_source`` request, build the S3 download plan and validate the download
receipt.  Only plan delivery, command execution and receipt collection differ
between runtimes; those live in the runtime adapters.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import os
import re
import sys
import time
from contextlib import closing, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from threading import Event
from typing import Any, Mapping
from urllib.parse import urlsplit
from uuid import uuid4

log = logging.getLogger("s3.input_storage")

MAX_PLAN_BYTES = 8 * 1024 * 1024
MAX_RECEIPT_BYTES = 8192
_MAX_INPUT_OBJECTS = 2048
_INPUT_PYTHON = "/opt/harbor-env/bin/python"
_INPUT_SCRIPT = "/opt/safactory-harbor/input_bundle.py"
# Canonical shared-image directory names under <bundle_root>/. The standalone
# env/harbor/runner.py and env/harbor/input_bundle.py mirror this constant.
DEFAULT_SHARED_IMAGE_SEGMENT = "shared-images"
SHARED_IMAGE_SEGMENTS = frozenset({"shared-images", "shared_images"})
_RESERVED_SEGMENTS = frozenset(
    {"bin", "images", "payload.tar", "image-lock.json"}
) | SHARED_IMAGE_SEGMENTS

DOWNLOAD_STDERR_CODES = {
    "input object is missing": "object_missing",
    "object download authorization denied": "s3_access_denied",
    "input object snapshot changed": "object_changed",
    "shared Harbor inputs are missing or invalid": "shared_inputs_invalid",
    "shared Harbor inputs are unreadable": "shared_inputs_unreadable",
    "locked shared image archive is missing or invalid": "shared_archive_invalid",
    "bundle destination must be an existing absolute directory without symbolic links": "invalid_local_bundle_root",
    "download plan has no input objects": "empty_s3_task_prefix",
}
DOWNLOAD_TIMEOUT_STDERR = "input download deadline or authorization expired"

_planning_inputs: ContextVar[bool] = ContextVar("planning_s3_inputs", default=False)

for _logger_name in (
    "botocore.auth", "botocore.endpoint", "botocore.hooks", "botocore.regions",
    "botocore.parsers", "botocore.httpsession", "urllib3.connectionpool",
):
    logging.getLogger(_logger_name).addFilter(lambda _record: not _planning_inputs.get())


class InputPreparationError(RuntimeError):
    """An input failure that may be reported without exposing the download plan."""

    def __init__(self, stage: str, code: str) -> None:
        self.stage = stage
        self.code = code
        super().__init__(f"{stage}: {code}")


def download_failure_code(stderr: str) -> str:
    """Map input_bundle.py's stderr message to a stable failure code."""
    detail = (stderr or "").strip()
    if detail == DOWNLOAD_TIMEOUT_STDERR:
        return "timeout"
    return DOWNLOAD_STDERR_CODES.get(detail, "download_failed")


def normalize_input_storage(value: Any) -> dict[str, Any]:
    """Validate Launcher-side S3 configuration without reading credentials."""
    if value is None:
        return {}
    if not isinstance(value, Mapping) or set(value) - {
        "prepare_timeout_s", "max_concurrent_preparations",
        "bundle_download_timeout_s", "s3_profiles",
    }:
        raise ValueError(
            "input_storage must contain only prepare_timeout_s, "
            "max_concurrent_preparations, bundle_download_timeout_s and s3_profiles"
        )
    prepare_timeout = value.get("prepare_timeout_s", 900.0)
    max_concurrent = value.get("max_concurrent_preparations", 4)
    if type(prepare_timeout) not in {int, float} or not 0 < prepare_timeout <= sys.float_info.max:
        raise ValueError("input_storage.prepare_timeout_s must be positive and finite")
    download_timeout = value.get("bundle_download_timeout_s", prepare_timeout)
    if type(download_timeout) not in {int, float} or not 0 < download_timeout <= sys.float_info.max:
        raise ValueError("input_storage.bundle_download_timeout_s must be positive and finite")
    if type(max_concurrent) is not int or max_concurrent < 1:
        raise ValueError("input_storage.max_concurrent_preparations must be a positive integer")
    profiles = value.get("s3_profiles", {})
    if not isinstance(profiles, Mapping):
        raise ValueError("input_storage.s3_profiles must be a mapping")

    normalized = {}
    for name, profile in profiles.items():
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
            raise ValueError("input_storage.s3_profiles names must be non-empty identifiers")
        context = f"input_storage.s3_profiles.{name}"
        if not isinstance(profile, Mapping) or set(profile) - {
            "endpoint_url", "bucket", "prefix", "region_name", "addressing_style",
            "access_key_id_env", "secret_access_key_env", "session_token_env", "url_ttl_s",
        }:
            raise ValueError(f"{context} must contain only supported S3 profile settings")
        endpoint = profile.get("endpoint_url")
        try:
            parsed = urlsplit(endpoint) if isinstance(endpoint, str) else None
            valid_endpoint = (
                parsed and parsed.scheme in {"http", "https"} and parsed.hostname and parsed.port != 0
                and parsed.username is None and parsed.password is None and parsed.path in {"", "/"}
                and re.fullmatch(r"[a-z0-9._:-]+", parsed.hostname)
                and not re.search(r"[\s\\?#\x00-\x1f\x7f]", endpoint)
            )
        except ValueError:
            valid_endpoint = False
        if not valid_endpoint:
            raise ValueError(f"{context}.endpoint_url must be an HTTP or HTTPS origin without credentials")
        bucket = profile.get("bucket")
        if (not isinstance(bucket, str) or not re.fullmatch(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]", bucket)
                or ".." in bucket):
            raise ValueError(f"{context}.bucket must be a bucket name")
        prefix = profile.get("prefix")
        if (not isinstance(prefix, str) or not prefix or prefix != prefix.strip()
                or re.search(r"[\\\x00-\x1f\x7f]", prefix)
                or any(part in {"", ".", ".."} for part in prefix.split("/"))):
            raise ValueError(f"{context}.prefix must be a non-empty relative S3 prefix without traversal")
        region = profile.get("region_name", "us-east-1")
        if not isinstance(region, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]*", region):
            raise ValueError(f"{context}.region_name must be an S3 region name")
        if profile.get("addressing_style", "path") != "path":
            raise ValueError(f"{context}.addressing_style must be path to use the configured endpoint origin")
        ttl = profile.get("url_ttl_s", 1800)
        if type(ttl) is not int or not 1 <= ttl <= 604800:
            raise ValueError(f"{context}.url_ttl_s must be an integer between 1 and 604800")

        credentials = {}
        for key in ("access_key_id_env", "secret_access_key_env", "session_token_env"):
            name_in_env = profile.get(key, "")
            if key == "session_token_env" and name_in_env == "":
                continue
            if not isinstance(name_in_env, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name_in_env):
                raise ValueError(f"{context}.{key} must name an environment variable")
            if name_in_env in credentials.values():
                raise ValueError(f"{context} must use distinct environment variables for S3 credentials")
            credentials[key] = name_in_env
        normalized[name] = {
            "endpoint_url": endpoint.rstrip("/"), "bucket": bucket, "prefix": prefix, "region_name": region,
            "addressing_style": "path", "url_ttl_s": ttl, "session_token_env": "", **credentials,
        }

    return {
        "prepare_timeout_s": float(prepare_timeout),
        "bundle_download_timeout_s": float(download_timeout),
        "max_concurrent_preparations": max_concurrent,
        "s3_profiles": normalized,
    } if normalized else {}


@dataclass(frozen=True)
class S3Profile:
    name: str
    endpoint_url: str
    bucket: str
    prefix: str
    region_name: str
    url_ttl_s: int
    access_key_id_env: str
    secret_access_key_env: str
    session_token_env: str = ""
    addressing_style: str = "path"


def resolve_profile(config: Mapping[str, Any], name: str) -> S3Profile:
    profiles = (config or {}).get("s3_profiles", {})
    profile = profiles.get(name) if isinstance(profiles, Mapping) else None
    if not isinstance(profile, Mapping):
        raise InputPreparationError("request", "unknown_s3_profile")
    return S3Profile(
        name=name,
        endpoint_url=str(profile["endpoint_url"]),
        bucket=str(profile["bucket"]),
        prefix=str(profile["prefix"]),
        region_name=str(profile.get("region_name", "us-east-1")),
        url_ttl_s=int(profile["url_ttl_s"]),
        access_key_id_env=str(profile["access_key_id_env"]),
        secret_access_key_env=str(profile["secret_access_key_env"]),
        session_token_env=str(profile.get("session_token_env") or ""),
        addressing_style=str(profile.get("addressing_style") or "path"),
    )


def s3_client(
    profile: S3Profile, *, connect_timeout: float = 5, read_timeout: float = 10, attempts: int = 2,
) -> Any:
    """Create the launcher-side S3 client from environment credentials."""
    from boto3.session import Session
    from botocore.config import Config

    creds = {
        "aws_access_key_id": os.getenv(profile.access_key_id_env),
        "aws_secret_access_key": os.getenv(profile.secret_access_key_env),
    }
    if profile.session_token_env:
        creds["aws_session_token"] = os.getenv(profile.session_token_env)
    if not all(creds.values()):
        raise InputPreparationError("plan", "missing_s3_credentials")
    return Session(region_name=profile.region_name, **creds).client(
        "s3", endpoint_url=profile.endpoint_url,
        config=Config(
            signature_version="s3v4",
            s3={"addressing_style": profile.addressing_style or "path"},
            proxies={}, connect_timeout=connect_timeout, read_timeout=read_timeout,
            retries={"mode": "standard", "total_max_attempts": attempts},
        ),
    )


@dataclass(frozen=True)
class BundleRequest:
    task_id: str
    profile_name: str
    profile_subdir: str
    bundle_root: str
    image_load_mode: str
    shared_images_subdir: str


class RootPolicy:
    """Per-runtime rules for the bundle_root path supplied by env_params."""

    def __init__(self, runtime: str) -> None:
        self.runtime = runtime

    def validate(self, value: Any) -> str:
        root = PurePosixPath(value) if isinstance(value, str) else PurePosixPath()
        if self.runtime == "sandbox":
            valid = (
                isinstance(value, str)
                and root.is_relative_to("/work") and root != PurePosixPath("/work")
                and ".." not in root.parts and str(root) == value and "\0" not in value
            )
        elif self.runtime == "rjob":
            valid = (
                isinstance(value, str)
                and root.is_absolute() and root != PurePosixPath("/")
                and ".." not in root.parts and "\0" not in value
            )
        else:
            valid = False
        if not valid:
            raise InputPreparationError("request", "invalid_local_bundle_root")
        return str(root)


def parse_bundle_request(env_params: Mapping[str, Any], *, runtime: str) -> BundleRequest:
    params = env_params if isinstance(env_params, Mapping) else {}
    source = params.get("bundle_source")
    shared_images_subdir = params.get("shared_images_subdir", DEFAULT_SHARED_IMAGE_SEGMENT)
    # image_load_mode is retired; only task mode exists. A stale "task" value is
    # accepted, anything else is rejected.
    image_load_mode = params.get("image_load_mode", "task")
    if (
        not isinstance(source, dict) or set(source) != {"type", "profile"}
        or source.get("type") != "s3" or not isinstance(source.get("profile"), str)
        or image_load_mode != "task"
        or not isinstance(shared_images_subdir, str)
        or shared_images_subdir not in SHARED_IMAGE_SEGMENTS
    ):
        raise InputPreparationError("request", "invalid_s3_bundle_source")
    dataset = params.get("dataset")
    task_id = dataset.get("task_id") if isinstance(dataset, dict) else None
    profile_subdir = params.get("profile_subdir", "harbor-runtime-profile")
    if any(
        not isinstance(value, str) or not value or value != value.strip()
        or value.startswith((".", "-")) or value in _RESERVED_SEGMENTS
        or any(char in "/\\:" or ord(char) < 32 or ord(char) == 127 for char in value)
        for value in (task_id, profile_subdir)
    ):
        raise InputPreparationError("request", "invalid_task_or_profile")
    bundle_root = RootPolicy(runtime).validate(params.get("bundle_root"))
    return BundleRequest(
        task_id=task_id,
        profile_name=source["profile"],
        profile_subdir=profile_subdir,
        bundle_root=bundle_root,
        image_load_mode="task",
        shared_images_subdir=shared_images_subdir,
    )


@dataclass(frozen=True)
class PlannedBundle:
    body: bytes
    sha256: str
    file_count: int
    bytes: int
    expires_at: float


def plan_s3_bundle(
    profile: S3Profile,
    request: BundleRequest,
    *,
    identity: Mapping[str, str],
    deadline: float,
    cancelled: Event,
) -> PlannedBundle:
    """List one task's S3 prefix and sign a schema-2 download plan."""
    from botocore.exceptions import ClientError

    def check_budget() -> None:
        if cancelled.is_set() or time.monotonic() >= deadline:
            raise TimeoutError

    check_budget()
    bucket, endpoint = profile.bucket, profile.endpoint_url
    task_id = request.task_id
    prefix = f"{profile.prefix}/{task_id}/"
    token = _planning_inputs.set(True)
    try:
        with closing(s3_client(profile)) as s3:
            objects = []
            continuation: dict[str, str] = {}
            while True:
                check_budget()
                page = s3.list_objects_v2(Bucket=bucket, Prefix=prefix, **continuation)
                for obj in page.get("Contents", []):
                    key = obj["Key"]
                    if key.startswith(prefix) and not key.endswith("/"):
                        objects.append(obj)
                        if len(objects) > _MAX_INPUT_OBJECTS:
                            raise InputPreparationError("plan", "too_many_s3_objects")
                if not page.get("IsTruncated"):
                    break
                next_token = page.get("NextContinuationToken")
                if not next_token or next_token == continuation.get("ContinuationToken"):
                    raise InputPreparationError("plan", "invalid_s3_page")
                continuation = {"ContinuationToken": next_token}

            if not objects:
                raise InputPreparationError("plan", "empty_s3_task_prefix")

            ttl = profile.url_ttl_s
            expires_at = time.time() + ttl
            files = []
            for info in objects:
                check_budget()
                key, size = info["Key"], info.get("Size")
                relative = key[len(prefix):]
                if (
                    any(part in {"", ".", ".."} for part in relative.split("/"))
                    or any(char in "\\\\:" or ord(char) < 32 or ord(char) == 127 for char in relative)
                    or type(size) is not int or size < 0
                ):
                    raise InputPreparationError("plan", "invalid_s3_object")
                version, etag = info.get("VersionId"), info.get("ETag")
                params = {"Bucket": bucket, "Key": key}
                headers = {}
                if version and version != "null":
                    params["VersionId"] = version
                elif isinstance(etag, str) and re.fullmatch(r'"[^"\\\x00-\x20\x7f]+"', etag):
                    params["IfMatch"] = etag
                    headers["If-Match"] = etag
                else:
                    raise InputPreparationError("plan", "missing_s3_object_identity")
                files.append({
                    "key": key, "relative_path": f"{task_id}/{relative}", "size": size,
                    "etag": etag, "version_id": version, "headers": headers,
                    "url": s3.generate_presigned_url(
                        "get_object", Params=params, ExpiresIn=ttl, HttpMethod="GET",
                    ),
                })
            body = json.dumps({
                **identity, "schema": 2, "profile_subdir": request.profile_subdir,
                "endpoint_url": endpoint, "expires_at": expires_at, "files": files,
            }, separators=(",", ":")).encode("utf-8")
            if len(body) > MAX_PLAN_BYTES:
                raise InputPreparationError("plan", "s3_plan_too_large")
            return PlannedBundle(
                body=body,
                sha256=hashlib.sha256(body).hexdigest(),
                file_count=len(files),
                bytes=sum(item["size"] for item in files),
                expires_at=expires_at,
            )
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "")
        if code in {"404", "NotFound", "NoSuchKey"}:
            raise InputPreparationError("plan", "object_missing") from None
        if code in {"403", "AccessDenied"}:
            raise InputPreparationError("plan", "s3_access_denied") from None
        raise InputPreparationError("plan", "s3_request_failed") from None
    finally:
        _planning_inputs.reset(token)


@dataclass(frozen=True)
class PreparedPlan:
    attempt_id: str
    plan_path: str
    plan_sha256: str
    expected_count: int
    expected_bytes: int
    remaining_s: float
    bundle_request: BundleRequest
    profile: S3Profile
    identity: dict[str, str]


class SandboxFilesTransport:
    """Deliver the plan through the Sandbox execd files API."""

    def __init__(self, sandbox: Any) -> None:
        self._sandbox = sandbox

    async def publish(self, attempt_id: str, plan: bytes) -> str:
        from clusters.sandbox_input_plan import write_private_plan

        return await write_private_plan(self._sandbox, attempt_id, plan)

    async def discard(self, attempt_id: str) -> None:
        from clusters.sandbox_input_plan import delete_private_plan

        await delete_private_plan(self._sandbox, attempt_id)


class ResultsDirTransport:
    """Deliver the plan through the launcher/RJob shared results directory."""

    PLAN_FILENAME = "input-plan.json"
    RECEIPT_FILENAME = "input-receipt.json"
    ERROR_LOG_FILENAME = "input-error.log"

    def __init__(self, *, local_dir: Path | str, container_dir: PurePosixPath | str) -> None:
        self._local_dir = Path(local_dir)
        self._container_dir = PurePosixPath(str(container_dir))
        if not self._container_dir.is_absolute():
            raise ValueError("Results directory container path must be absolute")

    @property
    def local_dir(self) -> Path:
        return self._local_dir

    @property
    def local_plan_path(self) -> Path:
        return self._local_dir / self.PLAN_FILENAME

    @property
    def local_receipt_path(self) -> Path:
        return self._local_dir / self.RECEIPT_FILENAME

    @property
    def local_error_log_path(self) -> Path:
        return self._local_dir / self.ERROR_LOG_FILENAME

    @property
    def container_plan_path(self) -> str:
        return str(self._container_dir / self.PLAN_FILENAME)

    @property
    def container_receipt_path(self) -> str:
        return str(self._container_dir / self.RECEIPT_FILENAME)

    @property
    def container_error_log_path(self) -> str:
        return str(self._container_dir / self.ERROR_LOG_FILENAME)

    @staticmethod
    def _validate_attempt(attempt_id: str) -> None:
        if not isinstance(attempt_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", attempt_id):
            raise ValueError("Invalid download-plan attempt ID")

    def _write_plan(self, plan: bytes) -> None:
        directory = self._local_dir
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        if directory.is_symlink():
            raise RuntimeError("Input plan directory must not be a symbolic link")
        try:
            os.chmod(directory, 0o700)
        except OSError:
            pass
        target = self.local_plan_path
        if target.is_symlink():
            raise RuntimeError("Input plan target must not be a symbolic link")
        temporary = directory / f".{self.PLAN_FILENAME}-{uuid4().hex}.part"
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(plan)
                stream.flush()
                os.fsync(stream.fileno())
            os.chmod(temporary, 0o600)
            for stale in (self.local_receipt_path, self.local_error_log_path):
                try:
                    stale.unlink(missing_ok=True)
                except OSError:
                    pass
            os.replace(temporary, target)
        except BaseException:
            try:
                temporary.unlink()
            except OSError:
                pass
            raise

    async def publish(self, attempt_id: str, plan: bytes) -> str:
        self._validate_attempt(attempt_id)
        if not isinstance(plan, bytes) or not 0 < len(plan) <= MAX_PLAN_BYTES:
            raise ValueError("Download plan must contain between 1 byte and 8 MiB")
        try:
            plan.decode("utf-8")
        except UnicodeDecodeError:
            raise ValueError("Download plan must be UTF-8") from None
        write = asyncio.create_task(asyncio.to_thread(self._write_plan, plan))
        cancellation = None
        while True:
            try:
                await asyncio.shield(write)
                break
            except asyncio.CancelledError as exc:
                cancellation = cancellation or exc
                if write.done():
                    break
        if cancellation is not None:
            # Let the writer settle so caller cleanup cannot race a late rename.
            try:
                write.result()
            except Exception:
                pass
            raise cancellation
        return self.container_plan_path

    async def discard(self, attempt_id: str) -> None:
        self._validate_attempt(attempt_id)

        def remove() -> None:
            try:
                self.local_plan_path.unlink(missing_ok=True)
            except OSError:
                pass

        await asyncio.to_thread(remove)


def input_bundle_argv(
    plan_path: str,
    plan_sha256: str,
    identity: Mapping[str, str],
    bundle_root: str,
    timeout_s: float,
    *,
    profile_subdir: str = "harbor-runtime-profile",
    allow_http: bool = False,
) -> list[str]:
    argv = [
        _INPUT_PYTHON, "-I", _INPUT_SCRIPT,
        "--plan", str(plan_path), "--plan-sha256", plan_sha256,
        "--session-id", identity["session_id"], "--attempt-id", identity["attempt_id"],
        "--task-id", identity["task_id"], "--profile-subdir", profile_subdir,
        "--bundle-root", bundle_root, "--timeout-s", str(timeout_s),
    ]
    if allow_http:
        argv.append("--allow-http")
    return argv


def parse_receipt(
    text: str,
    *,
    identity: Mapping[str, str],
    expected_count: int,
    expected_bytes: int,
    stage: str = "receipt",
) -> dict[str, Any]:
    """Validate an input_bundle.py receipt and return preparation metrics."""
    if not isinstance(text, str) or len(text) > MAX_RECEIPT_BYTES:
        raise InputPreparationError(stage, "receipt_invalid")
    try:
        receipt = json.loads(text)
    except (ValueError, TypeError):
        raise InputPreparationError(stage, "receipt_invalid") from None
    if not isinstance(receipt, dict) or any(
        receipt.get(key) != value for key, value in identity.items()
    ):
        raise InputPreparationError(stage, "receipt_mismatch")
    count, size = receipt.get("file_count"), receipt.get("bytes")
    elapsed, digest = receipt.get("elapsed_s"), receipt.get("lock_sha256")
    if (
        type(count) is not int or count < 1 or count != expected_count
        or type(expected_count) is not int or expected_count < 1
        or type(size) is not int or size != expected_bytes
        or type(elapsed) not in (float, int) or not math.isfinite(elapsed) or elapsed < 0
        or (digest is not None and (
            not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
        ))
    ):
        raise InputPreparationError(stage, "receipt_invalid")
    metrics = {
        "attempt_id": identity["attempt_id"],
        "file_count": count,
        "bytes": size,
        "elapsed_s": elapsed,
    }
    if digest is not None:
        metrics["lock_sha256"] = digest
    return metrics


class S3BundlePreparer:
    """Validate a request, plan its S3 download and publish the plan."""

    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        runtime: str,
        slots: asyncio.Semaphore | None = None,
        acquire_slot: bool = True,
    ) -> None:
        cfg = dict(config or {})
        self._config = cfg
        self._profiles = cfg.get("s3_profiles", {}) or {}
        self._timeout_s = float(cfg.get("prepare_timeout_s", 900.0))
        self._download_timeout_s = float(cfg.get("bundle_download_timeout_s", self._timeout_s))
        self._slots = slots if slots is not None else asyncio.Semaphore(
            int(cfg.get("max_concurrent_preparations", 4))
        )
        self._acquire_slot = acquire_slot
        self._runtime = runtime

    @property
    def download_timeout_s(self) -> float:
        return self._download_timeout_s

    async def prepare(
        self,
        *,
        lease: Any,
        request: Any,
        transport: Any,
        max_bytes: int | None = None,
    ) -> PreparedPlan:
        if (
            getattr(lease, "runtime", None) != self._runtime
            or getattr(request, "agent_name", None) != "harbor"
        ):
            raise InputPreparationError("request", "invalid_s3_bundle_source")
        bundle = parse_bundle_request(request.env_params, runtime=self._runtime)
        profile = resolve_profile({"s3_profiles": self._profiles}, bundle.profile_name)
        attempt_id = uuid4().hex
        identity = {
            "session_id": request.session_id,
            "attempt_id": attempt_id,
            "task_id": bundle.task_id,
        }
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._timeout_s
        cancelled = Event()
        stage = "plan"
        publish_started = False
        failure: BaseException | None = None
        try:
            slot = self._slots if self._acquire_slot else nullcontext()
            async with asyncio.timeout_at(deadline), slot:
                planned = await asyncio.to_thread(
                    plan_s3_bundle, profile, bundle, identity=identity,
                    deadline=time.monotonic() + max(0.0, deadline - loop.time()),
                    cancelled=cancelled,
                )
                if max_bytes is not None and planned.bytes > max_bytes:
                    raise InputPreparationError("plan", "local_storage_exceeded")
                stage = "transfer"
                publish_started = True
                path = await transport.publish(attempt_id, planned.body)
                remaining = deadline - loop.time()
                if remaining <= 0:
                    raise TimeoutError
                publish_started = False
                return PreparedPlan(
                    attempt_id=attempt_id,
                    plan_path=path,
                    plan_sha256=planned.sha256,
                    expected_count=planned.file_count,
                    expected_bytes=planned.bytes,
                    remaining_s=remaining,
                    bundle_request=bundle,
                    profile=profile,
                    identity=identity,
                )
        except (InputPreparationError, TimeoutError, asyncio.CancelledError) as exc:
            failure = exc
            raise
        except Exception:
            failure = InputPreparationError(stage, f"{stage}_failed")
            raise failure from None
        finally:
            cancelled.set()
            if publish_started:
                cleanup = asyncio.create_task(transport.discard(attempt_id))
                cancellation = None
                while True:
                    try:
                        await asyncio.shield(cleanup)
                        break
                    except asyncio.CancelledError as exc:
                        cancellation = cancellation or exc
                        if cleanup.done():
                            break
                    except Exception:
                        log.warning(
                            "S3 input plan cleanup failed: session=%s attempt=%s",
                            request.session_id, attempt_id,
                        )
                        break
                if cancellation is not None and failure is None:
                    raise cancellation
