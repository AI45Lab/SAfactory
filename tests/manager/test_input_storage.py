from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shlex
import stat
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from clusters.rjob_cluster import RJobClusterBackend
from manager.simulation_worker import _SimulationCircuitBreaker
from manager.types import SimulationRunConfig, SimulationStartResult
from s3 import input_storage as storage
from s3.input_storage import (
    DOWNLOAD_STDERR_CODES,
    DOWNLOAD_TIMEOUT_STDERR,
    InputPreparationError,
    ResultsDirTransport,
    RootPolicy,
    SandboxFilesTransport,
    S3BundlePreparer,
    S3Profile,
    download_failure_code,
    input_bundle_argv,
    normalize_input_storage,
    parse_bundle_request,
    parse_receipt,
    plan_s3_bundle,
    resolve_profile,
)
from manager.rjob_episode_runner import (
    RJobEpisodeRunner,
    build_rjob_input_prelude,
)


PROFILE = {
    "endpoint_url": "http://s3.example.internal",
    "bucket": "delivery-bucket",
    "prefix": "delivery/batch",
    "region_name": "us-east-1",
    "addressing_style": "path",
    "access_key_id_env": "TEST_S3_ACCESS_KEY_ID",
    "secret_access_key_env": "TEST_S3_SECRET_ACCESS_KEY",
    "url_ttl_s": 600,
}


def _config(**overrides):
    value = {"s3_profiles": {"test-profile": PROFILE}, **overrides}
    return normalize_input_storage(value)


def _env_params(**overrides):
    params = {
        "bundle_source": {"type": "s3", "profile": "test-profile"},
        "bundle_root": "/work/safactory/harbor-bundle",
        "image_load_mode": "task",
        "shared_images_subdir": "shared-images",
        "profile_subdir": "harbor-runtime-profile",
        "dataset": {"task_id": "task-001"},
    }
    params.update(overrides)
    return params


def _profile() -> S3Profile:
    return resolve_profile(_config(), "test-profile")


def _bundle(runtime="rjob", **overrides):
    if "bundle_root" not in overrides:
        overrides["bundle_root"] = (
            "/tmp/safactory-harbor/harbor-bundle"
            if runtime == "rjob" else "/work/safactory/harbor-bundle"
        )
    return parse_bundle_request(_env_params(**overrides), runtime=runtime)


class _FakeS3Client:
    def __init__(self, pages=None, *, error=None, presign=None):
        self.pages = list(pages or [[]])
        self.error = error
        self.presign = presign
        self.calls = []
        self.closed = False

    def list_objects_v2(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        index = len([call for call in self.calls if call.get("ContinuationToken")]) if len(self.calls) > 1 else 0
        return self.pages[min(index, len(self.pages) - 1)]

    def generate_presigned_url(self, operation, Params=None, ExpiresIn=None, HttpMethod=None):
        if self.presign is not None:
            return self.presign(operation, Params, ExpiresIn, HttpMethod)
        return f"http://s3.example.internal/{Params['Bucket']}/{Params['Key']}?X-Amz-Expires={ExpiresIn}"

    def close(self):
        self.closed = True


def _install_fake_client(monkeypatch, client):
    captured = {}

    def fake_s3_client(profile, **kwargs):
        captured["profile"] = profile
        captured["kwargs"] = kwargs
        return client

    monkeypatch.setattr(storage, "s3_client", fake_s3_client)
    return captured


def _plan(client, *, task_id="task-001", profile=None, bundle=None, identity=None):
    request = bundle or _bundle()
    identity = identity or {"session_id": "session-1", "attempt_id": "attempt-1", "task_id": request.task_id}
    return plan_s3_bundle(
        profile or _profile(), request, identity=identity,
        deadline=time.monotonic() + 30, cancelled=storage.Event(),
    )


# --- normalize_input_storage -------------------------------------------------


def test_normalize_input_storage_defaults_download_timeout():
    config = _config(prepare_timeout_s=120)
    assert config["prepare_timeout_s"] == 120.0
    assert config["bundle_download_timeout_s"] == 120.0
    assert config["s3_profiles"]["test-profile"]["url_ttl_s"] == 600
    assert config["max_concurrent_preparations"] == 4


def test_normalize_input_storage_explicit_download_timeout():
    config = _config(prepare_timeout_s=120, bundle_download_timeout_s=45.5)
    assert config["bundle_download_timeout_s"] == 45.5


@pytest.mark.parametrize("value", [0, -1, "10", True, float("inf")])
def test_normalize_input_storage_rejects_bad_download_timeout(value):
    with pytest.raises(ValueError, match="bundle_download_timeout_s"):
        _config(bundle_download_timeout_s=value)


def test_normalize_input_storage_rejects_unknown_key():
    with pytest.raises(ValueError, match="only prepare_timeout_s"):
        normalize_input_storage({"unknown": 1})


def test_normalize_input_storage_empty_returns_empty():
    assert normalize_input_storage(None) == {}
    assert normalize_input_storage({}) == {}


# --- resolve_profile ---------------------------------------------------------


def test_resolve_profile_returns_dataclass():
    profile = _profile()
    assert isinstance(profile, S3Profile)
    assert profile.name == "test-profile"
    assert profile.endpoint_url == "http://s3.example.internal"
    assert profile.addressing_style == "path"


def test_resolve_profile_unknown_raises():
    with pytest.raises(InputPreparationError) as excinfo:
        resolve_profile(_config(), "missing")
    assert (excinfo.value.stage, excinfo.value.code) == ("request", "unknown_s3_profile")


# --- parse_bundle_request ----------------------------------------------------


def test_parse_bundle_request_sandbox_and_rjob():
    sandbox = parse_bundle_request(_env_params(), runtime="sandbox")
    assert sandbox == storage.BundleRequest(
        task_id="task-001", profile_name="test-profile",
        profile_subdir="harbor-runtime-profile",
        bundle_root="/work/safactory/harbor-bundle",
        image_load_mode="task", shared_images_subdir="shared-images",
    )
    rjob = parse_bundle_request(
        _env_params(bundle_root="/tmp/safactory-harbor/harbor-bundle/"), runtime="rjob",
    )
    assert rjob.bundle_root == "/tmp/safactory-harbor/harbor-bundle"


def test_parse_bundle_request_accepts_missing_image_load_mode():
    params = _env_params()
    params.pop("image_load_mode")
    bundle = parse_bundle_request(params, runtime="sandbox")
    assert bundle.image_load_mode == "task"
    assert bundle.shared_images_subdir == "shared-images"
    assert bundle.profile_subdir == "harbor-runtime-profile"


def test_parse_bundle_request_accepts_shared_images_underscore_spelling():
    for runtime in ("sandbox", "rjob"):
        bundle = parse_bundle_request(
            _env_params(shared_images_subdir="shared_images"), runtime=runtime,
        )
        assert bundle.shared_images_subdir == "shared_images"


@pytest.mark.parametrize(
    "overrides",
    [
        {"bundle_source": {"type": "gs", "profile": "test-profile"}},
        {"bundle_source": {"type": "s3", "profile": "test-profile", "extra": 1}},
        {"bundle_source": {"type": "s3", "profile": 1}},
        {"image_load_mode": "legacy"},
        {"shared_images_subdir": "other"},
    ],
)
def test_parse_bundle_request_invalid_source(overrides):
    with pytest.raises(InputPreparationError) as excinfo:
        parse_bundle_request(_env_params(**overrides), runtime="rjob")
    assert (excinfo.value.stage, excinfo.value.code) == ("request", "invalid_s3_bundle_source")


@pytest.mark.parametrize(
    "overrides",
    [
        {"dataset": {}},
        {"dataset": {"task_id": ""}},
        {"dataset": {"task_id": "bin"}},
        {"dataset": {"task_id": "shared-images"}},
        {"dataset": {"task_id": "shared_images"}},
        {"dataset": {"task_id": "images"}},
        {"dataset": {"task_id": "payload.tar"}},
        {"dataset": {"task_id": "image-lock.json"}},
        {"dataset": {"task_id": "a/b"}},
        {"dataset": {"task_id": " task"}},
        {"dataset": {"task_id": ".hidden"}},
        {"dataset": {"task_id": "-dash"}},
        {"dataset": {"task_id": "a:b"}},
        {"dataset": {"task_id": "a\\b"}},
        {"dataset": {"task_id": "a\x00b"}},
        {"profile_subdir": ""},
        {"profile_subdir": "images"},
        {"profile_subdir": "../x"},
        {"profile_subdir": "x:y"},
    ],
)
def test_parse_bundle_request_invalid_task_or_profile(overrides):
    with pytest.raises(InputPreparationError) as excinfo:
        parse_bundle_request(_env_params(**overrides), runtime="rjob")
    assert (excinfo.value.stage, excinfo.value.code) == ("request", "invalid_task_or_profile")


@pytest.mark.parametrize(
    "runtime,bundle_root",
    [
        ("sandbox", "/work"),
        ("sandbox", "/work/../etc"),
        ("sandbox", "/tmp/bundles"),
        ("sandbox", "/work/bundles/"),
        ("sandbox", "work/bundles"),
        ("sandbox", "/work/bundles\x00x"),
        ("rjob", "/"),
        ("rjob", "relative/path"),
        ("rjob", "/tmp/../etc"),
        ("rjob", "/tmp/bundles\x00x"),
        ("docker", "/tmp/bundles"),
    ],
)
def test_parse_bundle_request_invalid_bundle_root(runtime, bundle_root):
    with pytest.raises(InputPreparationError) as excinfo:
        parse_bundle_request(_env_params(bundle_root=bundle_root), runtime=runtime)
    assert (excinfo.value.stage, excinfo.value.code) == ("request", "invalid_local_bundle_root")


def test_root_policy_rjob_accepts_root_like_paths_below_root():
    assert RootPolicy("rjob").validate("/bundles") == "/bundles"
    assert RootPolicy("sandbox").validate("/work/bundles") == "/work/bundles"


# --- plan_s3_bundle ----------------------------------------------------------


def test_plan_binds_version_and_writes_schema_two(monkeypatch):
    prefix = "delivery/batch/task-001/"
    client = _FakeS3Client([{
        "IsTruncated": False,
        "Contents": [
            {"Key": prefix + "harbor-runtime-profile/task.toml", "Size": 12, "VersionId": "v1", "ETag": '"e1"'},
            {"Key": prefix + "dir/", "Size": 0, "VersionId": "v1"},
        ],
    }])
    captured = _install_fake_client(monkeypatch, client)
    before = time.time()
    planned = _plan(client)
    after = time.time()

    plan = json.loads(planned.body)
    assert plan["schema"] == 2
    assert plan["session_id"] == "session-1"
    assert plan["attempt_id"] == "attempt-1"
    assert plan["task_id"] == "task-001"
    assert plan["profile_subdir"] == "harbor-runtime-profile"
    assert plan["endpoint_url"] == "http://s3.example.internal"
    assert before + 600 <= plan["expires_at"] <= after + 600
    assert len(plan["files"]) == 1
    row = plan["files"][0]
    assert row["key"] == prefix + "harbor-runtime-profile/task.toml"
    assert row["relative_path"] == "task-001/harbor-runtime-profile/task.toml"
    assert row["size"] == 12
    assert row["version_id"] == "v1"
    assert row["etag"] == '"e1"'
    assert row["headers"] == {}
    assert "X-Amz-Expires=600" in row["url"]
    assert planned.file_count == 1
    assert planned.bytes == 12
    assert planned.sha256 == hashlib.sha256(planned.body).hexdigest()
    assert captured["profile"].bucket == "delivery-bucket"
    assert captured["kwargs"] == {}
    assert client.closed


def test_plan_binds_etag_when_version_is_null(monkeypatch):
    prefix = "delivery/batch/task-001/"
    client = _FakeS3Client([{
        "IsTruncated": False,
        "Contents": [{"Key": prefix + "a", "Size": 1, "VersionId": "null", "ETag": '"abc"'}],
    }])
    _install_fake_client(monkeypatch, client)
    seen = {}
    client.presign = lambda op, Params, ExpiresIn, HttpMethod: seen.update(Params=Params) or "http://u"
    planned = _plan(client)
    row = json.loads(planned.body)["files"][0]
    assert seen["Params"] == {"Bucket": "delivery-bucket", "Key": prefix + "a", "IfMatch": '"abc"'}
    assert row["headers"] == {"If-Match": '"abc"'}
    assert row["version_id"] == "null"


def test_plan_requires_object_identity(monkeypatch):
    client = _FakeS3Client([{
        "IsTruncated": False,
        "Contents": [{"Key": "delivery/batch/task-001/a", "Size": 1, "ETag": "bad"}],
    }])
    _install_fake_client(monkeypatch, client)
    with pytest.raises(InputPreparationError) as excinfo:
        _plan(client)
    assert (excinfo.value.stage, excinfo.value.code) == ("plan", "missing_s3_object_identity")


def test_plan_rejects_invalid_relative_path_and_size(monkeypatch):
    for item in (
        {"Key": "delivery/batch/task-001/a//b", "Size": 1, "VersionId": "v1"},
        {"Key": "delivery/batch/task-001/a:b", "Size": 1, "VersionId": "v1"},
        {"Key": "delivery/batch/task-001/a", "Size": -1, "VersionId": "v1"},
    ):
        client = _FakeS3Client([{"IsTruncated": False, "Contents": [item]}])
        _install_fake_client(monkeypatch, client)
        with pytest.raises(InputPreparationError) as excinfo:
            _plan(client)
        assert (excinfo.value.stage, excinfo.value.code) == ("plan", "invalid_s3_object")


def test_plan_paginates_and_rejects_bad_token(monkeypatch):
    prefix = "delivery/batch/task-001/"
    client = _FakeS3Client([
        {"IsTruncated": True, "NextContinuationToken": "t1",
         "Contents": [{"Key": prefix + "a", "Size": 1, "VersionId": "v1"}]},
        {"IsTruncated": False,
         "Contents": [{"Key": prefix + "b", "Size": 2, "VersionId": "v2"}]},
    ])
    _install_fake_client(monkeypatch, client)
    planned = _plan(client)
    assert planned.file_count == 2
    assert client.calls[1]["ContinuationToken"] == "t1"

    bad = _FakeS3Client([{"IsTruncated": True, "NextContinuationToken": "t1", "Contents": []}])
    _install_fake_client(monkeypatch, bad)
    with pytest.raises(InputPreparationError) as excinfo:
        _plan(bad)
    assert (excinfo.value.stage, excinfo.value.code) == ("plan", "invalid_s3_page")


def test_plan_rejects_too_many_objects(monkeypatch):
    monkeypatch.setattr(storage, "_MAX_INPUT_OBJECTS", 1)
    prefix = "delivery/batch/task-001/"
    client = _FakeS3Client([{"IsTruncated": False, "Contents": [
        {"Key": prefix + "a", "Size": 1, "VersionId": "v1"},
        {"Key": prefix + "b", "Size": 1, "VersionId": "v1"},
    ]}])
    _install_fake_client(monkeypatch, client)
    with pytest.raises(InputPreparationError) as excinfo:
        _plan(client)
    assert (excinfo.value.stage, excinfo.value.code) == ("plan", "too_many_s3_objects")


def test_plan_rejects_oversized_plan(monkeypatch):
    monkeypatch.setattr(storage, "MAX_PLAN_BYTES", 10)
    client = _FakeS3Client([{"IsTruncated": False, "Contents": [
        {"Key": "delivery/batch/task-001/a", "Size": 1, "VersionId": "v1"},
    ]}])
    _install_fake_client(monkeypatch, client)
    with pytest.raises(InputPreparationError) as excinfo:
        _plan(client)
    assert (excinfo.value.stage, excinfo.value.code) == ("plan", "s3_plan_too_large")


def test_plan_rejects_empty_task_prefix(monkeypatch):
    client = _FakeS3Client([{"IsTruncated": False, "Contents": []}])
    _install_fake_client(monkeypatch, client)
    with pytest.raises(InputPreparationError) as excinfo:
        _plan(client)
    assert (excinfo.value.stage, excinfo.value.code) == ("plan", "empty_s3_task_prefix")


def test_plan_rejects_directory_marker_only_prefix(monkeypatch):
    client = _FakeS3Client([{"IsTruncated": False, "Contents": [
        {"Key": "delivery/batch/task-001/", "Size": 0, "VersionId": "v1"},
    ]}])
    _install_fake_client(monkeypatch, client)
    with pytest.raises(InputPreparationError) as excinfo:
        _plan(client)
    assert (excinfo.value.stage, excinfo.value.code) == ("plan", "empty_s3_task_prefix")


@pytest.mark.parametrize(
    "code,expected",
    [("404", "object_missing"), ("NoSuchKey", "object_missing"), ("AccessDenied", "s3_access_denied"),
     ("SlowDown", "s3_request_failed")],
)
def test_plan_maps_client_errors(monkeypatch, code, expected):
    from botocore.exceptions import ClientError

    error = ClientError({"Error": {"Code": code}}, "ListObjectsV2")
    client = _FakeS3Client(error=error)
    _install_fake_client(monkeypatch, client)
    with pytest.raises(InputPreparationError) as excinfo:
        _plan(client)
    assert (excinfo.value.stage, excinfo.value.code) == ("plan", expected)


def test_plan_missing_credentials(monkeypatch):
    monkeypatch.delenv("TEST_S3_ACCESS_KEY_ID", raising=False)
    monkeypatch.delenv("TEST_S3_SECRET_ACCESS_KEY", raising=False)
    with pytest.raises(InputPreparationError) as excinfo:
        storage.s3_client(_profile())
    assert (excinfo.value.stage, excinfo.value.code) == ("plan", "missing_s3_credentials")


# --- parse_receipt -----------------------------------------------------------


IDENTITY = {
    "session_id": "s1", "attempt_id": "a1", "task_id": "t1", "bundle_root": "/tmp/bundles",
}


def _receipt(**overrides):
    body = {
        "session_id": "s1", "attempt_id": "a1", "task_id": "t1",
        "bundle_root": "/tmp/bundles", "file_count": 2, "bytes": 34, "elapsed_s": 1.5,
    }
    body.update(overrides)
    return json.dumps(body)


def test_parse_receipt_returns_metrics():
    metrics = parse_receipt(_receipt(), identity=IDENTITY, expected_count=2, expected_bytes=34)
    assert metrics == {"attempt_id": "a1", "file_count": 2, "bytes": 34, "elapsed_s": 1.5}
    digest = "a" * 64
    metrics = parse_receipt(
        _receipt(lock_sha256=digest), identity=IDENTITY, expected_count=2, expected_bytes=34,
    )
    assert metrics["lock_sha256"] == digest


@pytest.mark.parametrize(
    "text,expected",
    [
        ("", "receipt_invalid"),
        ("not json", "receipt_invalid"),
        ("[]", "receipt_mismatch"),
        (_receipt(session_id="other"), "receipt_mismatch"),
        (_receipt(bundle_root="/other"), "receipt_mismatch"),
        (_receipt(file_count=3), "receipt_invalid"),
        (_receipt(file_count=True), "receipt_invalid"),
        (_receipt(bytes=35), "receipt_invalid"),
        (_receipt(elapsed_s=-1), "receipt_invalid"),
        (_receipt(elapsed_s=float("nan")), "receipt_invalid"),
        (_receipt(lock_sha256="xyz"), "receipt_invalid"),
        ("x" * 8193, "receipt_invalid"),
    ],
)
def test_parse_receipt_rejects_invalid_text(text, expected):
    with pytest.raises(InputPreparationError) as excinfo:
        parse_receipt(text, identity=IDENTITY, expected_count=2, expected_bytes=34)
    assert (excinfo.value.stage, excinfo.value.code) == ("receipt", expected)


def test_parse_receipt_uses_custom_stage():
    with pytest.raises(InputPreparationError) as excinfo:
        parse_receipt("bad", identity=IDENTITY, expected_count=0, expected_bytes=0, stage="download")
    assert (excinfo.value.stage, excinfo.value.code) == ("download", "receipt_invalid")


@pytest.mark.parametrize(
    "receipt_count,expected_count",
    [(0, 0), (0, 1), (1, 0)],
)
def test_parse_receipt_rejects_empty_bundle(receipt_count, expected_count):
    with pytest.raises(InputPreparationError) as excinfo:
        parse_receipt(
            _receipt(file_count=receipt_count, bytes=0),
            identity=IDENTITY, expected_count=expected_count, expected_bytes=0,
        )
    assert (excinfo.value.stage, excinfo.value.code) == ("receipt", "receipt_invalid")


# --- stderr mapping and argv -------------------------------------------------


@pytest.mark.parametrize(
    "message,code",
    list(DOWNLOAD_STDERR_CODES.items())
    + [(DOWNLOAD_TIMEOUT_STDERR, "timeout"), ("something else", "download_failed"), ("", "download_failed")],
)
def test_download_failure_code(message, code):
    assert download_failure_code(message) == code


def test_input_bundle_argv_matches_input_bundle_cli():
    argv = input_bundle_argv(
        "/app/results/j1/s1/input-plan.json", "abc",
        {"session_id": "s1", "attempt_id": "a1", "task_id": "t1"},
        "/tmp/bundle", 123.0, allow_http=True,
    )
    assert argv == [
        "/opt/harbor-env/bin/python", "-I", "/opt/safactory-harbor/input_bundle.py",
        "--plan", "/app/results/j1/s1/input-plan.json", "--plan-sha256", "abc",
        "--session-id", "s1", "--attempt-id", "a1", "--task-id", "t1",
        "--profile-subdir", "harbor-runtime-profile",
        "--bundle-root", "/tmp/bundle", "--timeout-s", "123.0", "--allow-http",
    ]
    assert "--allow-http" not in input_bundle_argv(
        "/p", "h", {"session_id": "s", "attempt_id": "a", "task_id": "t"}, "/b", 1,
    )


# --- transports --------------------------------------------------------------


def test_results_dir_transport_publish_and_discard(tmp_path):
    transport = ResultsDirTransport(
        local_dir=tmp_path / "results" / "job1" / "session1",
        container_dir="/app/results/job1/session1",
    )
    path = asyncio.run(transport.publish("attempt-1", b'{"plan":1}'))
    assert path == "/app/results/job1/session1/input-plan.json"
    plan_file = transport.local_plan_path
    assert plan_file.read_bytes() == b'{"plan":1}'
    assert stat.S_IMODE(plan_file.stat().st_mode) == 0o600
    assert stat.S_IMODE(plan_file.parent.stat().st_mode) == 0o700
    assert not list(plan_file.parent.glob("*.part"))
    asyncio.run(transport.discard("attempt-1"))
    assert not plan_file.exists()
    asyncio.run(transport.discard("attempt-1"))


def test_results_dir_transport_rejects_bad_input(tmp_path):
    transport = ResultsDirTransport(local_dir=tmp_path, container_dir="/app/results/j/s")
    for attempt in ("", "../x", "a/b", "-bad"):
        with pytest.raises(ValueError):
            asyncio.run(transport.publish(attempt, b"x"))
    for plan in (b"", b"x" * (storage.MAX_PLAN_BYTES + 1), b"\xff"):
        with pytest.raises(ValueError):
            asyncio.run(transport.publish("attempt-1", plan))


def test_results_dir_transport_clears_stale_receipt_and_error_log(tmp_path):
    transport = ResultsDirTransport(local_dir=tmp_path / "session", container_dir="/app/results/session")
    transport.local_dir.mkdir(parents=True)
    transport.local_receipt_path.write_text("stale receipt")
    transport.local_error_log_path.write_text("stale error")
    asyncio.run(transport.publish("attempt-1", b"{}"))
    assert not transport.local_receipt_path.exists()
    assert not transport.local_error_log_path.exists()
    assert transport.local_plan_path.read_bytes() == b"{}"


def test_results_dir_transport_rejects_symlink_directory(tmp_path):
    target = tmp_path / "target"
    target.mkdir()
    link = tmp_path / "session"
    link.symlink_to(target, target_is_directory=True)
    transport = ResultsDirTransport(local_dir=link, container_dir="/app/results/session")
    with pytest.raises(RuntimeError, match="symbolic link"):
        asyncio.run(transport.publish("attempt-1", b"{}"))
    assert not (target / "input-plan.json").exists()


def test_results_dir_transport_publish_settles_write_before_cancel(tmp_path):
    import threading

    transport = ResultsDirTransport(local_dir=tmp_path / "session", container_dir="/app/results/session")
    original = transport._write_plan
    started = threading.Event()
    release = threading.Event()

    def slow_write(plan):
        started.set()
        assert release.wait(5)
        original(plan)

    transport._write_plan = slow_write

    async def main():
        task = asyncio.create_task(transport.publish("attempt-1", b"{}"))
        await asyncio.to_thread(started.wait, 5)
        task.cancel()
        await asyncio.sleep(0.05)
        assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        return transport.local_plan_path.read_bytes()

    assert asyncio.run(main()) == b"{}"


def test_sandbox_files_transport_delegates(monkeypatch):
    from clusters import sandbox_input_plan

    calls = []

    async def write(sandbox, attempt, plan):
        calls.append(("write", sandbox, attempt, plan))
        return "/run/safactory-inputs/attempt-1/plan.json"

    async def delete(sandbox, attempt):
        calls.append(("delete", sandbox, attempt))

    monkeypatch.setattr(sandbox_input_plan, "write_private_plan", write)
    monkeypatch.setattr(sandbox_input_plan, "delete_private_plan", delete)
    sandbox = object()
    transport = SandboxFilesTransport(sandbox)
    assert asyncio.run(transport.publish("attempt-1", b"{}")) == "/run/safactory-inputs/attempt-1/plan.json"
    asyncio.run(transport.discard("attempt-1"))
    assert calls == [("write", sandbox, "attempt-1", b"{}"), ("delete", sandbox, "attempt-1")]


# --- S3BundlePreparer --------------------------------------------------------


class _FakeTransport:
    def __init__(self, *, fail_publish=False):
        self.published = []
        self.discarded = []
        self.fail_publish = fail_publish

    async def publish(self, attempt_id, plan):
        if self.fail_publish:
            raise RuntimeError("boom")
        self.published.append((attempt_id, plan))
        return f"/target/{attempt_id}/plan.json"

    async def discard(self, attempt_id):
        self.discarded.append(attempt_id)


def _lease(runtime="rjob", **runtime_config):
    return SimpleNamespace(runtime=runtime, runtime_config=runtime_config)


def _request(**overrides):
    params = _env_params(bundle_root="/tmp/bundles", **overrides)
    return SimpleNamespace(
        agent_name="harbor", session_id="session-1", env_params=params,
    )


def _planned(body=b'{"plan":1}', count=1, size=10):
    return storage.PlannedBundle(
        body=body, sha256=hashlib.sha256(body).hexdigest(),
        file_count=count, bytes=size, expires_at=time.time() + 60,
    )


def test_preparer_publishes_plan_and_returns_prepared(monkeypatch):
    monkeypatch.setattr(storage, "plan_s3_bundle", lambda *a, **k: _planned())
    transport = _FakeTransport()
    preparer = S3BundlePreparer(_config(prepare_timeout_s=30, bundle_download_timeout_s=20), runtime="rjob")
    prepared = asyncio.run(preparer.prepare(lease=_lease(), request=_request(), transport=transport))
    assert prepared.attempt_id
    assert prepared.plan_path == f"/target/{prepared.attempt_id}/plan.json"
    assert prepared.expected_count == 1 and prepared.expected_bytes == 10
    assert prepared.plan_sha256 == hashlib.sha256(b'{"plan":1}').hexdigest()
    assert prepared.bundle_request.bundle_root == "/tmp/bundles"
    assert prepared.profile.name == "test-profile"
    assert transport.published == [(prepared.attempt_id, b'{"plan":1}')]
    assert transport.discarded == []
    assert preparer.download_timeout_s == 20.0


def test_preparer_rejects_wrong_runtime_or_agent():
    preparer = S3BundlePreparer(_config(), runtime="rjob")
    for lease, request in (
        (_lease(runtime="sandbox"), _request()),
        (_lease(), SimpleNamespace(agent_name="other", session_id="s", env_params=_env_params())),
    ):
        with pytest.raises(InputPreparationError) as excinfo:
            asyncio.run(preparer.prepare(lease=lease, request=request, transport=_FakeTransport()))
        assert (excinfo.value.stage, excinfo.value.code) == ("request", "invalid_s3_bundle_source")


def test_preparer_publish_failure_discards(monkeypatch):
    monkeypatch.setattr(storage, "plan_s3_bundle", lambda *a, **k: _planned())
    transport = _FakeTransport(fail_publish=True)
    preparer = S3BundlePreparer(_config(), runtime="rjob")
    with pytest.raises(InputPreparationError) as excinfo:
        asyncio.run(preparer.prepare(lease=_lease(), request=_request(), transport=transport))
    assert (excinfo.value.stage, excinfo.value.code) == ("transfer", "transfer_failed")
    assert len(transport.discarded) == 1


def test_preparer_plan_failure_does_not_publish(monkeypatch):
    def boom(*a, **k):
        raise InputPreparationError("plan", "object_missing")

    monkeypatch.setattr(storage, "plan_s3_bundle", boom)
    transport = _FakeTransport()
    preparer = S3BundlePreparer(_config(), runtime="rjob")
    with pytest.raises(InputPreparationError) as excinfo:
        asyncio.run(preparer.prepare(lease=_lease(), request=_request(), transport=transport))
    assert (excinfo.value.stage, excinfo.value.code) == ("plan", "object_missing")
    assert transport.published == [] and transport.discarded == []


def test_preparer_enforces_local_storage_limit(monkeypatch):
    monkeypatch.setattr(storage, "plan_s3_bundle", lambda *a, **k: _planned(size=101))
    transport = _FakeTransport()
    preparer = S3BundlePreparer(_config(), runtime="rjob")
    with pytest.raises(InputPreparationError) as excinfo:
        asyncio.run(preparer.prepare(
            lease=_lease(), request=_request(), transport=transport, max_bytes=100,
        ))
    assert (excinfo.value.stage, excinfo.value.code) == ("plan", "local_storage_exceeded")
    assert transport.published == []


# --- RJob prelude, receipt collection and command composition ----------------


def _prepared_for_prelude(tmp_path):
    transport = ResultsDirTransport(
        local_dir=tmp_path / "results" / "job1" / "session1",
        container_dir="/app/results/job1/session1",
    )
    return storage.PreparedPlan(
        attempt_id="attempt-1",
        plan_path=transport.container_plan_path,
        plan_sha256="deadbeef",
        expected_count=1,
        expected_bytes=10,
        remaining_s=5.0,
        bundle_request=_bundle(),
        profile=_profile(),
        identity={"session_id": "session-1", "attempt_id": "attempt-1", "task_id": "task-001"},
    ), transport


def test_rjob_prelude_contains_argv_and_redirects(tmp_path):
    prepared, transport = _prepared_for_prelude(tmp_path)
    prelude = build_rjob_input_prelude(
        prepared=prepared, transport=transport, download_timeout_s=60,
    )
    assert "input_bundle.py" in prelude
    assert "--plan-sha256 deadbeef" in prelude
    assert "--bundle-root /tmp/safactory-harbor/harbor-bundle" in prelude
    assert "--allow-http" in prelude
    assert "> /app/results/job1/session1/input-receipt.json 2> /app/results/job1/session1/input-error.log" in prelude
    assert "rm -f -- /app/results/job1/session1/input-receipt.json" in prelude
    assert prelude.rstrip().endswith("exit 1\nfi")
    assert "mkdir -p -- /tmp/safactory-harbor/harbor-bundle" in prelude
    assert "[ -L /tmp/safactory-harbor/harbor-bundle ]" in prelude


def test_rjob_prelude_quotes_paths_and_bundle_root(tmp_path):
    prepared, transport = _prepared_for_prelude(tmp_path)
    bundle = storage.BundleRequest(
        task_id="task-001", profile_name="test-profile",
        profile_subdir="harbor-runtime-profile",
        bundle_root="/tmp/a b'\"c/bundles", image_load_mode="task",
        shared_images_subdir="shared-images",
    )
    prepared = storage.PreparedPlan(**{**prepared.__dict__, "bundle_request": bundle})
    prelude = build_rjob_input_prelude(prepared=prepared, transport=transport, download_timeout_s=60)
    assert "'/tmp/a b'\"'\"'\"c/bundles'" in prelude


def test_rjob_prelude_omits_allow_http_for_https(tmp_path):
    prepared, transport = _prepared_for_prelude(tmp_path)
    profile = S3Profile(
        name="p", endpoint_url="https://s3.example.internal", bucket="b", prefix="p",
        region_name="us-east-1", url_ttl_s=60,
        access_key_id_env="A", secret_access_key_env="B",
    )
    prepared = storage.PreparedPlan(**{**prepared.__dict__, "profile": profile})
    prelude = build_rjob_input_prelude(prepared=prepared, transport=transport, download_timeout_s=60)
    assert "--allow-http" not in prelude


def test_collect_input_receipt_success_and_failures(tmp_path):
    prepared, transport = _prepared_for_prelude(tmp_path)
    transport.local_dir.mkdir(parents=True)
    transport.local_receipt_path.write_text(json.dumps({
        "session_id": "session-1", "attempt_id": "attempt-1", "task_id": "task-001",
        "bundle_root": "/tmp/safactory-harbor/harbor-bundle",
        "file_count": 1, "bytes": 10, "elapsed_s": 0.5,
    }))
    metrics, error = RJobEpisodeRunner._collect_input_receipt(transport, prepared)
    assert error is None and metrics == {
        "attempt_id": "attempt-1", "file_count": 1, "bytes": 10, "elapsed_s": 0.5,
    }

    transport.local_receipt_path.unlink()
    transport.local_error_log_path.write_text("input object is missing\n")
    metrics, error = RJobEpisodeRunner._collect_input_receipt(transport, prepared)
    assert metrics is None and (error.stage, error.code) == ("download", "object_missing")

    transport.local_error_log_path.write_text(DOWNLOAD_TIMEOUT_STDERR + "\n")
    _, error = RJobEpisodeRunner._collect_input_receipt(transport, prepared)
    assert (error.stage, error.code) == ("download", "timeout")

    transport.local_error_log_path.unlink()
    _, error = RJobEpisodeRunner._collect_input_receipt(transport, prepared)
    assert (error.stage, error.code) == ("download", "input_preparation_failed")

    transport.local_receipt_path.write_text("{}")
    _, error = RJobEpisodeRunner._collect_input_receipt(transport, prepared)
    assert (error.stage, error.code) == ("receipt", "receipt_mismatch")


def test_command_with_embedded_files_prefix_gates_quoted_runner():
    command = RJobClusterBackend._command_with_embedded_files(
        {}, "python runner.py", "set -eu\necho 'prelude quotes'",
    )
    assert command == (
        "/bin/sh -c " + shlex.quote("set -eu\necho 'prelude quotes'") + " || exit $?\n"
        "exec /bin/sh -c " + shlex.quote("python runner.py")
    )


def test_command_with_embedded_files_writes_files_before_prefix(tmp_path):
    source = tmp_path / "script.py"
    source.write_text("print(1)\n")
    command = RJobClusterBackend._command_with_embedded_files(
        {"embedded_files": [{"source": str(source), "target": "/opt/x/script.py"}]},
        "python runner.py",
        "download",
    )
    lines = command.splitlines()
    assert lines[0] == "set -eu"
    assert "PY" in lines
    assert lines[-2] == "/bin/sh -c download || exit $?"
    assert lines[-1] == "exec /bin/sh -c 'python runner.py'"
    assert "exec " not in "\n".join(lines[:lines.index("PY")])


def test_command_with_embedded_files_without_prefix_unchanged(tmp_path):
    source = tmp_path / "script.py"
    source.write_text("print(1)\n")
    command = RJobClusterBackend._command_with_embedded_files(
        {"embedded_files": [{"source": str(source), "target": "/opt/x/script.py"}]},
        "python runner.py",
    )
    assert command.splitlines()[-1] == "exec python runner.py"


def test_command_prefix_failure_blocks_semicolon_runner(tmp_path):
    marker = tmp_path / "followup"
    command = RJobClusterBackend._command_with_embedded_files(
        {}, f"/bin/echo runner; /bin/echo followup > {shlex.quote(str(marker))}", "exit 1",
    )
    result = subprocess.run(["sh", "-c", command], capture_output=True, text=True)
    assert result.returncode == 1
    assert result.stdout == ""
    assert not marker.exists()


def test_command_prefix_failure_blocks_or_runner(tmp_path):
    marker = tmp_path / "fallback"
    command = RJobClusterBackend._command_with_embedded_files(
        {}, f"/bin/echo runner || /bin/echo fallback > {shlex.quote(str(marker))}", "exit 1",
    )
    result = subprocess.run(["sh", "-c", command], capture_output=True, text=True)
    assert result.returncode == 1
    assert result.stdout == ""
    assert not marker.exists()


def test_command_prefix_success_runs_compound_runner_as_script(tmp_path):
    command = RJobClusterBackend._command_with_embedded_files(
        {}, f"cd {shlex.quote(str(tmp_path))} && /bin/pwd", "exit 0",
    )
    result = subprocess.run(["sh", "-c", command], capture_output=True, text=True)
    assert result.returncode == 0
    assert result.stdout.strip() == str(tmp_path)


def test_build_job_uses_command_prefix():
    class _Struct:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    backend = RJobClusterBackend()
    backend.symbols = lambda: {
        name: _Struct
        for name in ("Job", "Metadata", "Spec", "Task", "Template", "Container", "Resources", "Affinity")
    }
    job = backend.build_job(
        cfg={},
        lease=SimpleNamespace(
            image="busybox:latest", run_command="python runner.py", workdir="",
            agent_name="harbor", agent_id="harbor-id",
        ),
        request=SimpleNamespace(job_id="j", session_id="s"),
        rjob_name="name",
        env={},
        command_prefix="echo prelude",
    )
    container = job.spec.tasks["main"].template.containers[0]
    assert container.command == [
        "sh", "-lc",
        "/bin/sh -c 'echo prelude' || exit $?\nexec /bin/sh -c 'python runner.py'",
    ]


def test_container_command_args_keep_small_script_inline():
    assert RJobClusterBackend._container_command("python runner.py") == [
        "sh", "-lc", "python runner.py",
    ]


def test_container_command_args_chunk_oversized_script():
    # Linux MAX_ARG_STRLEN is 128 KiB per argv entry; embedded runner.py plus
    # input_bundle.py can exceed it when serialized into one `sh -lc` argument.
    script = "set -eu\n: <<'X'\n" + ("a" * 150000) + "\nX\necho CHUNK_OK\n"
    command = RJobClusterBackend._container_command(script)
    assert command[:2] == ["sh", "-lc"]
    assert command[3] == "sh"
    assert len(command) > 4
    assert all(len(part.encode("utf-8")) < 128 * 1024 for part in command)
    assert "".join(command[4:]) == script

    import subprocess
    # `-l` would source the host's /etc/profile scripts; exercise the bootstrap itself.
    result = subprocess.run(
        ["sh", "-c", command[2], command[3], *command[4:]],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0
    assert "CHUNK_OK" in result.stdout


def test_build_job_chunks_oversized_embedded_files(tmp_path):
    class _Struct:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    source = tmp_path / "big.py"
    source.write_text("# " + "a" * 100 + "\n" + ("# filler\n" * 14000))
    backend = RJobClusterBackend()
    backend.symbols = lambda: {
        name: _Struct
        for name in ("Job", "Metadata", "Spec", "Task", "Template", "Container", "Resources", "Affinity")
    }
    job = backend.build_job(
        cfg={"embedded_files": [{"source": str(source), "target": "/opt/x/big.py"}]},
        lease=SimpleNamespace(
            image="busybox:latest", run_command="python runner.py", workdir="",
            agent_name="harbor", agent_id="harbor-id",
        ),
        request=SimpleNamespace(job_id="j", session_id="s"),
        rjob_name="name",
        env={},
    )
    container = job.spec.tasks["main"].template.containers[0]
    assert len(container.command) > 4
    assert all(len(part.encode("utf-8")) < 128 * 1024 for part in container.command)


def test_rjob_input_preparer_writes_plan_under_results(monkeypatch, tmp_path):
    monkeypatch.setattr(storage, "plan_s3_bundle", lambda *a, **k: _planned())
    preparer = __import__(
        "manager.rjob_episode_runner", fromlist=["RJobInputPreparer"],
    ).RJobInputPreparer(_config(), results_root=tmp_path)
    lease = _lease(local_storage_in_mb=1)
    request = SimpleNamespace(
        agent_name="harbor", session_id="session-1", job_id="job-1", env_params=_env_params(
            bundle_root="/tmp/bundles",
        ),
    )
    planned, transport = asyncio.run(preparer.prepare(lease=lease, request=request))
    assert transport.local_plan_path == tmp_path / "job-1" / "session-1" / "input-plan.json"
    assert transport.container_plan_path == "/app/results/job-1/session-1/input-plan.json"
    assert transport.local_plan_path.read_bytes() == b'{"plan":1}'
    assert planned.plan_path == "/app/results/job-1/session-1/input-plan.json"
    assert preparer.build_prelude(planned, transport).startswith("set -eu\n")


# --- configuration and runner integration ------------------------------------


def _run_args(config_path):
    from args import parse_simulation_args

    return parse_simulation_args(["--mode", "rjob", "--rjob-config", str(config_path)])


def test_rjob_global_config_reads_top_level_input_storage(tmp_path):
    import yaml

    from manager.simulation_config import load_simulation_run_config

    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump({
        "rjob": {"charged_group": "group", "gateway_base_url": "http://gateway/v1/sessions"},
        "input_storage": {
            "prepare_timeout_s": 60,
            "bundle_download_timeout_s": 30,
            "s3_profiles": {"test-profile": PROFILE},
        },
    }))
    run_config = load_simulation_run_config(_run_args(config_path))
    assert run_config.rjob_config["charged_group"] == "group"
    assert run_config.input_storage_config["prepare_timeout_s"] == 60.0
    assert run_config.input_storage_config["bundle_download_timeout_s"] == 30.0
    assert run_config.input_storage_config["s3_profiles"]["test-profile"]["bucket"] == "delivery-bucket"


def _runner_request():
    from manager.types import SimulationStartRequest

    return SimulationStartRequest(
        job_id="job-1", session_id="session-1", agent_name="harbor", agent_id="harbor-id",
        group_id="group", gateway_base_url="http://gateway/v1/sessions", model="model",
        temperature=0.0, max_steps=1, storage_type="sqlite",
        env_params=_env_params(bundle_root="/tmp/bundles"),
    )


def _runner_lease():
    from manager.types import SimulationAgentLease

    return SimulationAgentLease(
        agent_name="harbor", agent_id="harbor-id", group_id="group", image="image",
        row_id=1, runtime="rjob", runtime_config={"local_storage_in_mb": 100},
        run_command="python runner.py",
    )


def test_rjob_runner_reports_missing_input_storage_without_submit():
    runner = RJobEpisodeRunner(timeout_s=1.0, input_preparer=None)
    result = asyncio.run(runner.start(_runner_lease(), _runner_request()))
    assert result.status == "failed"
    assert result.error_text == "request: s3_input_storage_not_configured"
    assert result.metrics["phase"] == "input_prepare"
    assert result.metrics["input_prepare_code"] == "s3_input_storage_not_configured"
    assert result.metrics["runtime"] == "rjob"


class _FakeRJobCluster:
    def __init__(self, tmp_path, receipt_writer):
        self.tmp_path = tmp_path
        self.receipt_writer = receipt_writer
        self.command_prefixes = []
        self.cleaned = []

    def resolve_gateway_base_url(self, cfg, request):
        return request.gateway_base_url

    def client(self, cfg):
        return object()

    def build_job_name(self, cfg, lease, request):
        return "rjob-name"

    def build_job(self, *, cfg, lease, request, rjob_name, env, command_prefix=None):
        self.command_prefixes.append(command_prefix)
        return {"job": rjob_name}

    def submit_kwargs(self, cfg):
        return {}

    async def submit_job(self, client, job, submit_kwargs):
        return "submitted-job"

    async def wait_terminal(self, client, submitted_name, **kwargs):
        self.receipt_writer(self.tmp_path / "job-1" / "session-1")
        return "Succeeded", 1

    async def logs_text(self, client, submitted_name, *, suppress_errors=False):
        return json.dumps({
            "status": "succeeded", "total_reward": 1.0, "step_count": 3,
            "terminated": True, "truncated": False,
        })

    async def stop_job(self, client, submitted_name):
        return None

    async def cleanup_job(self, client, submitted_name, *, cfg, terminal_status):
        self.cleaned.append(submitted_name)


def _write_receipt(session_dir: Path, *, attempt_id: str | None = None):
    session_dir.mkdir(parents=True, exist_ok=True)
    if attempt_id is None:
        plan = json.loads((session_dir / "input-plan.json").read_text())
        attempt_id = plan["attempt_id"]
    (session_dir / "input-receipt.json").write_text(json.dumps({
        "session_id": "session-1", "attempt_id": attempt_id, "task_id": "task-001",
        "bundle_root": "/tmp/bundles", "file_count": 1, "bytes": 10, "elapsed_s": 0.25,
    }))


def _planned_echoing_identity(profile, request, *, identity, deadline, cancelled):
    body = json.dumps({**identity, "schema": 2}).encode()
    return storage.PlannedBundle(
        body=body, sha256=hashlib.sha256(body).hexdigest(),
        file_count=1, bytes=10, expires_at=time.time() + 60,
    )


def test_rjob_runner_prepares_input_attaches_receipt_and_cleans_plan(monkeypatch, tmp_path):
    from manager.rjob_episode_runner import RJobInputPreparer

    monkeypatch.setattr(storage, "plan_s3_bundle", _planned_echoing_identity)
    runner = RJobEpisodeRunner(
        timeout_s=1.0,
        input_preparer=RJobInputPreparer(_config(), results_root=tmp_path),
    )
    fake = _FakeRJobCluster(tmp_path, _write_receipt)
    runner._cluster = fake
    result = asyncio.run(runner.start(_runner_lease(), _runner_request()))
    assert result.status == "succeeded" and result.total_reward == 1.0
    assert result.metrics["input_preparation"] == {
        "attempt_id": result.metrics["input_preparation"]["attempt_id"],
        "file_count": 1, "bytes": 10, "elapsed_s": 0.25,
    }
    assert fake.command_prefixes and fake.command_prefixes[0].startswith("set -eu\n")
    assert "input-plan.json" in fake.command_prefixes[0]
    assert not (tmp_path / "job-1" / "session-1" / "input-plan.json").exists()
    assert fake.cleaned == ["submitted-job"]


def test_rjob_runner_returns_input_failure_when_receipt_missing(monkeypatch, tmp_path):
    from manager.rjob_episode_runner import RJobInputPreparer

    monkeypatch.setattr(storage, "plan_s3_bundle", _planned_echoing_identity)

    def write_error(session_dir: Path):
        session_dir.mkdir(parents=True, exist_ok=True)
        (session_dir / "input-error.log").write_text("input object is missing\n")

    runner = RJobEpisodeRunner(
        timeout_s=1.0,
        input_preparer=RJobInputPreparer(_config(), results_root=tmp_path),
    )
    fake = _FakeRJobCluster(tmp_path, write_error)
    runner._cluster = fake
    result = asyncio.run(runner.start(_runner_lease(), _runner_request()))
    assert result.status == "failed"
    assert result.error_text == "download: object_missing"
    assert result.metrics["phase"] == "input_prepare"
    assert result.metrics["input_prepare_stage"] == "download"
    assert result.metrics["input_prepare_code"] == "object_missing"
    assert result.metrics["rjob_name"] == "submitted-job"
    assert not (tmp_path / "job-1" / "session-1" / "input-plan.json").exists()


def test_rjob_runner_without_bundle_source_passes_no_prefix(monkeypatch, tmp_path):
    from dataclasses import replace

    runner = RJobEpisodeRunner(timeout_s=1.0, input_preparer=None)
    fake = _FakeRJobCluster(tmp_path, lambda session_dir: None)
    runner._cluster = fake
    request = replace(_runner_request(), env_params={"task_family": "harbor"})
    result = asyncio.run(runner.start(_runner_lease(), request))
    assert result.status == "succeeded"
    assert fake.command_prefixes == [None]
    assert not (tmp_path / "results").exists()


def test_rjob_input_preparer_enforces_runtime_local_storage_limit(monkeypatch, tmp_path):
    from manager.rjob_episode_runner import RJobInputPreparer

    def oversized(profile, request, *, identity, deadline, cancelled):
        body = json.dumps({**identity, "schema": 2}).encode()
        return storage.PlannedBundle(
            body=body, sha256=hashlib.sha256(body).hexdigest(),
            file_count=1, bytes=2 * 1024 * 1024, expires_at=time.time() + 60,
        )

    monkeypatch.setattr(storage, "plan_s3_bundle", oversized)
    preparer = RJobInputPreparer(_config(), results_root=tmp_path)
    lease = _lease(local_storage_in_mb=1)
    request = SimpleNamespace(
        agent_name="harbor", session_id="session-1", job_id="job-1",
        env_params=_env_params(bundle_root="/tmp/bundles"),
    )
    with pytest.raises(InputPreparationError) as excinfo:
        asyncio.run(preparer.prepare(lease=lease, request=request))
    assert (excinfo.value.stage, excinfo.value.code) == ("plan", "local_storage_exceeded")
    assert not (tmp_path / "job-1" / "session-1" / "input-plan.json").exists()


def test_rjob_config_rejects_nested_input_storage(tmp_path):
    import yaml

    from manager.simulation_config import load_simulation_run_config

    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump({
        "rjob": {
            "charged_group": "group",
            "input_storage": {"s3_profiles": {"test-profile": PROFILE}},
        },
    }))
    with pytest.raises(ValueError, match="top level"):
        load_simulation_run_config(_run_args(config_path))


# --- Sandbox adapter ---------------------------------------------------------


def _sandbox_lease():
    from manager.types import SimulationAgentLease

    return SimulationAgentLease(
        agent_name="harbor", agent_id="harbor-id", group_id="group", image="image",
        row_id=1, runtime="sandbox", runtime_handle=object(),
        run_command="python runner.py",
    )


def _sandbox_request(session_id="session-1"):
    from manager.types import SimulationStartRequest

    return SimulationStartRequest(
        job_id="job-1", session_id=session_id, agent_name="harbor", agent_id="harbor-id",
        group_id="group", gateway_base_url="http://gateway/v1/sessions", model="model",
        temperature=0.0, max_steps=1, storage_type="sqlite", env_params=_env_params(),
    )


def _sandbox_receipt(command: str) -> str:
    import shlex

    words = shlex.split(command)
    attempt_id = words[words.index("--attempt-id") + 1]
    session_id = words[words.index("--session-id") + 1]
    return json.dumps({
        "session_id": session_id, "attempt_id": attempt_id, "task_id": "task-001",
        "bundle_root": "/work/safactory/harbor-bundle",
        "file_count": 1, "bytes": 10, "elapsed_s": 0.5,
    })


def _patch_sandbox_plan(monkeypatch):
    from clusters import sandbox_input_plan

    calls = {"written": [], "deleted": []}

    async def write(sandbox, attempt_id, plan):
        calls["written"].append((attempt_id, plan))
        return f"/run/safactory-inputs/{attempt_id}/plan.json"

    async def delete(sandbox, attempt_id):
        calls["deleted"].append(attempt_id)

    monkeypatch.setattr(sandbox_input_plan, "write_private_plan", write)
    monkeypatch.setattr(sandbox_input_plan, "delete_private_plan", delete)
    return calls


def test_sandbox_input_preparer_uses_download_timeout_and_cleans_plan(monkeypatch):
    from manager import sandbox_episode_runner
    from manager.sandbox_episode_runner import SandboxInputPreparer

    monkeypatch.setattr(storage, "plan_s3_bundle", _planned_echoing_identity)
    calls = _patch_sandbox_plan(monkeypatch)
    seen = {}

    async def run_command(sandbox, command, *, timeout_s):
        seen["command"] = command
        seen["timeout"] = timeout_s
        return SimpleNamespace(exit_code=0, stdout=_sandbox_receipt(command), stderr="")

    monkeypatch.setattr(sandbox_episode_runner, "run_sandbox_command", run_command)
    preparer = SandboxInputPreparer(_config(
        prepare_timeout_s=60, bundle_download_timeout_s=7, max_concurrent_preparations=1,
    ))
    metrics = asyncio.run(preparer.prepare(lease=_sandbox_lease(), request=_sandbox_request()))
    assert metrics["file_count"] == 1 and metrics["bytes"] == 10
    assert seen["timeout"] == 7.0
    assert "--timeout-s 7.0" in seen["command"]
    assert calls["deleted"] == [metrics["attempt_id"]]


def test_sandbox_input_preparer_reports_receipt_failure_with_receipt_stage(monkeypatch):
    from manager import sandbox_episode_runner
    from manager.sandbox_episode_runner import SandboxInputPreparer

    monkeypatch.setattr(storage, "plan_s3_bundle", _planned_echoing_identity)
    calls = _patch_sandbox_plan(monkeypatch)

    async def run_command(sandbox, command, *, timeout_s):
        return SimpleNamespace(exit_code=0, stdout="not json", stderr="")

    monkeypatch.setattr(sandbox_episode_runner, "run_sandbox_command", run_command)
    preparer = SandboxInputPreparer(_config())
    with pytest.raises(InputPreparationError) as excinfo:
        asyncio.run(preparer.prepare(lease=_sandbox_lease(), request=_sandbox_request()))
    assert (excinfo.value.stage, excinfo.value.code) == ("receipt", "receipt_invalid")
    assert len(calls["deleted"]) == 1


def test_sandbox_input_preparer_limits_concurrent_preparations(monkeypatch):
    from manager import sandbox_episode_runner
    from manager.sandbox_episode_runner import SandboxInputPreparer

    monkeypatch.setattr(storage, "plan_s3_bundle", _planned_echoing_identity)
    _patch_sandbox_plan(monkeypatch)
    state = {"active": 0, "max_active": 0}
    first_started = asyncio.Event()
    release_first = asyncio.Event()

    async def run_command(sandbox, command, *, timeout_s):
        state["active"] += 1
        state["max_active"] = max(state["max_active"], state["active"])
        try:
            if state["active"] == 1 and not first_started.is_set():
                first_started.set()
                await release_first.wait()
            return SimpleNamespace(exit_code=0, stdout=_sandbox_receipt(command), stderr="")
        finally:
            state["active"] -= 1

    monkeypatch.setattr(sandbox_episode_runner, "run_sandbox_command", run_command)
    preparer = SandboxInputPreparer(_config(max_concurrent_preparations=1))

    async def main():
        first = asyncio.create_task(preparer.prepare(lease=_sandbox_lease(), request=_sandbox_request()))
        await asyncio.wait_for(first_started.wait(), timeout=5)
        second = asyncio.create_task(
            preparer.prepare(lease=_sandbox_lease(), request=_sandbox_request("session-2"))
        )
        await asyncio.sleep(0.05)
        assert state["active"] == 1
        release_first.set()
        await asyncio.gather(first, second)

    asyncio.run(main())
    assert state["max_active"] == 1


def test_preparer_timeout_during_plan_does_not_publish(monkeypatch):
    def timeout(*a, **k):
        raise TimeoutError

    monkeypatch.setattr(storage, "plan_s3_bundle", timeout)
    transport = _FakeTransport()
    preparer = S3BundlePreparer(_config(), runtime="rjob")
    with pytest.raises(TimeoutError):
        asyncio.run(preparer.prepare(lease=_lease(), request=_request(), transport=transport))
    assert transport.published == [] and transport.discarded == []


def test_rjob_runner_timeout_attaches_receipt_metrics(monkeypatch, tmp_path):
    from manager.rjob_episode_runner import RJobInputPreparer

    monkeypatch.setattr(storage, "plan_s3_bundle", _planned_echoing_identity)

    class TimeoutCluster(_FakeRJobCluster):
        async def wait_terminal(self, client, submitted_name, **kwargs):
            _write_receipt(self.tmp_path / "job-1" / "session-1")
            raise TimeoutError("timed out")

    runner = RJobEpisodeRunner(
        timeout_s=1.0,
        input_preparer=RJobInputPreparer(_config(), results_root=tmp_path),
    )
    runner._cluster = TimeoutCluster(tmp_path, lambda session_dir: None)
    result = asyncio.run(runner.start(_runner_lease(), _runner_request()))
    assert result.status == "truncated" and result.truncated
    assert result.metrics["input_preparation"]["file_count"] == 1
    assert result.metrics["input_preparation"]["bytes"] == 10
    assert not (tmp_path / "job-1" / "session-1" / "input-plan.json").exists()



# --- empty-input circuit breaker ---------------------------------------------


def _run_config(**overrides):
    values = dict(
        job_id="job-1",
        agent_root="agents",
        agent_config=None,
        agent_start_config=None,
        storage_type="local",
        db_url="sqlite://",
        pool_size=1,
        warm_pool_size=0,
        startup_submit_count=0,
        followup_submit_batch=1,
        mode="docker",
        gateway_base_url="http://gateway",
        llm_model="model",
        llm_temperature=0.0,
        max_steps=1,
        agent_start_timeout_s=60.0,
        docker_bin="docker",
        docker_pull_policy="ifnotpresent",
        docker_image_archive_dir="",
        cleanup_docker_image=False,
        docker_startup_concurrency=1,
    )
    values.update(overrides)
    return SimulationRunConfig(**values)


def _start_result(status="failed", metrics=None):
    return SimulationStartResult(
        session_id="session-1",
        status=status,
        total_reward=None,
        step_count=0,
        terminated=True,
        truncated=False,
        error_text="",
        metrics=metrics or {},
    )


def _empty_input_result():
    return _start_result(
        metrics={
            "phase": "input_prepare",
            "input_prepare_stage": "plan",
            "input_prepare_code": "empty_s3_task_prefix",
        }
    )


def test_circuit_breaker_opens_on_consecutive_empty_inputs():
    breaker = _SimulationCircuitBreaker(_run_config(circuit_breaker_consecutive_empty_inputs=3))

    async def run():
        assert await breaker.record(_empty_input_result()) is False
        assert await breaker.record(_empty_input_result()) is False
        assert await breaker.record(_empty_input_result()) is True

    asyncio.run(run())
    assert breaker.is_open()
    assert breaker.reason() == "empty_inputs=3"


def test_circuit_breaker_empty_input_streak_resets_on_other_result():
    breaker = _SimulationCircuitBreaker(_run_config(circuit_breaker_consecutive_empty_inputs=2))

    async def run():
        assert await breaker.record(_empty_input_result()) is False
        assert await breaker.record(_start_result(status="succeeded")) is False
        assert await breaker.record(_empty_input_result()) is False
        assert breaker.is_open() is False

    asyncio.run(run())
