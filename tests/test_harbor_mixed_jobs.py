import asyncio
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from clusters import sandbox_cluster
from clusters.sandbox_cluster import RuntimeConfigurationError, _resolve_harbor_volumes
from core.data_manager.load_yaml import load_yaml_configs
from core.data_manager.manager import DataManager
from core.data_manager.strategy import cloud_strategy_impl as cloud
from core.data_manager.yaml_aggregator import _expand_environment_rows
from core.runtime_metadata import SAFACTORY_INTERNAL_ENV_KEY, strip_internal_env_params
from gateway.config import GatewayConfig
from gateway.models import GatewaySessionBinding
from gateway.storage import GatewayStorage
from gateway.trajectory_builder import build_gateway_step_row
from s3 import input_storage

ROOT = "/work/safactory/harbor-bundle"
S3 = {"type": "s3", "profile": "a"}
OVERRIDE = {"bin": "a/bin", "shared_images": "a/shared-images"}
HARNESS_CONFIG = """
environments:
  - env_name: harbor
    harness: claude-code
    env_image: img
    env_params: {task_family: harbor}
  - env_name: harbor
    harness: codex
    env_image: img
    env_params: {task_family: harbor}
"""


def _block(task_idx, env_num=1):
    return {"env_name": "harbor", "env_num": env_num, "task_idx": task_idx, "env_params": {}}


def _sandbox_cfg(shared_segment="shared-images"):
    def mount(sub_path, mount_path, read_only):
        return {"name": "project-default-afs", "subPath": sub_path, "mountPath": mount_path, "readOnly": read_only}

    return {"result_artifact_root": "/sandbox-data/results", "volumes": [
        mount("default/bin", f"{ROOT}/bin", True),
        mount(f"default/{shared_segment}", f"{ROOT}/{shared_segment}", True),
        mount("results", "/sandbox-data/results", False),
    ]}


def _sub_paths(cfg):
    return [volume["subPath"] for volume in cfg["volumes"]]


def _binding(session_id="s1", **kwargs):
    return GatewaySessionBinding(
        session_id=session_id, model="m", upstream_base_url=None,
        status="active", last_seen_at=None, job_id="job-1", **kwargs,
    )


def _harness_configs(tmp_path):
    path = tmp_path / "env.yaml"
    path.write_text(HARNESS_CONFIG, encoding="utf-8")
    return load_yaml_configs(str(path))


def test_group_id_separates_blocks_and_is_shared_by_replicas():
    rows = _expand_environment_rows("job", [_block(1, env_num=2), _block(1)])
    assert rows[0]["group_id"] == rows[1]["group_id"] != rows[2]["group_id"]


@pytest.mark.parametrize(("overrides", "expected"), [
    (OVERRIDE, ["a/bin", "a/shared-images", "results"]),
    (None, ["default/bin", "default/shared-images", "results"]),
])
def test_bundle_volumes_replace_only_input_mounts(overrides, expected):
    params = {"bundle_source": S3, "bundle_root": ROOT, "bundle_volumes": overrides}
    assert _sub_paths(_resolve_harbor_volumes(_sandbox_cfg(), "harbor", params)) == expected


@pytest.mark.parametrize(("overrides", "expected"), [
    ({"bin": "a/bin", "shared_images": "a/shared_images"},
     ["a/bin", "a/shared_images", "results"]),
    (None, ["default/bin", "default/shared_images", "results"]),
])
def test_bundle_volumes_accept_shared_images_underscore_mount(overrides, expected):
    params = {
        "bundle_source": S3, "bundle_root": ROOT,
        "shared_images_subdir": "shared_images", "bundle_volumes": overrides,
    }
    cfg = _sandbox_cfg("shared_images")
    assert _sub_paths(_resolve_harbor_volumes(cfg, "harbor", params)) == expected


@pytest.mark.parametrize(("cfg_segment", "param_segment"), [
    ("shared_images", "shared-images"),
    ("shared-images", "shared_images"),
    ("shared-images", "other"),
    ("shared_images", None),
])
def test_bundle_volumes_reject_shared_segment_mismatch(cfg_segment, param_segment):
    params = {"bundle_source": S3, "bundle_root": ROOT, "bundle_volumes": OVERRIDE}
    if param_segment is not None:
        params["shared_images_subdir"] = param_segment
    with pytest.raises(RuntimeConfigurationError):
        _resolve_harbor_volumes(_sandbox_cfg(cfg_segment), "harbor", params)


@pytest.mark.parametrize(("env_name", "params"), [
    ("harbor", {"bundle_source": S3, "bundle_root": ROOT, "bundle_volumes": {"bin": "a/bin"}}),
    ("harbor", {"bundle_source": S3, "bundle_root": ROOT, "bundle_volumes": {**OVERRIDE, "bin": "/abs"}}),
    ("harbor", {"bundle_root": ROOT, "bundle_volumes": OVERRIDE}),
    ("openclaw", {"bundle_source": S3, "bundle_root": ROOT, "bundle_volumes": OVERRIDE}),
])
def test_bundle_volumes_reject_invalid_or_unapplied_overrides(env_name, params):
    with pytest.raises(RuntimeConfigurationError):
        _resolve_harbor_volumes(_sandbox_cfg(), env_name, params)


def test_block_harness_is_internal_only(tmp_path):
    configs = _harness_configs(tmp_path)
    internal = [item["env_params"][SAFACTORY_INTERNAL_ENV_KEY] for item in configs]
    assert [item["harness"] for item in internal] == ["claude-code", "codex"]
    assert all("harness" not in strip_internal_env_params(item["env_params"]) for item in configs)


def test_gateway_binding_reads_harness_from_sqlite_env_row(tmp_path):
    rows = _expand_environment_rows("job-1", _harness_configs(tmp_path))
    db_url = f"sqlite://{tmp_path / 'steps.db'}"

    async def scenario():
        data_manager = DataManager(job_id="gateway", storage_type="sqlite", db_url=db_url)
        await data_manager.init()
        try:
            await data_manager.insert_environment_rows(rows)
            storage = GatewayStorage(
                GatewayConfig(storage_type="sqlite", storage_config={"db_url": db_url}),
                data_manager,
            )
            bindings = [_binding(row["env_id"]) for row in rows]
            for binding in bindings:
                await storage.bind_session_environment(binding)
            return [binding.harness for binding in bindings]
        finally:
            await data_manager.close()

    assert asyncio.run(scenario()) == ["claude-code", "codex"]


def test_step_row_carries_binding_harness():
    record = SimpleNamespace(
        job_id="job-1", session_id="s1", seq_id=1, requested_model="m",
        event_type="response", request="{}", is_truncated=False,
    )
    row = build_gateway_step_row(
        binding=_binding(harness="codex"), record=record,
        messages=[], response="{}", metadata={},
    )
    assert row["harness"] == "codex"


def test_cloud_landing_record_writes_harness(monkeypatch):
    captured = {}
    monkeypatch.setattr(cloud, "LandingRecord", lambda **kwargs: captured.update(kwargs))
    strategy = cloud.CloudStrategy(job_id="job-1")
    for harness in ("codex", None):
        strategy._landing_record_from_row({
            "record_id": "r1", "session_id": "s1", "step_id": 1,
            "job_id": "job-1", "llm_model": "m", "harness": harness,
        })
        assert captured["harness"] == harness


REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_harbor_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


harbor_runner = _load_harbor_module(
    "harbor_runner_bundle_layout_test", REPO_ROOT / "env/harbor/runner.py",
)
harbor_input_bundle = _load_harbor_module(
    "harbor_input_bundle_bundle_layout_test", REPO_ROOT / "env/harbor/input_bundle.py",
)


def test_shared_image_segment_constant_is_shared():
    expected = frozenset({"shared-images", "shared_images"})
    assert input_storage.SHARED_IMAGE_SEGMENTS == expected
    assert sandbox_cluster.SHARED_IMAGE_SEGMENTS is input_storage.SHARED_IMAGE_SEGMENTS
    assert harbor_runner.SHARED_IMAGE_SEGMENTS == expected
    assert harbor_input_bundle.SHARED_IMAGE_SEGMENTS == expected
    assert (
        sandbox_cluster.DEFAULT_SHARED_IMAGE_SEGMENT
        == input_storage.DEFAULT_SHARED_IMAGE_SEGMENT
        == harbor_runner.DEFAULT_SHARED_SUBDIR
        == "shared-images"
    )


def _runner_request(tmp_path, **params):
    bundle = tmp_path / "bundle"
    (bundle / "bin").mkdir(parents=True, exist_ok=True)
    (bundle / "bin" / "load_image.py").write_text("")
    env_params = {"dataset": {"task_id": "task"}, "bundle_root": str(bundle)}
    env_params.update(params)
    return {"session_id": "sess", "env_params": env_params}


def _prepare_runner_env(monkeypatch, tmp_path):
    monkeypatch.setenv(harbor_runner.RESULT_PATH_ENV, str(tmp_path / "result.json"))
    monkeypatch.delenv(harbor_runner.TEMPLATE_ENV, raising=False)


def test_preparation_metrics_uses_only_runspec_fields(tmp_path):
    spec = harbor_runner.RunSpec(
        session_id="sess",
        task_record=harbor_runner.TaskRecord(
            task_id="task", task_path=tmp_path / "task", bundle_root=tmp_path,
        ),
        gateway_url="http://gateway",
        reward_key="reward",
        timeout_s=harbor_runner.DEFAULT_TIMEOUT_S,
        result_path=tmp_path / "result.json",
        jobs_root=tmp_path / "jobs",
        harbor_job_name="job",
        template_path=tmp_path / "template.yaml",
    )
    metrics = harbor_runner._preparation_metrics(spec)
    assert metrics["image_load_mode"] == "task"
    assert metrics["task_id"] == "task"
    assert "agent_source" not in metrics


def test_resolve_run_spec_accepts_both_shared_image_spellings(tmp_path, monkeypatch):
    _prepare_runner_env(monkeypatch, tmp_path)
    for spelling in ("shared-images", "shared_images"):
        spec = harbor_runner.resolve_run_spec(
            _runner_request(tmp_path, shared_images_subdir=spelling),
        )
        assert spec.shared_images_subdir == spelling
        assert spec.timeout_s == harbor_runner.DEFAULT_TIMEOUT_S


def test_resolve_run_spec_rejects_unknown_shared_image_segment(tmp_path, monkeypatch):
    _prepare_runner_env(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="shared_images_subdir"):
        harbor_runner.resolve_run_spec(
            _runner_request(tmp_path, shared_images_subdir="_runtime"),
        )


def test_resolve_archive_path_accepts_both_shared_image_spellings():
    assert harbor_input_bundle.resolve_archive_path(
        "task", "../shared-images/a.tar",
    ) == "shared-images/a.tar"
    assert harbor_input_bundle.resolve_archive_path(
        "task", "../shared_images/a.tar",
    ) == "shared_images/a.tar"
    with pytest.raises(harbor_input_bundle.InputBundleError):
        harbor_input_bundle.resolve_archive_path("task", "../other/a.tar")
