import asyncio
from types import SimpleNamespace

import pytest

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
