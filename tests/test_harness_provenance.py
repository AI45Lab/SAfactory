import asyncio
from types import SimpleNamespace

from core.data_manager.load_yaml import load_yaml_configs
from core.data_manager.manager import DataManager
from core.data_manager.strategy import cloud_strategy_impl as cloud
from core.data_manager.yaml_aggregator import _expand_environment_rows
from core.runtime_metadata import SAFACTORY_INTERNAL_ENV_KEY, strip_internal_env_params
from gateway.config import GatewayConfig
from gateway.models import GatewaySessionBinding
from gateway.storage import GatewayStorage
from gateway.trajectory_builder import build_gateway_step_row

CONFIG = """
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


def _configs(tmp_path):
    path = tmp_path / "env.yaml"
    path.write_text(CONFIG, encoding="utf-8")
    return load_yaml_configs(str(path))


def _binding(session_id="s1", **kwargs):
    return GatewaySessionBinding(
        session_id=session_id, model="m", upstream_base_url=None,
        status="active", last_seen_at=None, job_id="job-1", **kwargs,
    )


def test_block_harness_is_internal_only(tmp_path):
    configs = _configs(tmp_path)
    internal = [item["env_params"][SAFACTORY_INTERNAL_ENV_KEY] for item in configs]
    assert [item["harness"] for item in internal] == ["claude-code", "codex"]
    assert all("harness" not in strip_internal_env_params(item["env_params"]) for item in configs)


def test_gateway_binding_reads_harness_from_sqlite_env_row(tmp_path):
    rows = _expand_environment_rows("job-1", _configs(tmp_path))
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
