import pytest

from clusters.sandbox_cluster import (
    RuntimeConfigurationError,
    _resolve_harbor_volumes,
    _validate_harbor_s3_volumes,
    _with_bundle_volumes,
)
from core.data_manager.yaml_aggregator import _expand_environment_rows
from core.runtime_metadata import SAFACTORY_INTERNAL_ENV_KEY

BUNDLE_ROOT = "/work/safactory/harbor-bundle"


def _config(dataset_path: str, task_idx: int, *, env_num: int = 1) -> dict:
    return {
        "env_name": "harbor",
        "env_num": env_num,
        "task_idx": task_idx,
        "env_image": "harbor-runtime",
        "env_params": {
            "bundle_root": BUNDLE_ROOT,
            SAFACTORY_INTERNAL_ENV_KEY: {"dataset_path": dataset_path},
        },
    }


def _sandbox_cfg() -> dict:
    return {
        "result_artifact_root": "/sandbox-data/results",
        "volumes": [
            {
                "name": "project-default-afs",
                "subPath": "harbor_delivery/bin",
                "mountPath": f"{BUNDLE_ROOT}/bin",
                "readOnly": True,
            },
            {
                "name": "project-default-afs",
                "subPath": "harbor_delivery/shared-images",
                "mountPath": f"{BUNDLE_ROOT}/shared-images",
                "readOnly": True,
            },
            {
                "name": "project-default-afs",
                "subPath": "results",
                "mountPath": "/sandbox-data/results",
                "readOnly": False,
            },
        ],
    }


def test_group_id_separates_datasets_with_same_env_name_and_task_idx():
    rows = _expand_environment_rows(
        "job",
        [_config("/data/a.jsonl", 1), _config("/data/b.jsonl", 1)],
    )

    assert len(rows) == 2
    assert rows[0]["group_id"] != rows[1]["group_id"]


def test_group_id_is_shared_by_env_num_replicas():
    rows = _expand_environment_rows("job", [_config("/data/a.jsonl", 1, env_num=3)])

    assert len(rows) == 3
    assert len({row["group_id"] for row in rows}) == 1


def test_group_id_changes_with_task_idx():
    rows = _expand_environment_rows(
        "job",
        [_config("/data/a.jsonl", 1), _config("/data/a.jsonl", 2)],
    )

    assert rows[0]["group_id"] != rows[1]["group_id"]


def test_bundle_volumes_replaces_input_subpaths_only():
    cfg = _sandbox_cfg()
    updated = _with_bundle_volumes(
        cfg,
        {
            "bundle_root": BUNDLE_ROOT,
            "bundle_volumes": {
                "bin": "harbor_delivery/cve/bin",
                "shared_images": "harbor_delivery/cve/shared-images",
            },
        },
    )

    assert [volume["subPath"] for volume in updated["volumes"]] == [
        "harbor_delivery/cve/bin",
        "harbor_delivery/cve/shared-images",
        "results",
    ]
    assert cfg["volumes"][0]["subPath"] == "harbor_delivery/bin"
    _validate_harbor_s3_volumes(BUNDLE_ROOT, updated)


def test_bundle_volumes_without_override_keeps_config():
    cfg = _sandbox_cfg()

    updated = _with_bundle_volumes(cfg, {"bundle_root": BUNDLE_ROOT})

    assert updated == cfg
    assert updated is not cfg


@pytest.mark.parametrize(
    "overrides",
    [
        {"bin": "harbor_delivery/cve/bin"},
        {"bin": "harbor_delivery/cve/bin", "shared_images": "x", "extra": "y"},
        {"bin": "", "shared_images": "harbor_delivery/cve/shared-images"},
        {"bin": None, "shared_images": "harbor_delivery/cve/shared-images"},
    ],
)
def test_bundle_volumes_requires_exact_keys(overrides):
    with pytest.raises(RuntimeConfigurationError):
        _with_bundle_volumes(
            _sandbox_cfg(),
            {"bundle_root": BUNDLE_ROOT, "bundle_volumes": overrides},
        )


def test_bundle_volumes_requires_expected_mounts():
    cfg = _sandbox_cfg()
    cfg["volumes"][0]["mountPath"] = "/work/other/bin"

    with pytest.raises(RuntimeConfigurationError):
        _with_bundle_volumes(
            cfg,
            {
                "bundle_root": BUNDLE_ROOT,
                "bundle_volumes": {
                    "bin": "harbor_delivery/cve/bin",
                    "shared_images": "harbor_delivery/cve/shared-images",
                },
            },
        )


def test_bundle_volumes_tolerates_trailing_slash_on_mount_paths():
    # _validate_harbor_s3_volumes compares mountPaths as PurePosixPath, so a
    # trailing slash passes it; the override must not be stricter than that.
    cfg = _sandbox_cfg()
    cfg["volumes"][0]["mountPath"] = f"{BUNDLE_ROOT}/bin/"
    cfg["volumes"][1]["mountPath"] = f"{BUNDLE_ROOT}/shared-images/"

    _validate_harbor_s3_volumes(BUNDLE_ROOT, cfg)
    updated = _with_bundle_volumes(
        cfg,
        {
            "bundle_root": BUNDLE_ROOT,
            "bundle_volumes": {
                "bin": "harbor_delivery/cve/bin",
                "shared_images": "harbor_delivery/cve/shared-images",
            },
        },
    )

    assert [volume["subPath"] for volume in updated["volumes"]] == [
        "harbor_delivery/cve/bin",
        "harbor_delivery/cve/shared-images",
        "results",
    ]


def test_bundle_volumes_rejects_identical_subpaths():
    with pytest.raises(RuntimeConfigurationError, match="different subPaths"):
        _with_bundle_volumes(
            _sandbox_cfg(),
            {
                "bundle_root": BUNDLE_ROOT,
                "bundle_volumes": {
                    "bin": "harbor_delivery/cve",
                    "shared_images": "harbor_delivery/cve/",
                },
            },
        )


def test_resolve_harbor_volumes_applies_overrides_for_s3_bundle():
    resolved = _resolve_harbor_volumes(
        _sandbox_cfg(),
        "harbor",
        {
            "bundle_root": BUNDLE_ROOT,
            "bundle_source": {"type": "s3", "profile": "delivery-b"},
            "bundle_volumes": {
                "bin": "harbor_delivery/b/bin",
                "shared_images": "harbor_delivery/b/shared-images",
            },
        },
    )

    assert [volume["subPath"] for volume in resolved["volumes"]] == [
        "harbor_delivery/b/bin",
        "harbor_delivery/b/shared-images",
        "results",
    ]


def test_resolve_harbor_volumes_keeps_defaults_without_overrides():
    resolved = _resolve_harbor_volumes(
        _sandbox_cfg(),
        "harbor",
        {"bundle_root": BUNDLE_ROOT, "bundle_source": {"type": "s3", "profile": "a"}},
    )

    assert [volume["subPath"] for volume in resolved["volumes"]] == [
        "harbor_delivery/bin",
        "harbor_delivery/shared-images",
        "results",
    ]


@pytest.mark.parametrize(
    ("env_name", "env_params"),
    [
        # override declared but the S3 source is missing -> would silently no-op
        ("harbor", {"bundle_root": BUNDLE_ROOT, "bundle_volumes": {"bin": "a", "shared_images": "b"}}),
        # source is not S3
        (
            "harbor",
            {
                "bundle_root": BUNDLE_ROOT,
                "bundle_source": {"type": "local"},
                "bundle_volumes": {"bin": "a", "shared_images": "b"},
            },
        ),
        # a non-harbor env must not accept launcher-side volume overrides
        (
            "openclaw",
            {
                "bundle_root": BUNDLE_ROOT,
                "bundle_source": {"type": "s3", "profile": "a"},
                "bundle_volumes": {"bin": "a", "shared_images": "b"},
            },
        ),
    ],
)
def test_resolve_harbor_volumes_rejects_unapplied_overrides(env_name, env_params):
    with pytest.raises(RuntimeConfigurationError, match="bundle_volumes requires"):
        _resolve_harbor_volumes(_sandbox_cfg(), env_name, env_params)


def test_resolve_harbor_volumes_ignores_non_harbor_without_overrides():
    cfg = _sandbox_cfg()

    resolved = _resolve_harbor_volumes(cfg, "openclaw", {})

    assert resolved == cfg
    assert resolved is not cfg
