#!/usr/bin/env python3
"""Advisory PR checker for SAfactory bilingual docs sync and Code -> Doc impact."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Iterable, Sequence


@dataclass(frozen=True)
class ImpactRule:
    label: str
    prefixes: tuple[str, ...]
    exact_paths: tuple[str, ...]
    expected_docs: tuple[str, ...]


IMPACT_RULES: tuple[ImpactRule, ...] = (
    ImpactRule(
        label="CLI flags (args.py)",
        prefixes=(),
        exact_paths=("args.py",),
        expected_docs=(
            "docs/reference/configuration_CN.md",
            "docs/reference/configuration.md",
        ),
    ),
    ImpactRule(
        label="Gateway (gateway/*, Dockerfile.gateway)",
        prefixes=("gateway/",),
        exact_paths=("Dockerfile.gateway",),
        expected_docs=(
            "docs/reference/gateway_CN.md",
            "docs/reference/gateway.md",
            "docs/reference/configuration_CN.md",
            "docs/reference/configuration.md",
        ),
    ),
    ImpactRule(
        label="Data Manager (core/data_manager/*)",
        prefixes=("core/data_manager/",),
        exact_paths=(),
        expected_docs=(
            "docs/guides/data-manager_CN.md",
            "docs/guides/data-manager.md",
            "docs/guides/S3+LanceDB-storage_CN.md",
            "docs/guides/S3+LanceDB-storage.md",
        ),
    ),
    ImpactRule(
        label="Sandbox runtime (clusters/sandbox*)",
        prefixes=("clusters/sandbox",),
        exact_paths=(),
        expected_docs=(
            "docs/internal/sandbox-mode_CN.md",
            "docs/internal/sandbox-mode.md",
            "docs/reference/configuration_CN.md",
            "docs/reference/configuration.md",
        ),
    ),
    ImpactRule(
        label="RJob runtime (clusters/rjob*)",
        prefixes=("clusters/rjob",),
        exact_paths=(),
        expected_docs=(
            "docs/internal/rjob-mode_CN.md",
            "docs/internal/rjob-mode.md",
            "docs/reference/configuration_CN.md",
            "docs/reference/configuration.md",
        ),
    ),
    ImpactRule(
        label="Cluster runtimes (clusters/*)",
        prefixes=("clusters/",),
        exact_paths=(),
        expected_docs=(
            "docs/internal/rjob-mode_CN.md",
            "docs/internal/rjob-mode.md",
            "docs/internal/sandbox-mode_CN.md",
            "docs/internal/sandbox-mode.md",
            "docs/reference/configuration_CN.md",
            "docs/reference/configuration.md",
        ),
    ),
    ImpactRule(
        label="Evaluator (evaluator/*, manager/simulation_worker.py)",
        prefixes=("evaluator/",),
        exact_paths=("manager/simulation_worker.py",),
        expected_docs=(
            "docs/guides/evaluation_CN.md",
            "docs/guides/evaluation.md",
        ),
    ),
    ImpactRule(
        label="Environments (env/*)",
        prefixes=("env/",),
        exact_paths=(),
        expected_docs=(
            "docs/reference/environments_CN.md",
            "docs/reference/environments.md",
            "docs/guides/custom-environment_CN.md",
            "docs/guides/custom-environment.md",
        ),
    ),
    ImpactRule(
        label="RL Training (rl/*)",
        prefixes=("rl/",),
        exact_paths=(),
        expected_docs=(
            "docs/guides/rl-training_CN.md",
            "docs/guides/rl-training.md",
        ),
    ),
)

SYNC_EXCLUDED_PATHS: frozenset[str] = frozenset(
    {
        "docs/AGENTS.md",
        "docs/index.md",
        "docs/en/index.md",
    }
)

SYNC_EXCLUDED_PREFIXES: tuple[str, ...] = (
    "docs/archive/",
    "docs/.vitepress/",
)


def normalize_path(path_value: str) -> str:
    return path_value.strip().replace("\\", "/").lstrip("./")


def run_git_diff(base_ref: str, head_ref: str) -> list[str]:
    command = ["git", "diff", "--name-only", f"{base_ref}...{head_ref}"]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        fallback_command = ["git", "diff", "--name-only", base_ref, head_ref]
        completed = subprocess.run(
            fallback_command, capture_output=True, text=True, check=False
        )
    if completed.returncode != 0:
        raise RuntimeError(
            f"Failed to compute git diff between {base_ref} and {head_ref}: "
            f"{completed.stderr.strip()}"
        )
    return [normalize_path(line) for line in completed.stdout.splitlines() if line.strip()]


def detect_default_base() -> str:
    for candidate in ("origin/v2", "v2", "HEAD~1"):
        probe = subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", candidate],
            capture_output=True,
            text=True,
            check=False,
        )
        if probe.returncode == 0:
            return candidate
    return "HEAD"


def collect_changed_files(args: argparse.Namespace) -> list[str]:
    if args.files:
        return [normalize_path(item) for item in args.files if item.strip()]

    base_ref = args.base or detect_default_base()
    head_ref = args.head or "HEAD"
    changed = set(run_git_diff(base_ref, head_ref))

    if not args.base and not args.head:
        status_proc = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=False,
        )
        if status_proc.returncode == 0:
            for raw_line in status_proc.stdout.splitlines():
                if len(raw_line) < 4:
                    continue
                entry = raw_line[3:]
                if " -> " in entry:
                    entry = entry.split(" -> ", 1)[1]
                changed.add(normalize_path(entry))

    return sorted(changed)


def paired_doc_path(doc_path: str) -> str | None:
    if not doc_path.startswith("docs/") or not doc_path.endswith(".md"):
        return None
    if doc_path in SYNC_EXCLUDED_PATHS:
        return None
    if any(doc_path.startswith(prefix) for prefix in SYNC_EXCLUDED_PREFIXES):
        return None

    posix = PurePosixPath(doc_path)
    stem = posix.stem
    if stem.endswith("_CN"):
        paired_name = f"{stem[:-3]}.md"
    else:
        paired_name = f"{stem}_CN.md"
    return str(posix.with_name(paired_name))


def check_bilingual_sync(changed_files: Sequence[str]) -> list[str]:
    changed_set = set(changed_files)
    warnings: list[str] = []
    seen_pairs: set[tuple[str, str]] = set()

    for path in changed_files:
        counterpart = paired_doc_path(path)
        if counterpart is None:
            continue
        if counterpart in changed_set:
            continue
        pair_key = tuple(sorted((path, counterpart)))
        if pair_key in seen_pairs:
            continue
        seen_pairs.add(pair_key)
        warnings.append(
            f"CN/EN sync: `{path}` changed without updating paired doc `{counterpart}`."
        )

    return warnings


def matches_rule(path: str, rule: ImpactRule) -> bool:
    if path in rule.exact_paths:
        return True
    return any(path.startswith(prefix) for prefix in rule.prefixes)


def check_code_doc_impact(changed_files: Sequence[str]) -> list[str]:
    changed_set = set(changed_files)
    warnings: list[str] = []
    matched_specific_cluster = False

    for rule in IMPACT_RULES:
        if rule.label == "Cluster runtimes (clusters/*)" and matched_specific_cluster:
            matched_paths = [
                path
                for path in changed_files
                if matches_rule(path, rule)
                and not path.startswith("clusters/sandbox")
                and not path.startswith("clusters/rjob")
            ]
        else:
            matched_paths = [path for path in changed_files if matches_rule(path, rule)]

        if not matched_paths:
            continue

        if rule.label in (
            "Sandbox runtime (clusters/sandbox*)",
            "RJob runtime (clusters/rjob*)",
        ):
            matched_specific_cluster = True

        if any(doc_path in changed_set for doc_path in rule.expected_docs):
            continue

        sample_files = ", ".join(f"`{item}`" for item in matched_paths[:3])
        if len(matched_paths) > 3:
            sample_files += f" (+{len(matched_paths) - 3} more)"
        doc_list = ", ".join(f"`{item}`" for item in rule.expected_docs)
        warnings.append(
            f"Code -> Doc impact [{rule.label}]: changed {sample_files} "
            f"without updating {doc_list}."
        )

    return warnings


def emit_warnings(warnings: Iterable[str], github_annotations: bool) -> None:
    for message in warnings:
        if github_annotations:
            print(f"::warning title=Docs Check::{message}")
        else:
            print(f"[WARN] {message}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check SAfactory PRs for CN/EN doc sync and Code -> Doc impact."
    )
    parser.add_argument("--base", help="Base git ref or commit SHA.")
    parser.add_argument("--head", help="Head git ref or commit SHA.")
    parser.add_argument(
        "--files",
        nargs="*",
        help="Explicit list of changed repo-relative paths (skips git diff).",
    )
    parser.add_argument(
        "--strict-sync",
        action="store_true",
        help="Exit non-zero if CN/EN doc sync warnings are found.",
    )
    parser.add_argument(
        "--strict-impact",
        action="store_true",
        help="Exit non-zero if Code -> Doc impact warnings are found.",
    )
    parser.add_argument(
        "--github-annotations",
        action="store_true",
        default=os.environ.get("GITHUB_ACTIONS", "").lower() == "true",
        help="Emit GitHub Actions ::warning:: annotations.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    changed_files = collect_changed_files(args)

    if not changed_files:
        print("Docs check: no changed files detected.")
        return 0

    sync_warnings = check_bilingual_sync(changed_files)
    impact_warnings = check_code_doc_impact(changed_files)

    if not sync_warnings and not impact_warnings:
        print(f"Docs check passed cleanly ({len(changed_files)} changed files checked).")
        return 0

    emit_warnings(sync_warnings, args.github_annotations)
    emit_warnings(impact_warnings, args.github_annotations)

    should_fail = (args.strict_sync and bool(sync_warnings)) or (
        args.strict_impact and bool(impact_warnings)
    )
    return 1 if should_fail else 0


if __name__ == "__main__":
    sys.exit(main())
