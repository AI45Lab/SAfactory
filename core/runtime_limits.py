"""Raise the process soft RLIMIT_NOFILE at Launcher and Gateway startup.

Hundreds of concurrent sessions exhaust the default soft limit of 1024 with
``[Errno 24] Too many open files``. The target defaults to 65536 and can be
overridden with ``SAFACTORY_NOFILE_SOFT_LIMIT``; ``0`` or ``off`` disables the
adjustment. The target is capped at the process hard limit.
"""
from __future__ import annotations

import logging
import os
import resource

NOFILE_SOFT_LIMIT_ENV = "SAFACTORY_NOFILE_SOFT_LIMIT"
DEFAULT_SOFT_LIMIT = 65536
# Upper bound used when the hard limit is unlimited (fs.nr_open default).
UNLIMITED_HARD_TARGET = 1048576
DISABLED_VALUES = frozenset({"0", "off", "false"})


def raise_nofile_soft_limit(log: logging.Logger | None = None) -> None:
    log = log or logging.getLogger(__name__)
    raw = os.environ.get(NOFILE_SOFT_LIMIT_ENV, "").strip().lower()
    if raw in DISABLED_VALUES:
        return
    try:
        target = int(raw) if raw else DEFAULT_SOFT_LIMIT
    except ValueError:
        target = 0
    if target <= 0:
        log.warning("Invalid %s=%r; using %s", NOFILE_SOFT_LIMIT_ENV, raw, DEFAULT_SOFT_LIMIT)
        target = DEFAULT_SOFT_LIMIT

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    hard_target = UNLIMITED_HARD_TARGET if hard == resource.RLIM_INFINITY else hard
    target = min(target, hard_target)
    if soft < target:
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
        except (OSError, ValueError) as exc:
            log.warning("Max open files: failed to raise soft limit: %s", exc)
    soft_after, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    log.info("Max open files: soft=%s->%s hard=%s", soft, soft_after, hard)
