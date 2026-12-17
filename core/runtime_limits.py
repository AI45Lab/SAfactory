"""Process resource limits applied at Launcher and Gateway startup.

Both processes open one file descriptor per concurrent session socket plus the
files of the Lance tables they read. With hundreds of concurrent sessions the
default soft ``RLIMIT_NOFILE`` of 1024 is exhausted and every new socket or
table read fails with ``[Errno 24] Too many open files``. A process may raise
its own soft limit up to the hard limit without privileges, so it is done here
instead of relying on each launch script to run ``ulimit`` first.

The target is capped at ``MAX_SOFT_LIMIT``: raising it all the way to an
unlimited hard limit (often 1048576) would hide fd leaks until the process
exhausts the host-wide fd table instead of failing early at the limit.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass

try:
    import resource
except ImportError:  # pragma: no cover - non-POSIX platforms
    resource = None  # type: ignore[assignment]

# Upper bound used when the hard limit is unlimited: Linux rejects an infinite
# soft NOFILE, and 1048576 is the default fs.nr_open.
UNLIMITED_HARD_TARGET = 1048576
# Cap on the soft limit we raise to, even when the hard limit is higher.
MAX_SOFT_LIMIT = 65536
# Below this soft limit a pool of several hundred sessions is likely to run out.
LOW_SOFT_LIMIT_WARNING = 65536


@dataclass(frozen=True)
class NofileLimits:
    soft_before: int
    soft_after: int
    hard: int
    raised: bool
    error: str | None = None


def _open_fd_count() -> int | None:
    try:
        return len(os.listdir("/proc/self/fd"))
    except OSError:
        return None


def raise_nofile_soft_limit(logger: logging.Logger | None = None) -> NofileLimits | None:
    """Raise the soft ``RLIMIT_NOFILE`` toward the hard limit, capped at
    ``MAX_SOFT_LIMIT``, and log the result.

    Never raises: a failure is logged as a warning and the process continues
    with its current limit. Returns ``None`` where ``resource`` is unavailable.
    """
    log = logger or logging.getLogger(__name__)
    if resource is None:
        log.warning("RLIMIT_NOFILE not adjusted: resource module unavailable")
        return None

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    hard_target = UNLIMITED_HARD_TARGET if hard == resource.RLIM_INFINITY else hard
    target = min(hard_target, MAX_SOFT_LIMIT)
    error: str | None = None
    if soft == resource.RLIM_INFINITY or soft >= target:
        soft_after = soft
    else:
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
        except (OSError, ValueError) as exc:
            error = str(exc)
        soft_after, _ = resource.getrlimit(resource.RLIMIT_NOFILE)

    limits = NofileLimits(
        soft_before=soft,
        soft_after=soft_after,
        hard=hard,
        raised=soft_after > soft,
        error=error,
    )
    if error is not None:
        log.warning(
            "Max open files: failed to raise soft limit: soft=%s hard=%s target=%s error=%s",
            soft,
            hard,
            target,
            error,
        )
    log.info(
        "Max open files: soft=%s->%s hard=%s open_fds=%s",
        soft,
        soft_after,
        hard,
        _open_fd_count(),
    )
    if soft_after != resource.RLIM_INFINITY and soft_after < LOW_SOFT_LIMIT_WARNING:
        log.warning(
            "Max open files: soft limit %s is below %s; raise the hard limit on this "
            "host (ulimit -Hn / container ulimits) before running large pools",
            soft_after,
            LOW_SOFT_LIMIT_WARNING,
        )
    return limits
