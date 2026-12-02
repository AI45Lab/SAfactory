#!/usr/bin/env python3
"""Download one authorized Harbor input bundle without object-store credentials.

This standalone script runs from the Sandbox image using the standard library.
Signed plans are secrets.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import re
import shutil
import signal
import sys
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any, Callable


MAX_PLAN_BYTES = 8 * 1024 * 1024
MAX_LOCK_BYTES = 1024 * 1024
MAX_PAYLOAD_MEMBERS = 100_000
BLOCK_SIZE = 1024 * 1024


class InputBundleError(RuntimeError):
    """A deliberately non-sensitive failure suitable for a runner result."""


def _segment(value: str) -> str:
    if (not isinstance(value, str) or not value or value in {"bin", "shared-images"}
            or value != value.strip() or value.startswith(("-", ".")) or any(c in value for c in "/\\:")
            or any(ord(c) < 32 or ord(c) == 127 for c in value)):
        raise InputBundleError("invalid task identity")
    return value


def resolve_archive_path(task_id: str, archive: str) -> str:
    """Resolve task-relative archives, including ../shared-images, safely."""
    task_id = _segment(task_id)
    if (not isinstance(archive, str) or not archive or archive.startswith("/")
            or "\\" in archive or ":" in archive
            or any(ord(c) < 32 or ord(c) == 127 for c in archive)):
        raise InputBundleError("invalid archive path")
    parts = [task_id]
    for part in archive.split("/"):
        if part in {"", "."}:
            continue
        if part == "..":
            if not parts:
                raise InputBundleError("archive escapes bundle")
            parts.pop()
        else:
            parts.append(part)
    if len(parts) < 2 or parts[0] not in {task_id, "shared-images"}:
        raise InputBundleError("archive is outside task dependencies")
    return "/".join(parts)


def parse_image_lock(body: bytes, task_id: str) -> list[dict[str, Any]]:
    _segment(task_id)
    try:
        lock = json.loads(body)
    except (ValueError, UnicodeError, TypeError):
        raise InputBundleError("invalid image lock JSON") from None
    if not isinstance(lock, dict) or lock.get("task") != task_id:
        raise InputBundleError("image lock task does not match selected task")
    rows = lock.get("images")
    if not isinstance(rows, list) or not rows:
        raise InputBundleError("image lock must contain images")
    result = []
    refs: dict[str, str] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise InputBundleError("invalid image lock entry")
        ref = row.get("ref")
        if (not isinstance(ref, str) or not ref or ref.startswith("-")
                or any(c.isspace() or ord(c) < 32 for c in ref)):
            raise InputBundleError("invalid image reference")
        relative = resolve_archive_path(task_id, row.get("archive"))
        if ref in refs and refs[ref] != relative:
            raise InputBundleError("conflicting image reference archives")
        refs[ref] = relative
        result.append(dict(row))
    return result


def _digest(value: Any) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", value):
        raise InputBundleError("invalid SHA-256 value")
    return value.lower()


def _expires(value: Any) -> float:
    try:
        if isinstance(value, (float, int)) and not isinstance(value, bool):
            result = float(value)
        elif isinstance(value, str):
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                raise ValueError
            result = parsed.timestamp()
        else:
            raise ValueError
        if not math.isfinite(result):
            raise ValueError
        return result
    except (ValueError, OverflowError):
        raise InputBundleError("invalid download plan expiry") from None


def _origin(url: Any, *, allow_http: bool) -> tuple[str, str, int]:
    try:
        parts = urllib.parse.urlsplit(url)
        if (parts.scheme not in ({"https", "http"} if allow_http else {"https"})
                or not parts.hostname or parts.username is not None
                or parts.password is not None or parts.fragment
                or "\\" in url or parts.port == 0 or any(c.isspace() for c in parts.hostname)
                or any(ord(c) < 32 or ord(c) == 127 for c in url)):
            raise ValueError
        return parts.scheme, parts.hostname, parts.port or (443 if parts.scheme == "https" else 80)
    except (ValueError, TypeError, AttributeError):
        raise InputBundleError("invalid or disallowed download origin") from None


def _relative(value: Any, task_id: str) -> str:
    if (not isinstance(value, str) or not value or "\\" in value or ":" in value
            or value.startswith("/") or any(ord(c) < 32 or ord(c) == 127 for c in value)
            or any(p in {"", ".", ".."} for p in value.split("/"))):
        raise InputBundleError("invalid download destination")
    if value != f"{task_id}/payload.tar" and not value.startswith(f"{task_id}/images/"):
        raise InputBundleError("download destination is outside task dependencies")
    return value


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise InputBundleError("object download redirect refused")


def _extract_payload(payload: Path, task_dir: Path, check_budget: Callable[[], float]) -> None:
    free_bytes = shutil.disk_usage(task_dir).free
    members: set[PurePosixPath] = set()
    links: list[tuple[tarfile.TarInfo, Path]] = []
    try:
        with tarfile.open(payload, "r:*") as archive:
            for index, entry in enumerate(archive, start=1):
                check_budget()
                relative = PurePosixPath(entry.name)
                if (index > MAX_PAYLOAD_MEMBERS or relative.is_absolute() or ".." in relative.parts
                        or any(c in entry.name for c in "\\:")
                        or any(ord(c) < 32 or ord(c) == 127 for c in entry.name)):
                    raise InputBundleError("unsafe task payload member")
                if not relative.parts and entry.isdir():
                    continue
                if (not relative.parts or relative in members
                        or (relative.parts[0] == "images" and not entry.isdir())):
                    raise InputBundleError("conflicting task payload member")
                members.add(relative)
                destination = task_dir / relative
                if entry.isdir():
                    destination.mkdir(parents=True, exist_ok=True, mode=0o770)
                elif entry.isreg():
                    free_bytes -= entry.size
                    if entry.size < 0 or free_bytes < 0:
                        raise InputBundleError("task payload exceeds available local space")
                    destination.parent.mkdir(parents=True, exist_ok=True, mode=0o770)
                    source = archive.extractfile(entry)
                    assert source is not None
                    with source, destination.open("xb") as target:
                        while chunk := source.read(BLOCK_SIZE):
                            check_budget()
                            target.write(chunk)
                    destination.chmod(0o770 if entry.mode & 0o111 else 0o660)
                elif entry.issym() or entry.islnk():
                    destination.parent.mkdir(parents=True, exist_ok=True, mode=0o770)
                    links.append((entry, destination))
                else:
                    raise InputBundleError("unsupported task payload member")

        # Create links last so an archive member can never write through one.
        for entry, destination in links:
            check_budget()
            base = destination.parent if entry.issym() else task_dir
            link = PurePosixPath(entry.linkname)
            if (not entry.linkname or link.is_absolute() or any(c in entry.linkname for c in "\\:")
                    or any(ord(c) < 32 or ord(c) == 127 for c in entry.linkname)
                    or not (base / link).resolve().is_relative_to(task_dir)):
                raise InputBundleError("task payload link escapes task directory")
            if entry.issym():
                destination.symlink_to(entry.linkname)
            else:
                source = (base / link).resolve(strict=True)
                if not source.is_file():
                    raise InputBundleError("invalid task payload hard link")
                destination.hardlink_to(source)
        for _, destination in links:
            if not destination.resolve(strict=True).is_relative_to(task_dir):
                raise InputBundleError("task payload link escapes task directory")
    except InputBundleError:
        raise
    except (tarfile.TarError, EOFError, OSError, ValueError, RuntimeError):
        raise InputBundleError("invalid or unreadable task payload") from None


def download_bundle(
    plan_path: Path, *, plan_sha256: str, session_id: str, attempt_id: str,
    task_id: str, bundle_root: Path, timeout_s: float = 900,
    concurrency: int = 4, allow_http: bool = False,
    profile_subdir: str = "harbor-runtime-profile",
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Validate, download into a private staging tree, then atomically publish.

    HTTP requires explicit opt-in via ``allow_http``. The plan file is removed
    on every exit, including validation errors.
    """
    plan_path = Path(plan_path)
    started = time.monotonic()
    cancelled = cancel_event or threading.Event()
    staging: Path | None = None
    try:
        if not math.isfinite(timeout_s) or timeout_s <= 0 or not 1 <= concurrency <= 32:
            raise InputBundleError("invalid download limits")
        if plan_path.is_symlink() or not plan_path.is_file():
            raise InputBundleError("invalid download plan file")
        with plan_path.open("rb") as stream:
            body = stream.read(MAX_PLAN_BYTES + 1)
        if len(body) > MAX_PLAN_BYTES:
            raise InputBundleError("invalid download plan file")
        if hashlib.sha256(body).hexdigest() != _digest(plan_sha256):
            raise InputBundleError("download plan digest mismatch")
        try:
            plan = json.loads(body)
        except (ValueError, UnicodeError):
            raise InputBundleError("invalid download plan JSON") from None
        if not isinstance(plan, dict) or type(plan.get("schema")) is not int or plan["schema"] != 2:
            raise InputBundleError("unsupported download plan schema")
        _segment(task_id)
        _segment(profile_subdir)
        if plan.get("profile_subdir") != profile_subdir:
            raise InputBundleError("download plan profile does not match selected profile")
        for name, expected in (("session_id", session_id), ("attempt_id", attempt_id), ("task_id", task_id)):
            if not isinstance(expected, str) or not expected or plan.get(name) != expected:
                raise InputBundleError("download plan identity mismatch")
        expiry = _expires(plan.get("expires_at"))
        deadline = started + timeout_s
        origin = _origin(plan.get("endpoint_url"), allow_http=allow_http)
        files = plan.get("files")
        if not isinstance(files, list) or not files:
            raise InputBundleError("empty download plan")
        objects: dict[str, dict[str, Any]] = {}
        payload_relative = task_id + "/payload.tar"
        for item in files:
            if not isinstance(item, dict):
                raise InputBundleError("invalid download object")
            relative = _relative(item.get("relative_path"), task_id)
            if relative in objects:
                raise InputBundleError("duplicate download destination")
            objects[relative] = item
            if not isinstance(item.get("key"), str) or not item["key"]:
                raise InputBundleError("invalid object identity")
            if type(item.get("size")) is not int or item["size"] < 0:
                raise InputBundleError("invalid object length")
            if _origin(item.get("url"), allow_http=allow_http) != origin:
                raise InputBundleError("download origin does not match endpoint")
            headers = item.get("headers", {})
            if not isinstance(headers, dict) or any(
                not isinstance(k, str) or k.lower() not in {"if-match", "x-amz-checksum-mode"}
                or not isinstance(v, str) or any(ord(c) < 32 or ord(c) == 127 for c in v)
                for k, v in headers.items()
            ):
                raise InputBundleError("invalid signed request headers")
            etag, version = item.get("etag"), item.get("version_id")
            if etag is not None and (not isinstance(etag, str) or not etag
                                    or any(ord(c) < 32 or ord(c) == 127 for c in etag)):
                raise InputBundleError("invalid object ETag")
            if version is not None and (not isinstance(version, str) or not version
                                       or any(ord(c) < 32 or ord(c) == 127 for c in version)):
                raise InputBundleError("invalid object version")
            if version in {None, "null"} and (
                not etag or not re.fullmatch(r'"[^"\\\x00-\x20\x7f]+"', etag)
                or {k.lower(): v for k, v in headers.items()}.get("if-match") != etag
            ):
                raise InputBundleError("object is not bound to a version or conditional GET")
            if item.get("sha256") is not None:
                item["sha256"] = _digest(item["sha256"])
        if payload_relative not in objects:
            raise InputBundleError("download plan omits task payload")
        if any(str(parent) in objects for p in objects for parent in PurePosixPath(p).parents):
            raise InputBundleError("conflicting download destinations")

        def check_budget() -> float:
            remaining = min(deadline - time.monotonic(), expiry - time.time())
            if cancelled.is_set():
                raise InputBundleError("input download cancelled")
            if remaining <= 0:
                raise InputBundleError("input download deadline or authorization expired")
            return remaining

        check_budget()
        root = Path(bundle_root)
        if (not root.is_absolute() or root == root.parent or ".." in root.parts
                or any(parent.is_symlink() for parent in (*root.parents, root)) or not root.is_dir()):
            raise InputBundleError("bundle destination must be an existing absolute directory without symbolic links")
        destination = root / task_id
        if destination.exists() or destination.is_symlink():
            raise InputBundleError("task bundle destination already exists")
        shared_root = root / "shared-images"
        bin_root = root / "bin"
        loader = bin_root / "load_image.py"
        if (shared_root.is_symlink() or not shared_root.is_dir() or bin_root.is_symlink()
                or not loader.resolve().is_relative_to(bin_root) or not loader.is_file()):
            raise InputBundleError("shared Harbor inputs are missing or invalid")
        try:
            with loader.open("rb"), os.scandir(shared_root):
                pass
        except OSError:
            raise InputBundleError("shared Harbor inputs are unreadable") from None
        staging = Path(tempfile.mkdtemp(prefix=".harbor-input-", dir=root))
        if staging.stat().st_gid != os.getegid():
            os.chown(staging, -1, os.getegid())
        task_dir = staging / task_id
        task_dir.mkdir(mode=0o700)

        def fetch(item: dict[str, Any], target: Path) -> int:
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, partial_name = tempfile.mkstemp(prefix=".download-", suffix=".part", dir=target.parent)
            os.close(fd)
            partial = Path(partial_name)
            digest = hashlib.sha256()
            size = 0
            try:
                # Proxy URLs may themselves be credentials. Do not inherit them.
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
                request = urllib.request.Request(item["url"], headers=item.get("headers") or {})
                with opener.open(request, timeout=min(check_budget(), 5.0)) as response:
                    if response.status != 200:
                        raise InputBundleError("object download returned unexpected status")
                    if item.get("etag") and response.headers.get("ETag") != item["etag"]:
                        raise InputBundleError("downloaded object ETag mismatch")
                    if item.get("version_id") not in {None, "null"} and response.headers.get("x-amz-version-id") != item["version_id"]:
                        raise InputBundleError("downloaded object version mismatch")
                    with partial.open("wb") as output:
                        while True:
                            check_budget()
                            chunk = response.read1(BLOCK_SIZE)
                            if not chunk:
                                break
                            size += len(chunk)
                            if size > item["size"]:
                                raise InputBundleError("downloaded object length mismatch")
                            digest.update(chunk)
                            output.write(chunk)
                        output.flush()
                        os.fsync(output.fileno())
                if size != item["size"]:
                    raise InputBundleError("downloaded object length mismatch")
                if item.get("sha256") and digest.hexdigest() != item["sha256"]:
                    raise InputBundleError("downloaded object SHA-256 mismatch")
                check_budget()
                partial.chmod(0o660)
                partial.replace(target)
                return size
            except InputBundleError:
                raise
            except urllib.error.HTTPError as error:
                message = {401: "object download authorization denied",
                           403: "object download authorization denied",
                           404: "input object is missing",
                           412: "input object snapshot changed"}.get(
                               error.code, "object download HTTP failure")
                raise InputBundleError(message) from None
            except Exception:
                raise InputBundleError("object download failed") from None

        payload = staging / "payload.tar"
        total = fetch(objects[payload_relative], payload)
        _extract_payload(payload, task_dir, check_budget)
        payload.unlink()

        lock = task_dir / "image-lock.json"
        if not lock.is_file():
            raise InputBundleError("task payload omits the image lock")
        with lock.open("rb") as stream:
            lock_body = stream.read(MAX_LOCK_BYTES + 1)
        if len(lock_body) > MAX_LOCK_BYTES:
            raise InputBundleError("invalid image lock size")
        lock_sha = hashlib.sha256(lock_body).hexdigest()
        if plan.get("lock_sha256") is not None and lock_sha != _digest(plan["lock_sha256"]):
            raise InputBundleError("image lock digest mismatch")
        locked: dict[str, str | None] = {}
        for row in parse_image_lock(lock_body, task_id):
            relative = resolve_archive_path(task_id, row["archive"])
            digest = _digest(row["sha256"]) if row.get("sha256") is not None else None
            if digest and locked.get(relative) not in {None, digest}:
                raise InputBundleError("conflicting locked image archive digest")
            locked[relative] = digest or locked.get(relative)

        profile = task_dir / profile_subdir
        if (not all((profile / name).is_file() for name in ("task.toml", "instruction.md", "tests/test.sh"))
                or not (profile / "environment").is_dir()):
            raise InputBundleError("task payload omits required Harbor profile files")
        selected = []
        for relative, digest in locked.items():
            check_budget()
            if relative.startswith("shared-images/"):
                archive = root / relative
                if not archive.resolve().is_relative_to(shared_root) or not archive.is_file():
                    raise InputBundleError("locked shared image archive is missing or invalid")
                try:
                    with archive.open("rb") as stream:
                        if digest:
                            checksum = hashlib.sha256()
                            while chunk := stream.read(BLOCK_SIZE):
                                check_budget()
                                checksum.update(chunk)
                            if checksum.hexdigest() != digest:
                                raise InputBundleError("locked shared image archive SHA-256 mismatch")
                except OSError:
                    raise InputBundleError("locked shared image archive is unreadable") from None
                continue
            item = objects.get(relative)
            if item is None or not relative.startswith(f"{task_id}/images/"):
                raise InputBundleError("download plan omits a locked image archive")
            if digest and item.get("sha256") not in {None, digest}:
                raise InputBundleError("locked image archive digest conflict")
            selected.append({**item, "sha256": digest or item.get("sha256")})

        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [pool.submit(fetch, item, staging / item["relative_path"]) for item in selected]
            try:
                total += sum(f.result() for f in concurrent.futures.as_completed(futures))
            except BaseException:
                cancelled.set()
                for future in futures:
                    future.cancel()
                raise
        for directory, _, _ in os.walk(task_dir, followlinks=False):
            Path(directory).chmod(0o770)
        check_budget()
        if destination.exists() or destination.is_symlink():
            raise InputBundleError("task bundle destination already exists")
        task_dir.rename(destination)
        return {"session_id": session_id, "attempt_id": attempt_id, "task_id": task_id,
                "bundle_root": str(root), "lock_sha256": lock_sha,
                "file_count": 1 + len(selected), "bytes": total,
                "elapsed_s": round(time.monotonic() - started, 3)}
    except InputBundleError:
        raise
    except Exception:
        raise InputBundleError("input bundle preparation failed") from None
    finally:
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)
        try:
            plan_path.unlink(missing_ok=True)
        except OSError:
            pass


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--attempt-id", required=True)
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--profile-subdir", default="harbor-runtime-profile")
    parser.add_argument("--bundle-root", type=Path, required=True)
    parser.add_argument("--timeout-s", type=float, default=900)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--allow-http", action="store_true", help="Allow an HTTP S3 endpoint")
    args = parser.parse_args()
    cancelled = threading.Event()
    def stop(_signum, _frame):
        cancelled.set()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        receipt = download_bundle(args.plan, plan_sha256=args.plan_sha256,
            session_id=args.session_id, attempt_id=args.attempt_id, task_id=args.task_id,
            bundle_root=args.bundle_root, timeout_s=args.timeout_s,
            concurrency=args.concurrency, allow_http=args.allow_http, cancel_event=cancelled,
            profile_subdir=args.profile_subdir)
        print(json.dumps(receipt, sort_keys=True), flush=True)
        return 0
    except InputBundleError as error:
        print(str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
