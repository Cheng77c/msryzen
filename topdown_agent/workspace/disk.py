"""Bounded workspace disk usage measurement and soft-limit events."""
from __future__ import annotations

import heapq
import logging
import os
import shutil
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from topdown_agent.agent.anomaly import DiskEvent
from topdown_agent.path_bounds import PathBoundsError, is_link_or_junction, str_within
from topdown_agent.service import bounded_walk
from topdown_agent.workspace import layout

logger = logging.getLogger(__name__)

DISK_SCAN_TIMEOUT_SECONDS = 2.0
DISK_SCAN_MAX_ENTRIES = 500_000
DISK_TOP_ITEMS = 5
VOLUME_LOW_FREE_RATIO = 0.10
VOLUME_LOW_FREE_BYTES = 20 << 30


@dataclass(frozen=True, slots=True)
class DirUsage:
    """Bounded recursive byte total and largest files for one managed directory."""

    used_bytes: int
    top: tuple[dict[str, Any], ...] = ()
    incomplete: bool = False


def _push_top(heap: list[tuple[int, str]], size: int, rel: str, limit: int) -> None:
    if limit <= 0 or size <= 0:
        return
    if len(heap) < limit:
        heapq.heappush(heap, (size, rel))
    elif size > heap[0][0]:
        heapq.heapreplace(heap, (size, rel))


def _stat_regular(full: str, seen_inodes: set[tuple[int, int]]) -> int | None:
    try:
        st = os.lstat(full)
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode):
        return 0
    inode = (st.st_dev, st.st_ino)
    if inode in seen_inodes:
        return 0
    seen_inodes.add(inode)
    return st.st_size


def _relative_dir(dirpath: str, base_abs: str) -> str:
    if dirpath == base_abs:
        return ""
    if str_within(base_abs, dirpath):
        return dirpath[len(base_abs.rstrip(os.sep)) + 1:].replace(os.sep, "/")
    return os.path.relpath(dirpath, base_abs).replace(os.sep, "/")


def _accumulate_dir(
    dirpath: str,
    files: list[str],
    base_abs: str,
    heap: list[tuple[int, str]],
    seen_inodes: set[tuple[int, int]],
    top_n: int,
) -> tuple[int, bool]:
    subtotal = 0
    incomplete = False
    rel_dir = _relative_dir(dirpath, base_abs)
    for name in files:
        size = _stat_regular(os.path.join(dirpath, name), seen_inodes)
        if size is None:
            incomplete = True
            continue
        subtotal += size
        if size > 0:
            _push_top(heap, size, f"{rel_dir}/{name}" if rel_dir else name, top_n)
    return subtotal, incomplete


def dir_usage(
    root: str | Path,
    *,
    timeout_seconds: float = DISK_SCAN_TIMEOUT_SECONDS,
    max_entries: int = DISK_SCAN_MAX_ENTRIES,
    top_n: int = DISK_TOP_ITEMS,
) -> DirUsage:
    """Measure directory byte usage using ``bounded_walk`` within a fixed time budget."""
    base = Path(root)
    if not os.path.lexists(base) or is_link_or_junction(base) or not base.is_dir():
        return DirUsage(0)
    base_abs = os.path.abspath(base).rstrip(os.sep)
    limits = bounded_walk.WalkLimits(
        max_entries=max_entries, max_depth=32, max_seconds=timeout_seconds, max_results=max_entries,
    )
    total = 0
    incomplete = False
    heap: list[tuple[int, str]] = []
    seen_inodes: set[tuple[int, int]] = set()
    try:
        for dirpath, _dirs, files in bounded_walk.walk(
            base, topdown=True, followlinks=False, limits=limits, isolated=False,
        ):
            sub, sub_inc = _accumulate_dir(dirpath, files, base_abs, heap, seen_inodes, top_n)
            total += sub
            incomplete = incomplete or sub_inc
    except (bounded_walk.TraversalIncomplete, OSError):
        incomplete = True
    top = tuple({"path": rel, "bytes": size} for size, rel in sorted(heap, key=lambda x: (-x[0], x[1])))
    return DirUsage(used_bytes=total, top=top, incomplete=incomplete)


def volume_usage(path: str | Path) -> tuple[int, int, int] | None:
    """Return ``(total, used, free)`` bytes for the filesystem holding *path*."""
    probe = Path(path)
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    if not probe.exists():
        return None
    try:
        usage = shutil.disk_usage(probe)
    except OSError:
        return None
    return usage.total, usage.used, usage.free


def _check_managed_dir(
    target: Path,
    *,
    kind: str,
    scope: str,
    limit: int | None,
    suggestion: str,
    timeout_seconds: float,
) -> DiskEvent | None:
    if limit is None:
        return None
    usage = dir_usage(target, timeout_seconds=timeout_seconds)
    if usage.incomplete:
        logger.warning("Disk usage scan incomplete for %s (%d bytes counted)", scope, usage.used_bytes)
    if usage.used_bytes <= limit:
        return None
    return DiskEvent(
        kind=kind,
        scope=scope,
        used_bytes=usage.used_bytes,
        limit_bytes=limit,
        top=usage.top,
        incomplete=usage.incomplete,
        suggested_actions=(suggestion,),
    )


def measure_workspace_disk(
    workspace_root: str | Path,
    thread_id: str,
    *,
    timeout_seconds: float = DISK_SCAN_TIMEOUT_SECONDS,
    volume_free_ratio: float = VOLUME_LOW_FREE_RATIO,
    volume_free_bytes: int = VOLUME_LOW_FREE_BYTES,
) -> tuple[DiskEvent, ...]:
    """Measure per-thread managed directories and workspace volume free space."""
    ws = Path(workspace_root)
    events: list[DiskEvent] = []
    specs = (
        (
            "scratch",
            layout.scratch_dir,
            "disk_scratch_over",
            f"{layout.SCRATCH_DIR}/{thread_id}",
            "Remove temporary files under /tmp in this session or delete unused conversations.",
        ),
        (
            "state/threads",
            layout.thread_state_dir,
            "disk_state_over",
            f"{layout.THREADS_DIR}/{thread_id}",
            "Delete unused conversations to clear persisted thread state and tool-result archives.",
        ),
    )
    for rel, path_fn, kind, scope, suggestion in specs:
        try:
            target = path_fn(ws, thread_id)
        except PathBoundsError:
            continue
        ev = _check_managed_dir(
            target,
            kind=kind,
            scope=scope,
            limit=layout.soft_limit_bytes(rel),
            suggestion=suggestion,
            timeout_seconds=timeout_seconds,
        )
        if ev is not None:
            events.append(ev)
    vol = volume_usage(ws)
    if vol is not None:
        total, used, free = vol
        threshold = max(int(total * volume_free_ratio), volume_free_bytes)
        if total > 0 and free < threshold:
            events.append(
                DiskEvent(
                    kind="disk_volume_low",
                    scope="volume",
                    used_bytes=used,
                    limit_bytes=threshold,
                    free_bytes=free,
                    total_bytes=total,
                    suggested_actions=("Free disk space on the workspace volume or delete unused conversations.",),
                )
            )
    return tuple(events)
