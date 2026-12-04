"""Read-only bounded local directory scanner for known restricted tools."""
from __future__ import annotations

import fnmatch
import logging
import os
import stat
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from topdown_agent.launcher.manifest import ReleaseManifest, RestrictedToolSpec, sha256_file
from topdown_agent.launcher.paths import LauncherError
from topdown_agent.service import tool_discovery

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ScannedToolCandidate:
    """One candidate file found during a read-only local directory scan."""

    tool: str
    path: Path
    filename: str
    sha256: str
    sha256_matched: bool
    expected_version: str


@dataclass(frozen=True)
class ScanReport:
    """Outcome of scanning a local directory for known restricted tools."""

    root_dir: Path
    candidates: tuple[ScannedToolCandidate, ...]
    scanned_entries: int
    truncated: bool
    truncated_reason: str | None = None


@dataclass(frozen=True)
class _ToolPattern:
    spec: RestrictedToolSpec
    globs: tuple[str, ...]
    sha_set: frozenset[str]


@dataclass
class _ScanState:
    started: float
    max_depth: int
    max_entries: int
    timeout_s: float
    clock: Callable[[], float]
    patterns: tuple[_ToolPattern, ...]
    candidates: list[ScannedToolCandidate]
    scanned_entries: int = 0
    truncated_reason: str | None = None
    hit_max_depth: bool = False


def _validate_scan_root(root_dir: Path) -> Path:
    try:
        st = os.lstat(root_dir)
    except FileNotFoundError as exc:
        raise LauncherError(f"scan directory does not exist: {root_dir}") from exc
    except OSError as exc:
        raise LauncherError(f"cannot inspect scan directory {root_dir}: {exc}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise LauncherError(f"scan directory cannot be a symlink: {root_dir}")
    if not stat.S_ISDIR(st.st_mode):
        raise LauncherError(f"scan root must be a directory: {root_dir}")
    return root_dir


def _build_tool_patterns(manifest: ReleaseManifest) -> tuple[_ToolPattern, ...]:
    patterns: list[_ToolPattern] = []
    for name, spec in sorted(manifest.restricted.items()):
        prog = tool_discovery.program(name)
        globs = prog.files if prog is not None else ()
        if not globs:
            continue
        patterns.append(
            _ToolPattern(
                spec=spec,
                globs=tuple(g.lower() for g in globs),
                sha_set=frozenset(spec.accepted_sha256),
            )
        )
    return tuple(patterns)


def _matching_patterns(filename: str, patterns: tuple[_ToolPattern, ...]) -> list[_ToolPattern]:
    low = filename.lower()
    return [pat for pat in patterns if any(fnmatch.fnmatchcase(low, g) for g in pat.globs)]


def _check_budget(state: _ScanState) -> bool:
    if state.clock() - state.started >= state.timeout_s:
        state.truncated_reason = "timeout"
        return False
    if state.scanned_entries >= state.max_entries:
        state.truncated_reason = "max_entries"
        return False
    return True


def _inspect_candidate_file(file_path: Path, matched: list[_ToolPattern], state: _ScanState) -> None:
    if state.clock() - state.started >= state.timeout_s:
        state.truncated_reason = "timeout"
        return
    try:
        digest = sha256_file(file_path)
    except OSError as exc:
        logger.debug("skipping unreadable candidate %s: %s", file_path, exc)
        return
    for pat in matched:
        if digest in pat.sha_set:
            state.candidates.append(
                ScannedToolCandidate(
                    tool=pat.spec.name,
                    path=file_path,
                    filename=file_path.name,
                    sha256=digest,
                    sha256_matched=True,
                    expected_version=pat.spec.version,
                )
            )
            return
    first = matched[0]
    state.candidates.append(
        ScannedToolCandidate(
            tool=first.spec.name,
            path=file_path,
            filename=file_path.name,
            sha256=digest,
            sha256_matched=False,
            expected_version=first.spec.version,
        )
    )


def _scan_one_entry(
    entry: os.DirEntry[str],
    depth: int,
    pending_dirs: list[tuple[Path, int]],
    state: _ScanState,
) -> None:
    if entry.is_symlink():
        return
    try:
        st = entry.stat(follow_symlinks=False)
    except OSError as exc:
        logger.debug("skipping unreadable entry %s: %s", entry.path, exc)
        return
    if stat.S_ISDIR(st.st_mode):
        if depth >= state.max_depth:
            state.hit_max_depth = True
        else:
            pending_dirs.append((Path(entry.path), depth + 1))
        return
    if not stat.S_ISREG(st.st_mode):
        return
    matched = _matching_patterns(entry.name, state.patterns)
    if matched:
        _inspect_candidate_file(Path(entry.path), matched, state)


def _scan_directory_tree(root_dir: Path, state: _ScanState) -> None:
    stack: list[tuple[Path, int]] = [(root_dir, 0)]
    while stack and state.truncated_reason is None:
        cur_dir, depth = stack.pop()
        try:
            with os.scandir(cur_dir) as it:
                entries = sorted(it, key=lambda e: e.name)
        except OSError as exc:
            logger.debug("skipping unreadable directory %s: %s", cur_dir, exc)
            continue
        child_dirs: list[tuple[Path, int]] = []
        for entry in entries:
            if not _check_budget(state):
                return
            state.scanned_entries += 1
            _scan_one_entry(entry, depth, child_dirs, state)
            if state.truncated_reason is not None:
                return
        stack.extend(reversed(child_dirs))


def scan_directory_for_restricted_tools(
    root_dir: Path,
    manifest: ReleaseManifest,
    *,
    max_depth: int = 4,
    max_entries: int = 5000,
    timeout_s: float = 10.0,
    clock: Callable[[], float] = time.monotonic,
) -> ScanReport:
    """Scan ``root_dir`` read-only without following symlinks and hash matching restricted tool files."""
    if max_depth < 0 or max_entries < 1 or timeout_s <= 0:
        raise LauncherError("scan limits must satisfy max_depth >= 0, max_entries >= 1, timeout_s > 0")
    checked_root = _validate_scan_root(Path(root_dir))
    state = _ScanState(
        started=clock(),
        max_depth=max_depth,
        max_entries=max_entries,
        timeout_s=timeout_s,
        clock=clock,
        patterns=_build_tool_patterns(manifest),
        candidates=[],
    )
    if state.patterns:
        _scan_directory_tree(checked_root, state)
    reason = state.truncated_reason or ("max_depth" if state.hit_max_depth else None)
    ordered = tuple(sorted(state.candidates, key=lambda c: (not c.sha256_matched, c.tool, str(c.path))))
    return ScanReport(
        root_dir=checked_root,
        candidates=ordered,
        scanned_entries=state.scanned_entries,
        truncated=reason is not None,
        truncated_reason=reason,
    )
