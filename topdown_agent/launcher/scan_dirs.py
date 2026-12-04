"""Persistent custom tool scan directories and default Linux discovery roots."""
from __future__ import annotations

import logging
import re
import threading
from pathlib import Path

from topdown_agent.common.atomic import write_json_atomic
from topdown_agent.common.jsonio import StateFileCorrupt, read_json
from topdown_agent.launcher.paths import LauncherError

logger = logging.getLogger(__name__)

SCAN_DIRS_FILENAME = "scan-dirs.json"
SCAN_DIRS_SCHEMA = 1
MAX_CUSTOM_SCAN_DIRS = 32
_CTRL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
_SCAN_DIRS_LOCK = threading.Lock()


def default_linux_scan_dirs(home: Path | None = None) -> list[str]:
    """Return existing default Linux discovery roots, deduplicated while preserving order."""
    user_home = Path.home() if home is None else home
    candidates = (
        Path("/opt"),
        Path("/usr/local"),
        user_home / "tools",
        user_home / "opt",
        user_home / "Downloads",
        user_home / ".local" / "share",
    )
    out: list[str] = []
    seen_real: set[str] = set()
    for candidate in candidates:
        if not candidate.is_dir():
            continue
        try:
            real_key = str(candidate.resolve())
        except OSError:
            real_key = str(candidate)
        if real_key in seen_real:
            continue
        seen_real.add(real_key)
        out.append(str(candidate))
    return out


def _validate_raw_path_text(path: str) -> str:
    if not isinstance(path, str) or _CTRL_CHAR_RE.search(path) or not path.strip():
        raise LauncherError("Scan directory path must be a non-empty string without control characters.")
    return path.strip()


def validate_custom_scan_dir(path: str, *, require_existing: bool = True) -> str:
    """Validate and normalize a user-supplied custom scan directory (fail-closed)."""
    cleaned = _validate_raw_path_text(path)
    expanded = Path(cleaned).expanduser()
    if not expanded.is_absolute():
        raise LauncherError(f"Scan directory path must be absolute: {cleaned}")
    if require_existing:
        if not expanded.exists():
            raise LauncherError(f"Scan directory does not exist: {cleaned}")
        if not expanded.is_dir():
            raise LauncherError(f"Scan path must be a directory: {cleaned}")
    try:
        resolved = expanded.resolve()
    except OSError as exc:
        raise LauncherError(f"Cannot resolve scan directory {cleaned}: {exc}") from exc
    if require_existing and not resolved.is_dir():
        raise LauncherError(f"Scan path must be a directory: {cleaned}")
    return str(resolved)


def _scan_dirs_path(state_dir: Path) -> Path:
    return state_dir / SCAN_DIRS_FILENAME


def read_custom_scan_dirs(state_dir: Path) -> list[str]:
    """Read persisted custom scan directories, failing open with a warning if corrupt."""
    target = _scan_dirs_path(state_dir)
    try:
        raw = read_json(target, missing_ok=True, expected_type=dict)
    except (OSError, StateFileCorrupt, ValueError, TypeError) as exc:
        logger.warning("ignoring unreadable %s at %s: %s", SCAN_DIRS_FILENAME, target, exc)
        return []
    if raw is None:
        return []
    items = raw.get("custom_dirs")
    if not isinstance(items, list):
        logger.warning("ignoring malformed %s at %s: custom_dirs is not a list", SCAN_DIRS_FILENAME, target)
        return []
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, str) or _CTRL_CHAR_RE.search(item):
            continue
        val = item.strip()
        if val and val not in seen:
            seen.add(val)
            cleaned.append(val)
        if len(cleaned) >= MAX_CUSTOM_SCAN_DIRS:
            break
    return cleaned


def _write_custom_scan_dirs(state_dir: Path, dirs: list[str]) -> None:
    write_json_atomic(
        _scan_dirs_path(state_dir),
        {"schema": SCAN_DIRS_SCHEMA, "custom_dirs": list(dirs)},
    )


def add_custom_scan_dir(state_dir: Path, path: str) -> list[str]:
    """Validate, deduplicate, and atomically persist a custom scan directory."""
    normalized = validate_custom_scan_dir(path, require_existing=True)
    with _SCAN_DIRS_LOCK:
        current = read_custom_scan_dirs(state_dir)
        if normalized in current:
            return current
        if len(current) >= MAX_CUSTOM_SCAN_DIRS:
            raise LauncherError(f"maximum of {MAX_CUSTOM_SCAN_DIRS} custom scan directories reached")
        updated = [*current, normalized]
        _write_custom_scan_dirs(state_dir, updated)
        return updated


def remove_custom_scan_dir(state_dir: Path, path: str) -> list[str]:
    """Remove a persisted custom scan directory even if it no longer exists on disk."""
    cleaned = _validate_raw_path_text(path)
    candidates = {cleaned}
    expanded = Path(cleaned).expanduser()
    if expanded.is_absolute():
        try:
            candidates.add(str(expanded.resolve()))
        except OSError:
            candidates.add(str(expanded))
    with _SCAN_DIRS_LOCK:
        current = read_custom_scan_dirs(state_dir)
        updated = [entry for entry in current if entry not in candidates]
        if len(updated) != len(current):
            _write_custom_scan_dirs(state_dir, updated)
        return updated
