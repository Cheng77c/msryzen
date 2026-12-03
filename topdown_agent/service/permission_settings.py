"""Global permission settings — `permission-settings.json` in `tool_settings.registry_root()`.

    {"schema_version": 1, "outside_read": "allow" | "ask_per_dir"}

One setting today: what a file tool's read outside the project folder does.
``allow`` (the default) reads without asking — Codex's workspace-write reads the
whole disk too. ``ask_per_dir`` asks the first time a directory is read in a
conversation; approving remembers a read-only grant for that directory
(``read:<dir>``), never a write. Credential locations are refused either way.

Lives beside `tool-settings.json` for the same reasons (service/tool_settings.py):
global, a file not a table, and inside the registry, which the agent's file
tools and the bash sandbox may not write. Readers go through :func:`outside_read`,
which caches on the file's mtime — the gate calls it on every outside read.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

from topdown_agent.common.atomic import write_json_atomic
from topdown_agent.platform_layer import file_lock
from topdown_agent.service.tool_settings import registry_root

SCHEMA_VERSION = 1
SETTINGS_FILE = "permission-settings.json"
OUTSIDE_READ_VALUES = ("allow", "ask_per_dir")
DEFAULT_OUTSIDE_READ = "allow"

_lock = threading.Lock()
_cache: dict[str, tuple[float | None, str]] = {}


def _path(root: Path | None) -> Path:
    return (root or registry_root()) / SETTINGS_FILE


def _read_file(path: Path) -> str:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError, OSError):
        return DEFAULT_OUTSIDE_READ
    value = data.get("outside_read") if isinstance(data, dict) else None
    return value if value in OUTSIDE_READ_VALUES else DEFAULT_OUTSIDE_READ


def outside_read(root: Path | None = None) -> str:
    """The current ``outside_read`` value; re-read only when the file's mtime moved."""
    path = _path(root)
    try:
        mtime: float | None = path.stat().st_mtime_ns
    except OSError:
        mtime = None
    key = str(path)
    with _lock:
        hit = _cache.get(key)
        if hit is not None and hit[0] == mtime:
            return hit[1]
    value = _read_file(path) if mtime is not None else DEFAULT_OUTSIDE_READ
    with _lock:
        _cache[key] = (mtime, value)
    return value


def set_outside_read(value: str, root: Path | None = None) -> str:
    if value not in OUTSIDE_READ_VALUES:
        raise ValueError(f"outside_read must be one of {OUTSIDE_READ_VALUES}")
    base = root or registry_root()
    base.mkdir(parents=True, exist_ok=True)
    with file_lock.exclusive(base / f"{SETTINGS_FILE}.lock"):
        write_json_atomic(base / SETTINGS_FILE, {"schema_version": SCHEMA_VERSION, "outside_read": value})
    with _lock:
        _cache.pop(str(_path(root)), None)
    return value
