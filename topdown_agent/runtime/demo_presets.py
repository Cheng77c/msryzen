from __future__ import annotations

import json
import logging
import os
import re
import shutil
import stat
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from topdown_agent.common.atomic import commit_atomic
from topdown_agent.path_bounds import clear_readonly_tree, str_within
from topdown_agent.platform_layer import fs
from topdown_agent.service.tool_settings import REGISTRY_DIRNAME


logger = logging.getLogger(__name__)
MANAGED_DIRECTORY = ".studio-demo-workspaces"
_ID = re.compile(r"^[A-Za-z0-9_-]{1,80}$")
_COPY_WORKERS = 16


class DemoConfigError(ValueError):
    pass


@dataclass(frozen=True)
class DemoConfig:
    workspace_root: Path
    max_concurrent: int | None
    presets: tuple[dict[str, Any], ...]
    max_queue: int = 20
    max_queue_per_address: int = 3
    request_ttl_seconds: float = 3600
    start_recovery_timeout_seconds: float = 600
    max_workspaces: int = 100
    max_workspaces_per_address: int = 5


def load_config() -> DemoConfig | None:
    filename = os.environ.get("STUDIO_DEMO_PRESETS")
    if not filename:
        return None
    try:
        data = json.loads(Path(filename).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("configuration must be an object")
        root = Path(data["workspace_root"]).expanduser()
        if not root.is_absolute():
            raise ValueError("workspace root must be absolute")
        limit = data.get("max_concurrent")
        if limit is not None and (type(limit) is not int or limit < 0):
            raise ValueError("invalid concurrency limit")
        if not limit:
            limit = None  # absent, null or 0: no cap on demo sessions
        queue_limit = data.get("max_queue", 20)
        address_limit = data.get("max_queue_per_address", 3)
        workspace_limit = data.get("max_workspaces", 100)
        workspace_address_limit = data.get("max_workspaces_per_address", 5)
        request_ttl = data.get("request_ttl_seconds", 3600)
        recovery_timeout = data.get("start_recovery_timeout_seconds", 600)
        if any(type(value) is not int or value < 1 for value in (queue_limit, address_limit)):
            raise ValueError("invalid queue limit")
        if any(type(value) is not int or value < 1 for value in (workspace_limit, workspace_address_limit)):
            raise ValueError("invalid workspace limit")
        if type(request_ttl) not in (int, float) or not 0 < request_ttl < float("inf"):
            raise ValueError("invalid request retention")
        if type(recovery_timeout) not in (int, float) or not 0 < recovery_timeout < float("inf"):
            raise ValueError("invalid start recovery timeout")
        presets = data["presets"]
        if not isinstance(presets, list):
            raise ValueError("presets must be a list")
        seen: set[str] = set()
        for preset in presets:
            if not isinstance(preset, dict):
                raise ValueError("invalid preset")
            ident = preset.get("id")
            if not isinstance(ident, str) or not _ID.fullmatch(ident) or ident in seen:
                raise ValueError("invalid preset id")
            seen.add(ident)
            kind = preset.get("kind", "live")
            if kind not in ("live", "example"):
                raise ValueError("invalid preset kind")
            for field in ("title", "description"):
                value = preset.get(field)
                if not isinstance(value, dict) or any(not isinstance(value.get(lang), str)
                                                      or not value[lang].strip() for lang in ("zh", "en")):
                    raise ValueError("invalid localized text")
            for field in ("note", "model", "group"):
                value = preset.get(field)
                if value is not None and (not isinstance(value, dict) or any(
                        not isinstance(value.get(lang), str) or not value[lang].strip() for lang in ("zh", "en"))):
                    raise ValueError("invalid localized text")
            if "goal" in preset and type(preset["goal"]) is not bool:
                raise ValueError("invalid goal flag")
            step = preset.get("step")
            if step is not None and (type(step) is not int or step < 1):
                raise ValueError("invalid step")
            duration = preset.get("duration_minutes")
            if (kind != "example" or duration is not None) and (
                    type(duration) not in (int, float) or not 0 < duration < float("inf")):
                raise ValueError("invalid duration")
            if kind == "example":
                thread_id = preset.get("thread_id")
                if not isinstance(thread_id, str) or not thread_id.strip() or thread_id != thread_id.strip():
                    raise ValueError("invalid example thread id")
            else:
                if not isinstance(preset.get("workspace"), str) or not Path(preset["workspace"]).is_absolute():
                    raise ValueError("paths must be absolute")
                legacy = preset.get("prompt_file")
                localized = preset.get("prompt_files", {})
                if (not isinstance(localized, dict) or set(localized) - {"zh", "en"}
                        or (legacy is not None and (not isinstance(legacy, str) or not Path(legacy).is_absolute()))
                        or any(not isinstance(path, str) or not Path(path).is_absolute()
                               for path in localized.values())
                        or (not legacy and not localized)):
                    raise ValueError("prompt paths must be absolute and have a language")
            if preset.get("cover") is not None and (
                    not isinstance(preset["cover"], str) or not Path(preset["cover"]).is_absolute()):
                raise ValueError("cover path must be absolute")
        root = root.resolve()
        destination = root / MANAGED_DIRECTORY
        for preset in presets:
            if preset.get("kind") == "example":
                continue
            source = Path(preset["workspace"]).resolve()
            if str_within(str(source), str(destination)) or str_within(str(destination), str(source)):
                raise ValueError("the source and destination overlap")
        return DemoConfig(
            root,
            limit,
            tuple(presets),
            queue_limit,
            address_limit,
            request_ttl,
            recovery_timeout,
            workspace_limit,
            workspace_address_limit,
        )
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise DemoConfigError("Invalid demo configuration") from exc


def prompt_for_language(preset: dict[str, Any], language: str) -> tuple[str, str]:
    """Legacy prompt_file denotes English; localized paths override that entry."""
    choices = dict(preset.get("prompt_files") or {})
    legacy = preset.get("prompt_file")
    available = {lang: path for lang, path in choices.items() if Path(path).is_file()}
    if legacy and Path(legacy).is_file():
        available.setdefault("en", legacy)
    if available:
        choices = available
    elif legacy:
        choices.setdefault("en", legacy)
    selected = language if language in choices else "en" if "en" in choices else "zh"
    return selected, choices[selected]


def public_preset(preset: dict[str, Any]) -> dict[str, Any]:
    fields = ("id", "kind", "thread_id", "title", "description", "duration_minutes", "model", "note",
              "group", "step")
    result = {key: preset[key] for key in fields if key in preset}
    if preset.get("kind") != "example":
        result["prompt_languages"] = {lang: prompt_for_language(preset, lang)[0] for lang in ("zh", "en")}
    if preset.get("cover"):
        result["cover_url"] = f"/demo-presets/{preset['id']}/cover"
    return result


def managed_root(config: DemoConfig) -> Path:
    return config.workspace_root / MANAGED_DIRECTORY


def _reject_links(path: Path) -> None:
    if path.is_symlink() or not path.is_dir():
        raise DemoConfigError("The source workspace is not a regular directory")
    for base, directories, files in os.walk(path, followlinks=False, onerror=lambda exc: (_ for _ in ()).throw(exc)):
        for name in directories + files:
            entry = Path(base) / name
            mode = entry.lstat().st_mode
            if not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
                raise DemoConfigError("The source workspace contains an unsupported entry")


def remove_created_workspace(path: Path, identity: os.stat_result) -> None:
    try:
        current = path.lstat()
    except FileNotFoundError:
        return
    if stat.S_ISDIR(current.st_mode) and os.path.samestat(current, identity):
        clear_readonly_tree(path, [path.parent])
        shutil.rmtree(path)


def _make_tree_writable(root: Path) -> None:
    for base, _, files in os.walk(root, followlinks=False):
        directory = Path(base)
        directory.chmod(directory.stat().st_mode | stat.S_IWUSR | stat.S_IXUSR)
        for name in files:
            path = directory / name
            path.chmod(path.stat().st_mode | stat.S_IWUSR)


class _TreeCopier:
    """Fill ``destination`` from ``source`` (regular files and directories only): prefer CoW reflinks
    and fall back to ``shutil.copy2`` on filesystems without reflink support.
    """

    def __init__(self) -> None:
        self.cloned = self.copied = self.cloned_bytes = self.copied_bytes = 0
        self._lock = threading.Lock()

    def _one(self, src: str, dst: str) -> None:
        size = os.path.getsize(src)
        if fs.clone_file(Path(src), Path(dst)):
            shutil.copystat(src, dst)
            with self._lock:
                self.cloned += 1
                self.cloned_bytes += size
            return
        shutil.copy2(src, dst)
        with self._lock:
            self.copied += 1
            self.copied_bytes += size

    def fill(self, source: Path, destination: Path) -> None:
        jobs: list[tuple[str, str]] = []
        directories: list[tuple[str, str]] = []
        for base, dirs, files in os.walk(source, followlinks=False):
            relative = os.path.relpath(base, source)
            target = destination if relative == "." else destination / relative
            directories.append((base, str(target)))
            for name in dirs:
                os.makedirs(os.path.join(target, name), exist_ok=True)
            jobs.extend((os.path.join(base, name), os.path.join(target, name)) for name in files)
        with ThreadPoolExecutor(max_workers=_COPY_WORKERS) as pool:
            for future in [pool.submit(self._one, src, dst) for src, dst in jobs]:
                future.result()
        for src, dst in reversed(directories):
            shutil.copystat(src, dst)


def copy_workspace(config: DemoConfig, preset: dict[str, Any], thread_id: str) -> Path:
    UUID(thread_id)
    source = Path(preset["workspace"])
    _reject_links(source)
    source = source.resolve(strict=True)
    root = managed_root(config)
    if str_within(str(source), str(root)) or str_within(str(root), str(source)):
        raise DemoConfigError("The source and destination overlap")
    root.mkdir(parents=True, exist_ok=True)
    if root.is_symlink() or not root.is_dir():
        raise DemoConfigError("The destination is not a regular directory")
    destination = root / thread_id
    destination.mkdir()
    identity = destination.lstat()
    started = time.monotonic()
    copier = _TreeCopier()
    try:
        copier.fill(source, destination)
        _reject_links(destination)
        _make_tree_writable(destination)
        (destination / REGISTRY_DIRNAME).mkdir(parents=True, exist_ok=True)
    except BaseException:
        remove_created_workspace(destination, identity)
        raise
    logger.info(
        "Demo workspace prepared in %.2fs: %d file(s) cloned (%d bytes), %d copied (%d bytes)",
        time.monotonic() - started, copier.cloned, copier.cloned_bytes, copier.copied, copier.copied_bytes,
    )
    return destination


def old_workspaces(config: DemoConfig, days: float) -> list[Path]:
    if days < 0:
        raise ValueError("days must be non-negative")
    root = managed_root(config)
    if root.is_symlink() or not root.is_dir():
        return []
    cutoff = time.time() - days * 86400
    found = []
    for path in root.iterdir():
        try:
            UUID(path.name)
            info = path.lstat()
            if stat.S_ISDIR(info.st_mode) and info.st_mtime < cutoff:
                found.append(path)
        except (ValueError, OSError):
            continue
    return sorted(found)


def is_managed_demo_workspace(workspace: str | Path) -> bool:
    """Return True when ``workspace`` is a UUID directory directly inside ``MANAGED_DIRECTORY``."""
    raw = Path(workspace)
    if raw.is_symlink():
        return False
    path = Path(os.path.abspath(workspace))
    if path.parent.name != MANAGED_DIRECTORY:
        return False
    try:
        UUID(path.name)
    except ValueError:
        return False
    return True


def _ensure_dir_writable(directory: Path) -> None:
    mode = directory.lstat().st_mode
    needed = stat.S_IWUSR | stat.S_IXUSR
    if (mode & needed) != needed:
        directory.chmod(stat.S_IMODE(mode) | needed)


def _replace_hardlinked_file(target: Path, info: os.stat_result) -> None:
    _ensure_dir_writable(target.parent)
    tmp = target.parent / f".{target.name}.{uuid4().hex[:8]}.tmp"
    try:
        if not fs.clone_file(target, tmp):
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                out_f = os.fdopen(fd, "wb")
            except BaseException:
                os.close(fd)
                raise
            with out_f, target.open("rb") as src_f:
                shutil.copyfileobj(src_f, out_f)
        shutil.copystat(target, tmp)
        # Restore write permission on the new inode only after copystat so the shared inode is untouched.
        os.chmod(tmp, stat.S_IMODE(info.st_mode) | stat.S_IWUSR)
        commit_atomic(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def break_demo_hardlinks(workspace: str | Path) -> int:
    """Break regular-file hardlinks inside a demo session workspace and restore owner write permission."""
    root = Path(workspace)
    if root.is_symlink() or not root.is_dir():
        return 0
    replaced = 0
    stack = [root]
    while stack:
        current = stack.pop()
        with os.scandir(current) as it:
            entries = list(it)
        for entry in entries:
            if entry.is_symlink():
                continue
            path = Path(entry.path)
            info = entry.stat(follow_symlinks=False)
            if stat.S_ISDIR(info.st_mode):
                stack.append(path)
            elif stat.S_ISREG(info.st_mode) and info.st_nlink > 1:
                _replace_hardlinked_file(path, info)
                replaced += 1
    return replaced


def unlink_demo_if_managed(workspace: str | Path) -> int:
    """Unlink shared preset hardlinks when ``workspace`` is a registered or managed demo session."""
    from topdown_agent.runtime.demo_sessions import is_demo_workspace

    if is_managed_demo_workspace(workspace) or is_demo_workspace(workspace) is True:
        return break_demo_hardlinks(workspace)
    return 0
