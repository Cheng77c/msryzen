"""Generation pointer state machine, installed-module registry, entrypoint checks, and GC."""
from __future__ import annotations

import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from topdown_agent.common.atomic import write_json_atomic
from topdown_agent.common.jsonio import StateFileCorrupt, read_json
from topdown_agent.launcher.manifest import load_release_manifest
from topdown_agent.launcher.paths import LauncherError

ENTRYPOINT_MARKER = "# msryzen-managed-entrypoint"
CURRENT_FILENAME = "current.json"
INSTALLED_FILENAME = "installed.json"
SOURCE_FILENAME = "source.json"
INSTALL_LOCK_FILENAME = ".install.lock"
_STAGING_PREFIXES = (".install-stage.", ".update-stage.", ".import-stage.")


@dataclass(frozen=True)
class GenerationPointer:
    """Immutable state stored in ``<data_dir>/current.json``."""

    current: str
    previous: str | None = None

    def as_dict(self) -> dict[str, str | None]:
        """Serialize into the on-disk ``current.json`` shape."""
        return {"current": self.current, "previous": self.previous}


@dataclass(frozen=True)
class InstalledModule:
    """Installed module record stored in ``<data_dir>/installed.json``."""

    digest: str
    version: str

    def as_dict(self) -> dict[str, str]:
        """Serialize into the on-disk ``installed.json`` entry shape."""
        return {"digest": self.digest, "version": self.version}


@dataclass(frozen=True)
class InstallSource:
    """Saved or overridden release source (base URL or offline directory)."""

    base_url: str | None = None
    offline_dir: str | None = None

    def as_dict(self) -> dict[str, str | None]:
        """Serialize into the on-disk ``source.json`` shape."""
        return {"base_url": self.base_url, "offline_dir": self.offline_dir}


@dataclass(frozen=True)
class GcPlan:
    """Selection of unreferenced runtimes, modules, and staging dirs to remove."""

    keep_runtimes: tuple[str, ...]
    remove_runtimes: tuple[str, ...]
    keep_modules: tuple[str, ...]
    remove_modules: tuple[str, ...]
    remove_staging: tuple[str, ...]


def validate_dir_name(name: object, field: str) -> str:
    """Validate a single-segment directory name stored in pointer or registry files."""
    if not isinstance(name, str) or not name.strip():
        raise LauncherError(f"{field} must be a non-empty directory name")
    if "/" in name or "\\" in name or name in {".", ".."}:
        raise LauncherError(f"{field} contains invalid path characters: {name!r}")
    return name


def switch_generation(pointer: GenerationPointer | None, target: str) -> GenerationPointer:
    """Transition ``current.json`` to ``target`` while preserving ``previous``."""
    valid_target = validate_dir_name(target, "target")
    if pointer is None:
        return GenerationPointer(current=valid_target, previous=None)
    if pointer.current == valid_target:
        return GenerationPointer(current=pointer.current, previous=pointer.previous)
    return GenerationPointer(current=valid_target, previous=pointer.current)


def rollback_generation(pointer: GenerationPointer) -> GenerationPointer:
    """Swap ``current`` and ``previous`` to roll back after a failed start."""
    if pointer.previous is None:
        raise LauncherError("cannot roll back: no previous runtime is recorded in current.json")
    return GenerationPointer(current=pointer.previous, previous=pointer.current)


def read_current_pointer(data_dir: Path, *, missing_ok: bool = False) -> GenerationPointer | None:
    """Read and validate ``<data_dir>/current.json``, failing closed on corruption."""
    path = data_dir / CURRENT_FILENAME
    try:
        raw = read_json(path, missing_ok=missing_ok, expected_type=dict, base_dir=data_dir)
    except FileNotFoundError as exc:
        raise LauncherError(f"runtime pointer not found: {path}") from exc
    except StateFileCorrupt as exc:
        raise LauncherError(f"corrupt runtime pointer {path}: {exc.detail}") from exc
    if raw is None:
        return None
    current = validate_dir_name(raw.get("current"), "current.json.current")
    prev_raw = raw.get("previous")
    previous = validate_dir_name(prev_raw, "current.json.previous") if prev_raw is not None else None
    return GenerationPointer(current=current, previous=previous)


def write_current_pointer(data_dir: Path, pointer: GenerationPointer) -> None:
    """Atomically write ``<data_dir>/current.json``."""
    data_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(data_dir / CURRENT_FILENAME, pointer.as_dict())


def read_installed_modules(data_dir: Path) -> dict[str, InstalledModule]:
    """Read ``<data_dir>/installed.json``, returning empty when absent and failing on corruption."""
    path = data_dir / INSTALLED_FILENAME
    try:
        raw = read_json(path, missing_ok=True, expected_type=dict, base_dir=data_dir)
    except StateFileCorrupt as exc:
        raise LauncherError(f"corrupt installed module registry {path}: {exc.detail}") from exc
    if raw is None:
        return {}
    schema = raw.get("schema")
    if schema != 1 or isinstance(schema, bool):
        raise LauncherError(f"corrupt installed module registry {path}: unsupported schema {schema!r}")
    raw_mods = raw.get("modules")
    if not isinstance(raw_mods, dict):
        raise LauncherError(f"corrupt installed module registry {path}: 'modules' must be an object")
    result: dict[str, InstalledModule] = {}
    for name, item in raw_mods.items():
        if not isinstance(name, str) or not isinstance(item, dict):
            raise LauncherError(f"corrupt installed module registry {path}: invalid entry for {name!r}")
        digest = validate_dir_name(item.get("digest"), f"installed.json.modules.{name}.digest")
        version = str(item.get("version") or "").strip()
        if not version:
            raise LauncherError(f"corrupt installed module registry {path}: missing version for {name!r}")
        result[name] = InstalledModule(digest=digest, version=version)
    return result


def write_installed_modules(data_dir: Path, modules: Mapping[str, InstalledModule]) -> None:
    """Atomically write ``<data_dir>/installed.json``."""
    data_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema": 1,
        "modules": {name: mod.as_dict() for name, mod in sorted(modules.items())},
    }
    write_json_atomic(data_dir / INSTALLED_FILENAME, payload)


def read_install_source(data_dir: Path) -> InstallSource | None:
    """Read ``<data_dir>/source.json`` when present, returning None if absent or unreadable."""
    path = data_dir / SOURCE_FILENAME
    try:
        raw = read_json(path, missing_ok=True, expected_type=dict, base_dir=data_dir)
    except StateFileCorrupt:
        return None
    if raw is None:
        return None
    base_url = raw.get("base_url")
    offline_dir = raw.get("offline_dir")
    return InstallSource(
        base_url=base_url if isinstance(base_url, str) and base_url.strip() else None,
        offline_dir=offline_dir if isinstance(offline_dir, str) and offline_dir.strip() else None,
    )


def write_install_source(data_dir: Path, source: InstallSource) -> None:
    """Atomically persist ``<data_dir>/source.json``."""
    data_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(data_dir / SOURCE_FILENAME, source.as_dict())


def entrypoint_path(home: Path | None = None) -> Path:
    """Return ``<home>/.local/bin/msryzen``."""
    user_home = Path.home() if home is None else home
    return user_home / ".local" / "bin" / "msryzen"


def check_entrypoint_ownership(path: Path) -> str:
    """Classify ``path`` as ``'missing'``, ``'ours'``, or ``'foreign'`` without following symlinks."""
    if not path.exists() and not path.is_symlink():
        return "missing"
    if path.is_symlink() or not path.is_file():
        return "foreign"
    try:
        head = path.read_text(encoding="utf-8", errors="replace").splitlines()[:5]
    except OSError:
        return "foreign"
    return "ours" if any(line.strip() == ENTRYPOINT_MARKER for line in head) else "foreign"


def _module_dirs_from_runtime_release(runtime_dir: Path) -> set[str]:
    release_file = runtime_dir / "release.json"
    if not release_file.is_file():
        return set()
    try:
        manifest = load_release_manifest(release_file)
    except LauncherError:
        return set()
    return {spec.dir_name for spec in manifest.modules.values()}


def _list_child_dirs(parent: Path) -> list[str]:
    if not parent.is_dir():
        return []
    return sorted(entry.name for entry in parent.iterdir() if entry.is_dir() and not entry.is_symlink())


def plan_gc(data_dir: Path) -> GcPlan:
    """Compute which runtimes, modules, and stale staging directories can be removed."""
    pointer = read_current_pointer(data_dir)
    assert pointer is not None
    keep_rt: set[str] = {pointer.current}
    if pointer.previous is not None:
        keep_rt.add(pointer.previous)

    keep_mods: set[str] = set()
    for name, rec in read_installed_modules(data_dir).items():
        keep_mods.add(f"{name}-{rec.digest}")
    for rt_name in keep_rt:
        keep_mods.update(_module_dirs_from_runtime_release(data_dir / rt_name))

    top_dirs = _list_child_dirs(data_dir)
    remove_rt = tuple(d for d in top_dirs if d.startswith("runtime-") and d not in keep_rt)
    remove_stage = tuple(d for d in top_dirs if d.startswith(_STAGING_PREFIXES))

    mod_dirs = _list_child_dirs(data_dir / "modules")
    remove_mods = tuple(d for d in mod_dirs if d not in keep_mods)
    return GcPlan(
        keep_runtimes=tuple(sorted(keep_rt)),
        remove_runtimes=remove_rt,
        keep_modules=tuple(sorted(keep_mods)),
        remove_modules=remove_mods,
        remove_staging=remove_stage,
    )


def run_gc(data_dir: Path) -> GcPlan:
    """Delete unreferenced runtimes, modules, and stale staging directories under ``data_dir``."""
    plan = plan_gc(data_dir)
    for rt_name in plan.remove_runtimes:
        shutil.rmtree(data_dir / rt_name, ignore_errors=True)
    for mod_name in plan.remove_modules:
        shutil.rmtree(data_dir / "modules" / mod_name, ignore_errors=True)
    for stage_name in plan.remove_staging:
        shutil.rmtree(data_dir / stage_name, ignore_errors=True)
    return plan
