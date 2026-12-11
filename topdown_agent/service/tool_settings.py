"""Global tool settings — which tools the user switched off, and where user packs live.

    $STUDIO_WORKSPACE/<layout.REGISTRY_DIR>/
      tool-settings.json   {"schema_version": 1, "disabled": ["<tool-id>", ...]}
      toolpacks/<name>/    packs registered from a local folder (service/user_packs.py)

Global on purpose: a switch applies to every thread, the palette, the agent and
execution alike. A file rather than a database table: the SQLite store is a
single writer in DELETE journal mode, and nothing here needs a query.

Sync file IO throughout: call through asyncio.to_thread from async code.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from topdown_agent.common.atomic import write_json_atomic
from topdown_agent.common.jsonio import StateFileCorrupt, read_json
from topdown_agent.config.settings import env_var, studio_workspace
from topdown_agent.platform_layer import file_lock
from topdown_agent.workspace import layout

SCHEMA_VERSION = 1
REGISTRY_DIRNAME = layout.REGISTRY_DIR
SETTINGS_FILE = "tool-settings.json"
USER_PACKS_SUBDIR = "toolpacks"


def registry_root() -> Path:
    """The registry under the deployment workspace (`config.settings.studio_workspace`)."""
    return studio_workspace() / REGISTRY_DIRNAME


def state_registry_root() -> Path | None:
    """User-level registry under ``$STUDIO_STATE_DIR/registry`` when ``STUDIO_STATE_DIR`` is set."""
    raw = (env_var("STUDIO_STATE_DIR") or "").strip()
    if not raw:
        return None
    candidate = Path(raw) / "registry"
    return None if candidate.resolve() == registry_root().resolve() else candidate


def user_packs_dir(root: Path | None = None) -> Path:
    return ((root or registry_root()) / USER_PACKS_SUBDIR).resolve()


def registry_workspace(root: Path) -> Path:
    """The workspace a registry root (`session_registry_root`) sits in."""
    return root.parents[len(Path(REGISTRY_DIRNAME).parts) - 1]


def session_registry_root(workspace: str | Path | None) -> Path | None:
    if workspace is None:
        return None
    from topdown_agent.runtime.demo_sessions import is_demo_workspace

    return Path(workspace).resolve() / REGISTRY_DIRNAME if is_demo_workspace(workspace) is not False else None


def registry_roots_for_workspace(workspace: str | Path | None) -> tuple[Path, ...]:
    session = session_registry_root(workspace)
    return (session, registry_root()) if session else (registry_root(),)


class SettingsUnreadable(RuntimeError):
    """The settings file exists but cannot be read as settings: a change would write over it."""


def _unreadable(base: Path, why: str, tail: str) -> str:
    return f"设置文件 {base / SETTINGS_FILE}（{SETTINGS_FILE}）无法读取：{why}。{tail}"


_READ_TAIL = "停用名单、指定路径、许可证确认暂按默认处理；修复或删除该文件后恢复"
_WRITE_TAIL = "本次修改没有写入，文件保持原样；修复或删除该文件后重试"


def _load(base: Path) -> tuple[dict[str, Any], str | None]:
    """(settings, None), or ({}, why) when the file is there and cannot be used. Never raises."""
    try:
        return read_json(base / SETTINGS_FILE, expected_type=dict, base_dir=base), None
    except FileNotFoundError:
        return {}, None
    except StateFileCorrupt as exc:
        cause = exc.__cause__
        if cause is None:
            return {}, "内容不是一个对象"
        if isinstance(cause, json.JSONDecodeError):
            return {}, f"不是有效的 JSON（{cause}）"
        return {}, f"{type(cause).__name__}: {cause}"
    except (ValueError, RecursionError) as exc:
        return {}, f"不是有效的 JSON（{exc}）"


_FIELD_TYPES = (("disabled", list), ("paths", dict), ("licenses", dict))


def problem(root: Path | None = None) -> str | None:
    """A sentence for the user when the settings file is damaged (or a field of it is), else None."""
    base = root or registry_root()
    err = _problem_at(base)
    if err is not None:
        return err
    if root is None:
        state_root = state_registry_root()
        if state_root is not None and (state_root / SETTINGS_FILE).exists():
            return _problem_at(state_root)
    return None


def _problem_at(base: Path) -> str | None:
    data, why = _load(base)
    if why:
        return _unreadable(base, why, _READ_TAIL)
    for key, typ in _FIELD_TYPES:
        if key in data and not isinstance(data[key], typ):
            return _unreadable(base, f"「{key}」的格式不对", _READ_TAIL)
    if any(not isinstance(n, str) for n in data.get("disabled", ())):
        return _unreadable(base, "「disabled」里有不是名字的项", _READ_TAIL)
    if "readonly_products" in data and not isinstance(data["readonly_products"], bool):
        return _unreadable(base, "「readonly_products」的格式不对", _READ_TAIL)
    return None


def read_disabled(root: Path | None = None) -> frozenset[str]:
    """Names switched off. A name no tool carries any more is simply never matched.

    A damaged file or field reads as "nothing switched off" (never raises); `problem` says so.
    """
    raw = _load(root or registry_root())[0].get("disabled")
    if not isinstance(raw, (list, tuple)):
        return frozenset()
    return frozenset(n for n in raw if isinstance(n, str))


def _read_all(base: Path) -> dict[str, Any]:
    return _load(base)[0]


def _read_paths_at(base: Path) -> dict[str, str]:
    raw = _read_all(base).get("paths")
    if not isinstance(raw, dict):
        return {}
    return {str(k): v for k, v in raw.items() if isinstance(v, str) and v}


def read_paths(root: Path | None = None) -> dict[str, str]:
    """{tool: program path the user pointed it at}. Bad or missing data reads as none (never raises)."""
    if root is not None:
        return _read_paths_at(root)
    merged: dict[str, str] = {}
    state_root = state_registry_root()
    if state_root is not None:
        merged.update(_read_paths_at(state_root))
    merged.update(_read_paths_at(registry_root()))
    return merged


def _read_licenses_at(base: Path) -> dict[str, dict[str, Any]]:
    raw = _read_all(base).get("licenses")
    if not isinstance(raw, dict):
        return {}
    return {str(k): v for k, v in raw.items() if isinstance(v, dict)}


def read_licenses(root: Path | None = None) -> dict[str, dict[str, Any]]:
    """{tool: {"confirmed": bool, "expires": "YYYY-MM-DD" | absent}} (FR-BYO-1). Never raises."""
    if root is not None:
        return _read_licenses_at(root)
    merged: dict[str, dict[str, Any]] = {}
    state_root = state_registry_root()
    if state_root is not None:
        merged.update(_read_licenses_at(state_root))
    merged.update(_read_licenses_at(registry_root()))
    return merged


def _update(root: Path | None, change: Any) -> dict[str, Any]:
    """Read-modify-write the whole settings file under an exclusive lock.

    Every field is kept as read (the unknown ones too). Atomic publication
    lets readers see a complete file while the lock serializes writers.
    """
    base = root or registry_root()
    base.mkdir(parents=True, exist_ok=True)
    with file_lock.exclusive(base / f"{SETTINGS_FILE}.lock"):
        data, why = _load(base)               # a failed read is not an empty file
        if why:
            raise SettingsUnreadable(_unreadable(base, why, _WRITE_TAIL))
        change(data)
        data["schema_version"] = SCHEMA_VERSION
        write_json_atomic(base / SETTINGS_FILE, data)
    # Lazy: tool_supply imports this module. Any change here changes what the
    # availability cache was asked about.
    from . import tool_supply
    tool_supply.changed()
    return data


def set_enabled(name: str, enabled: bool, root: Path | None = None) -> frozenset[str]:
    """Switch one tool on or off; returns the disabled set as written."""
    def change(data: dict[str, Any]) -> None:
        raw = data.get("disabled")
        disabled = {str(n) for n in raw} if isinstance(raw, list) else set()
        if enabled:
            disabled.discard(name)
        else:
            disabled.add(name)
        data["disabled"] = sorted(disabled)
    return frozenset(_update(root, change)["disabled"])


def set_path(name: str, path: str | None, root: Path | None = None) -> None:
    """Record (or, with None, forget) the program the user pointed `name` at."""
    def change(data: dict[str, Any]) -> None:
        paths = dict(data["paths"]) if isinstance(data.get("paths"), dict) else {}
        if path is None:
            paths.pop(name, None)
        else:
            paths[name] = path
        data["paths"] = paths
    _update(root, change)
    if root is None and path is None:
        state_root = state_registry_root()
        if state_root is not None and name in _read_paths_at(state_root):
            _update(state_root, change)


def set_license(name: str, confirmed: bool, expires: str | None = None,
                root: Path | None = None) -> None:
    def change(data: dict[str, Any]) -> None:
        lic = dict(data["licenses"]) if isinstance(data.get("licenses"), dict) else {}
        entry: dict[str, Any] = {"confirmed": bool(confirmed)}
        if expires:
            entry["expires"] = expires
        lic[name] = entry
        data["licenses"] = lic
    _update(root, change)


def disabled_message(spec: Any) -> str:
    """The one sentence every refusal of a disabled tool uses."""
    return f"工具「{spec.label or spec.name}」已在设置中停用，启用后才能运行"


def read_readonly_products(root: Path | None = None) -> bool:
    """Whether completed tool products are hardened read-only (non-raising)."""
    return _read_all(root or registry_root()).get("readonly_products") is True


def read_readonly_products_for(spec: Any) -> bool:
    """Whether completed products for ``spec`` are hardened read-only (global OR spec-local)."""
    if read_readonly_products():
        return True
    root = getattr(spec, "registry_root", None)
    if not root or Path(root).resolve() == registry_root().resolve():
        return False
    return read_readonly_products(Path(root))
