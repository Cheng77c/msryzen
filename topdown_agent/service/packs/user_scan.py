"""Suite scanning, legacy format detection, and admission for user/workspace tool packs."""
from __future__ import annotations

import dataclasses
import os
import re
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path, PurePath
from typing import Any, Literal, cast

from topdown_agent.path_bounds import is_link_or_junction, is_within, str_within
from topdown_agent.workspace.layout import TOOLPACK_DRAFTS_DIR as WORKSPACE_SUBDIR

from ..declarative import bound_static_errors
from ..toolpacks import ToolpackError, _record_toolpack_error

_DRAFT_PARTS = PurePath(WORKSPACE_SUBDIR).parts
_NAME_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
LEGACY_PACK_FORMAT = "LEGACY_PACK_FORMAT"
SUITE_FILENAME = "suite.yml"
META_FILENAME = "meta.yml"
_MAX_SCAN_DEPTH = 32

_SMOKE_SHADOW_WORKSPACE: ContextVar[Path | None] = ContextVar(
    "_smoke_shadow_workspace", default=None,
)


def is_legacy_pack_dir(path: Path) -> bool:
    """Return True when *path* is a real directory containing a legacy ``tool.yaml``."""
    if is_link_or_junction(path) or not path.is_dir():
        return False
    legacy = path / "tool.yaml"
    return legacy.is_file() or is_link_or_junction(legacy)


def legacy_pack_error(path: Path) -> tuple[str, str]:
    """Return ``(zh, en)`` message refusing a legacy ``tool.yaml`` user/workspace pack."""
    en = (
        f"{path}: {LEGACY_PACK_FORMAT}: legacy tool.yaml pack format is no longer supported; "
        f"rebuild as <suite>/<version>/{{suite.yml, tools/<tool>/meta.yml}}"
    )
    zh = (
        f"{path}：{LEGACY_PACK_FORMAT}：不再支持旧版 tool.yaml 工具包格式，请按新格式重建"
        f"（<suite>/<version>/{{suite.yml, tools/<tool>/meta.yml}}）"
    )
    return zh, en


def legacy_reinstall_error(path: Path) -> tuple[str, str]:
    """Return ``(zh, en)`` message refusing installation into an existing legacy ``tool.yaml`` dir."""
    en = (
        f"{path}: {LEGACY_PACK_FORMAT}: a legacy tool.yaml pack still exists at this path; "
        "delete the legacy pack first before installing or registering a new pack"
    )
    zh = (
        f"{path}：{LEGACY_PACK_FORMAT}：该目录仍存在旧版 tool.yaml 工具包，"
        "请先删除旧包后再安装或注册新包"
    )
    return zh, en


def _is_ignored_dir_name(name: str) -> bool:
    return not name or name.startswith((".", "_")) or ".tmp-" in name


def _sorted_children(root: Path) -> list[Path]:
    if not os.path.isdir(root):
        return []
    try:
        names = sorted(os.listdir(root))
    except OSError:
        return []
    return [root / n for n in names]


def _walk_pack_entries(root: Path) -> tuple[list[str], list[Path]]:
    """Walk *root* using ``os.listdir`` (blockbuster-safe) collecting symlinks and ``*.py`` files."""
    links: list[str] = []
    py_files: list[Path] = []
    stack: list[tuple[Path, int]] = [(root, 0)]
    while stack:
        current, depth = stack.pop()
        if depth > _MAX_SCAN_DEPTH:
            continue
        for entry in _sorted_children(current):
            rel = entry.relative_to(root)
            if is_link_or_junction(entry):
                links.append(str(rel))
                continue
            if entry.is_dir():
                stack.append((entry, depth + 1))
            elif entry.suffix == ".py":
                py_files.append(rel)
    return sorted(links), sorted(py_files)


def _pack_symlinks(root: Path) -> list[str]:
    return _walk_pack_entries(root)[0]


def _suite_tool_names(suite_dir: Path) -> list[str]:
    tools_root = suite_dir / "tools"
    if not tools_root.is_dir() or is_link_or_junction(tools_root):
        return []
    return [
        p.name for p in _sorted_children(tools_root)
        if p.is_dir() and not is_link_or_junction(p) and not _is_ignored_dir_name(p.name)
    ]


def resolve_suite_dir(src: Path) -> tuple[Path | None, str | None, str | None]:
    """Resolve *src* (``<suite>/<version>`` or single-version ``<suite>``) to ``suite_dir``."""
    if is_legacy_pack_dir(src):
        return None, *legacy_pack_error(src)
    if (src / SUITE_FILENAME).is_file():
        if is_legacy_pack_dir(src.parent):
            return None, *legacy_reinstall_error(src.parent)
        return src, None, None
    children = [p for p in _sorted_children(src) if not _is_ignored_dir_name(p.name) and p.is_dir()]
    for child in children:
        if not is_link_or_junction(child) and is_legacy_pack_dir(child):
            return None, *legacy_pack_error(child)
    matches = [c for c in children if not is_link_or_junction(c) and (c / SUITE_FILENAME).is_file()]
    if len(matches) == 1:
        return matches[0], None, None
    if len(matches) > 1:
        return (
            None,
            "文件夹下有多个版本目录，请直接指定具体的 <suite>/<version> 目录",
            "folder contains multiple version directories; specify the exact <suite>/<version> directory",
        )
    return None, "文件夹里没有 suite.yml", "the folder has no suite.yml"


def has_draft_manifest(draft_dir: Path) -> bool:
    """Return True when *draft_dir* holds a suite.yml and at least one tools/<tool>/meta.yml."""
    if not draft_dir.is_dir() or is_link_or_junction(draft_dir):
        return False
    suite_dir, _, _ = resolve_suite_dir(draft_dir)
    if suite_dir is None:
        return False
    tools_root = suite_dir / "tools"
    if not tools_root.is_dir() or is_link_or_junction(tools_root):
        return False
    return any(
        p.is_dir() and not is_link_or_junction(p) and (p / META_FILENAME).is_file()
        for p in _sorted_children(tools_root)
    )


def _hooks_refusal(d: Path, origin: str, hooks: list[str]) -> str:
    return (
        f"{d}: a {origin} toolpack must not contain hooks.py, found {hooks}. "
        "How it runs is the `run:` section of meta.yml (see service/packs/schema.py); "
        "hooks.py would run in the service process before any gate could look at it."
    )


def validate_draft_pack(pack_dir: Path, *, origin: str = "workspace") -> tuple[tuple[str, ...], int]:
    """Collect all static structural, declaration, template and carrier errors for a draft pack."""
    from . import loader as pack_loader

    origin_lit = cast(Literal["builtin", "user", "workspace"], origin)
    src = Path(pack_dir).resolve()
    suite_dir, _, err_en = resolve_suite_dir(src)
    if suite_dir is None:
        return (err_en or f"{src}: no {SUITE_FILENAME}",), 0
    hooks, misplaced = python_file_violations(suite_dir)
    if hooks:
        return (_hooks_refusal(suite_dir, origin, hooks),), 0

    errors: list[str] = []
    links = _pack_symlinks(suite_dir)
    if links:
        errors.append(f"{suite_dir}: a tool pack may not contain symbolic links: {', '.join(links)}")
    if misplaced:
        errors.append(
            f"{suite_dir}: Python files in a {origin} toolpack belong under tools/<tool>/scripts/ or checks/, "
            f"found {misplaced}. A script there runs only as a subprocess inside the sandbox; "
            f"the registry never imports it.",
        )

    overflow = 0
    try:
        loaded = pack_loader.load_suite(suite_dir, origin=origin_lit, strict=True)
        if not loaded and not _suite_tool_names(suite_dir):
            errors.append(f"{suite_dir}: no tools/<tool>/{META_FILENAME} found")
    except ToolpackError as exc:
        overflow += _record_toolpack_error(errors, exc)
    return bound_static_errors(errors, base_overflow=overflow)


def pack_suite_dir(spec: Any) -> Path | None:
    """Return the suite directory recorded on ``spec.pack``, or None if absent."""
    pack = getattr(spec, "pack", None)
    suite_dir = getattr(pack, "suite_dir", None) if pack is not None else None
    return Path(suite_dir) if suite_dir is not None else None


def pack_tool_dir(spec: Any) -> Path | None:
    """Return the tool directory recorded on ``spec.pack``, or None if absent."""
    pack = getattr(spec, "pack", None)
    tool_dir = getattr(pack, "tool_dir", None) if pack is not None else None
    return Path(tool_dir) if tool_dir is not None else None


def _iter_suite_candidates(packs_dir: Path) -> list[Path]:
    if not packs_dir.is_dir() or is_link_or_junction(packs_dir):
        return []
    out: list[Path] = []
    for suite_root in _sorted_children(packs_dir):
        if _is_ignored_dir_name(suite_root.name) or is_link_or_junction(suite_root) or not suite_root.is_dir():
            continue
        if is_legacy_pack_dir(suite_root):
            continue
        for ver_dir in _sorted_children(suite_root):
            if _is_ignored_dir_name(ver_dir.name) or is_link_or_junction(ver_dir) or not ver_dir.is_dir():
                continue
            if (ver_dir / SUITE_FILENAME).is_file():
                out.append(ver_dir)
    return out


def find_user_pack_dirs(packs_dir: Path | str, name: str) -> list[Path]:
    """Return all ``<suite>/<version>`` suite dirs beneath *packs_dir* declaring tool *name*."""
    if not isinstance(name, str) or not _NAME_RE.match(name):
        return []
    root = Path(packs_dir)
    return [
        sdir for sdir in _iter_suite_candidates(root)
        if not is_link_or_junction(sdir / "tools" / name) and (sdir / "tools" / name / META_FILENAME).is_file()
    ]


def find_user_pack_dir(packs_dir: Path | str, name: str) -> Path | None:
    """Locate the installed suite directory for tool *name* beneath *packs_dir*, or None."""
    matches = find_user_pack_dirs(packs_dir, name)
    return matches[0] if len(matches) == 1 else None


def _is_safe_pack_component(part: str) -> bool:
    return (
        bool(part)
        and part not in (".", "..")
        and ".." not in part
        and "/" not in part
        and "\\" not in part
        and "\x00" not in part
    )


def inspect_legacy_conflict(packs_dir: Path, suite_id: str, tool_names: list[str]) -> tuple[str, str] | None:
    """Return ``(zh, en)`` refusal when target suite or tool dir is a legacy ``tool.yaml`` dir or symlink."""
    for cand in dict.fromkeys([packs_dir / suite_id, *(packs_dir / n for n in tool_names)]):
        if is_legacy_pack_dir(cand):
            return legacy_reinstall_error(cand)
        if is_link_or_junction(cand):
            return (f"目标工具包目录 {cand} 是符号链接，无法安装", f"target pack directory {cand} is a symlink")
    return None


def check_install_target(packs: Path, suite_id: str, version: str, name: str) -> tuple[Path, Path]:
    """Validate and return ``(suite_parent, target_version_dir)`` for ``user_packs.install``."""
    if not _is_safe_pack_component(suite_id) or not _is_safe_pack_component(version):
        raise ToolpackError(f"invalid suite/version identifier: {suite_id!r}/{version!r}")
    suite_parent = packs / suite_id
    if is_link_or_junction(suite_parent):
        raise ToolpackError(f"{suite_parent}: target pack directory must not be a symlink")
    if is_legacy_pack_dir(suite_parent):
        raise ToolpackError(legacy_reinstall_error(suite_parent)[1])
    if name != suite_id and is_legacy_pack_dir(packs / name):
        raise ToolpackError(legacy_reinstall_error(packs / name)[1])
    target = suite_parent / version
    if is_link_or_junction(target):
        raise ToolpackError(f"{target}: target version directory must not be a symlink")
    if not is_within(packs, suite_parent) or not is_within(packs, target):
        raise ToolpackError(f"{target}: target pack path escapes {packs}")
    return suite_parent, target


def _relative_pack_parts(packs_raw: Path, packs_real: Path, target_raw: Path) -> tuple[str, ...]:
    if ".." in target_raw.parts or "\x00" in str(target_raw):
        raise ValueError(f"pack path {target_raw} must not contain '..'")
    for base in (packs_raw, packs_real):
        if target_raw.is_absolute() != base.is_absolute():
            continue
        base_s, target_s = str(base), str(target_raw)
        if not base.is_absolute():
            base_s, target_s = os.path.abspath(base), os.path.abspath(target_raw)
        if str_within(base_s, target_s):
            return Path(target_s).relative_to(base_s).parts
    raise ValueError(f"pack path {target_raw} is outside {packs_real}")


def validate_removable_pack_dir(
    packs_dir: Path | str,
    target: Path | str,
    *,
    allow_suite_root: bool = False,
) -> Path:
    """Validate *target* is a real (non-symlink) pack directory strictly beneath *packs_dir*."""
    packs_raw = Path(packs_dir)
    if is_link_or_junction(packs_raw) or not packs_raw.is_dir():
        raise ValueError(f"packs root {packs_raw} is missing or a symlink")
    packs_real = packs_raw.resolve()
    parts = _relative_pack_parts(packs_raw, packs_real, Path(target))
    min_depth = 1 if allow_suite_root else 2
    if not (min_depth <= len(parts) <= 2) or not all(_is_safe_pack_component(p) for p in parts):
        raise ValueError(f"pack path {target} has invalid suite/version components")
    cur = packs_real
    for part in parts:
        cur = cur / part
        if is_link_or_junction(cur):
            raise ValueError(f"refusing to remove symlinked pack directory {cur}")
        if not cur.is_dir():
            raise FileNotFoundError(str(cur))
    if cur.resolve() != cur or not is_within(packs_real, cur) or cur == packs_real:
        raise ValueError(f"pack path {cur} escapes {packs_real}")
    return cur


def resolve_removable_pack_dir(
    packs_dir: Path | str,
    name: str,
    *,
    target_dir: Path | str | None = None,
) -> tuple[Path, list[str]]:
    """Resolve a registry-recorded removable directory (version dir or invalid root) without name fallback."""
    if not isinstance(name, str) or not name or ".." in name or "\\" in name or "\x00" in name or name in (".", ".."):
        raise ValueError(f"invalid pack identifier {name!r}")
    root = Path(packs_dir)
    if not root.is_dir():
        raise FileNotFoundError(name)
    u_tools, _invalid, invalid_roots = scan_packs_root(root, origin="user")
    if target_dir is not None:
        recorded_invalid = {os.path.normpath(p) for p in invalid_roots.values()}
        is_inv_target = os.path.normpath(str(target_dir)) in recorded_invalid
        target = validate_removable_pack_dir(root, target_dir, allow_suite_root=is_inv_target)
        valid_dirs = {d.resolve() for s in u_tools.values() if (d := pack_suite_dir(s)) is not None}
        if not is_inv_target and target not in valid_dirs:
            raise FileNotFoundError(name)
    elif name in invalid_roots:
        target = validate_removable_pack_dir(root, invalid_roots[name], allow_suite_root=True)
    else:
        spec = u_tools.get(name)
        suite_dir = pack_suite_dir(spec) if spec is not None else None
        if suite_dir is None:
            raise FileNotFoundError(name)
        target = validate_removable_pack_dir(root, suite_dir, allow_suite_root=False)
    tool_names = sorted(t for t in {name, *_suite_tool_names(target)} if _NAME_RE.match(t))
    return target, tool_names


def list_pack_tool_names(packs_dir: Path | str, *, limit: int | None = None) -> list[str]:
    """Return sorted tool names declared across suite directories under *packs_dir*."""
    found: set[str] = set()
    for sdir in _iter_suite_candidates(Path(packs_dir)):
        for tname in _suite_tool_names(sdir):
            if (sdir / "tools" / tname / META_FILENAME).is_file():
                found.add(tname)
    ordered = sorted(found)
    return ordered[:limit] if limit is not None else ordered


def _check_suite_containment(suite_dir: Path, root: Path, origin: str) -> Path:
    root_resolved = root.resolve()
    if suite_dir.is_symlink() or suite_dir.parent.is_symlink():
        raise ToolpackError(f"{origin} toolpack {suite_dir.name!r} resolves outside {root_resolved}")
    resolved = suite_dir.resolve()
    expected = root_resolved / suite_dir.parent.name / suite_dir.name
    if resolved != expected or resolved == root_resolved or not is_within(root_resolved, resolved):
        raise ToolpackError(f"{origin} toolpack {suite_dir.name!r} resolves outside {root_resolved}")
    return resolved


def _check_workspace_shadow(root_resolved: Path, name: str, allow_user_shadow: frozenset[str]) -> None:
    from ..tool_settings import session_registry_root, user_packs_dir

    workspace = root_resolved.parents[len(_DRAFT_PARTS) - 1]
    session = session_registry_root(workspace)
    smoke_ws = _SMOKE_SHADOW_WORKSPACE.get()
    in_smoke_ws = smoke_ws is not None and workspace == smoke_ws
    if in_smoke_ws or name in allow_user_shadow:
        return
    if find_user_pack_dir(user_packs_dir(session), name) is not None:
        raise ToolpackError(
            f"workspace toolpack {name!r} would shadow the pack registered in "
            f"settings under the same name; delete the draft, pick another name, "
            f"or trial-run the draft with draft_tools=['{name}'] (edit_workflow / "
            f"run_workflow(action='start', ..., draft_tools=['{name}'], wait=true)) "
            f"and overwrite via register_toolpack(path='{WORKSPACE_SUBDIR}/{name}', replace=True) "
            f"(if the workspace folder is only a partial edit, remove it and call "
            f"register_toolpack(path='{WORKSPACE_SUBDIR}/{name}', action='reopen') to move "
            f"the registered pack back for editing)",
        )


def load_unreviewed_suite(
    suite_dir: Path,
    *,
    root: Path,
    origin: str,
    strict: bool = False,
    allow_user_shadow: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Load one user/workspace ``<suite>/<version>`` directory via ``service/packs`` with admission checks."""
    from ..specs import TOOL_SPECS
    from . import loader as pack_loader

    origin_lit = cast(Literal["builtin", "user", "workspace"], origin)
    root_resolved = root.resolve()
    resolved = _check_suite_containment(suite_dir, root_resolved, origin)
    if (resolved / "tool.yaml").is_file():
        raise ToolpackError(legacy_pack_error(resolved)[1])
    links = _pack_symlinks(resolved)
    if links:
        raise ToolpackError(f"{resolved}: a tool pack may not contain symbolic links: {', '.join(links)}")
    hooks, misplaced = python_file_violations(resolved)
    if hooks:
        raise ToolpackError(_hooks_refusal(resolved, origin, hooks))
    if misplaced:
        raise ToolpackError(
            f"{resolved}: Python files in a {origin} toolpack belong under tools/<tool>/scripts/ or checks/, "
            f"found {misplaced}. A script there runs only as a subprocess inside the sandbox; "
            f"the registry never imports it.",
        )
    loaded = pack_loader.load_suite(resolved, origin=origin_lit, strict=strict, packs_root=root_resolved)
    if not loaded and not _suite_tool_names(resolved):
        raise ToolpackError(f"{resolved}: no tools/<tool>/{META_FILENAME} found")
    out: dict[str, Any] = {}
    for name, spec in loaded.items():
        if name in TOOL_SPECS and TOOL_SPECS[name].origin != "workspace":
            raise ToolpackError(
                f"{origin} toolpack {name!r} would shadow the registered tool of the same name; pick another name",
            )
        if origin == "workspace":
            _check_workspace_shadow(root_resolved, name, allow_user_shadow)
        if origin == "user":
            spec = dataclasses.replace(spec, registry_root=str(root_resolved.parent))
        out[name] = spec
    return out


def _suite_tools_valid(suite_dir: Path, *, origin: str) -> bool:
    from ..specs import TOOL_SPECS

    tools_root = suite_dir / "tools"
    if not tools_root.is_dir() or tools_root.is_symlink():
        return False
    tool_names = _suite_tool_names(suite_dir)
    if not tool_names:
        return False
    for name in tool_names:
        tdir = tools_root / name
        meta_path = tdir / META_FILENAME
        if not meta_path.is_file() or meta_path.is_symlink():
            return False
        if (tdir / "hooks.py").exists() or (tdir / "hooks.py").is_symlink():
            return False
        if name in TOOL_SPECS and TOOL_SPECS[name].origin != "workspace":
            return False
    return True


def is_registered_suite_dir(suite_dir: Path, *, origin: str) -> bool:
    """Return True iff *suite_dir* is a valid ``<root>/<suite>/<version>`` suite root."""
    import yaml

    from . import schema as pack_schema

    suite_yml = suite_dir / SUITE_FILENAME
    if not suite_yml.is_file() or suite_yml.is_symlink() or (suite_dir / "tool.yaml").exists():
        return False
    try:
        suite_data = yaml.safe_load(suite_yml.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return False
    if not isinstance(suite_data, dict) or pack_schema.suite_problems(suite_data):
        return False
    if suite_data.get("id") != suite_dir.parent.name or str(suite_data.get("version")) != suite_dir.name:
        return False
    return _suite_tools_valid(suite_dir, origin=origin)


def _iter_root_entries(root: Path) -> list[tuple[str, Path, str]]:
    if not root.is_dir():
        return []
    entries: list[tuple[str, Path, str]] = []
    for entry in _sorted_children(root):
        if _is_ignored_dir_name(entry.name):
            continue
        if is_link_or_junction(entry):
            entries.append((entry.name, entry, "symlink"))
        elif not entry.is_dir():
            continue
        elif is_legacy_pack_dir(entry):
            entries.append((entry.name, entry, "legacy"))
        elif (entry / SUITE_FILENAME).is_file():
            entries.append((entry.name, entry, "flat_suite"))
        else:
            _collect_version_entries(entry, entries)
    return entries


def _collect_version_entries(suite_root: Path, entries: list[tuple[str, Path, str]]) -> None:
    vers = [p for p in _sorted_children(suite_root) if not _is_ignored_dir_name(p.name)]
    found = False
    for ver in vers:
        key = f"{suite_root.name}/{ver.name}"
        if is_link_or_junction(ver):
            entries.append((key, ver, "symlink"))
            found = True
        elif ver.is_dir():
            found = True
            kind = "legacy" if is_legacy_pack_dir(ver) else (
                "suite" if (ver / SUITE_FILENAME).is_file() else "missing_suite"
            )
            entries.append((key, ver, kind))
    if not found:
        entries.append((suite_root.name, suite_root, "empty"))


def _invalid_keys_for_suite(suite_dir: Path, fallback_key: str) -> list[str]:
    names = _suite_tool_names(suite_dir)
    return names if names else [fallback_key]


def _record_entry_error(
    key: str, path: Path, msg: str, invalid: dict[str, str], invalid_roots: dict[str, str],
) -> None:
    invalid[key] = msg
    invalid_roots[key] = str(path)


def _non_suite_error_message(key: str, path: Path, kind: str, root: Path, origin: str) -> str:
    if kind == "legacy":
        return legacy_pack_error(path)[1]
    if kind == "symlink":
        return f"{origin} toolpack {key!r} resolves outside {root}"
    if kind == "flat_suite":
        return f"{path}: {SUITE_FILENAME} must live under <suite>/<version>/{SUITE_FILENAME}"
    return f"{path}: no {SUITE_FILENAME}"


def scan_packs_root(
    root: Path,
    *,
    origin: str,
    allow_user_shadow: frozenset[str] = frozenset(),
) -> tuple[dict[str, Any], dict[str, str], dict[str, str]]:
    """Scan a user or workspace toolpacks root into ``(tools, invalid, invalid_roots)``."""
    tools: dict[str, Any] = {}
    invalid: dict[str, str] = {}
    invalid_roots: dict[str, str] = {}
    seen_suites: dict[str, Path] = {}
    for key, path, kind in _iter_root_entries(root):
        if kind != "suite":
            _record_entry_error(
                key, path, _non_suite_error_message(key, path, kind, root, origin),
                invalid, invalid_roots,
            )
            continue
        try:
            loaded = load_unreviewed_suite(
                path, root=root, origin=origin, strict=False, allow_user_shadow=allow_user_shadow,
            )
        except Exception as exc:  # noqa: BLE001 — untrusted user/workspace pack input
            reason = str(exc) if isinstance(exc, ToolpackError) else f"{type(exc).__name__}: {exc}"
            for k in _invalid_keys_for_suite(path, path.parent.name):
                _record_entry_error(k, path, reason, invalid, invalid_roots)
            continue
        for name, spec in loaded.items():
            if name in seen_suites:
                tools.pop(name, None)
                msg = f"{path}: duplicate {origin} tool {name!r} also declared by {seen_suites[name]}"
                _record_entry_error(name, path, msg, invalid, invalid_roots)
                continue
            seen_suites[name] = path
            tools[name] = spec
    return tools, invalid, invalid_roots


def load_workspace_pack(
    workspace: Path | str,
    name: str,
    *,
    allow_user_shadow: bool = False,
) -> Any | None:
    """Load tool *name* from ``<workspace>/.msryzen/toolpacks/<suite>/<version>/``."""
    return _load_unreviewed_pack(
        Path(workspace).resolve() / WORKSPACE_SUBDIR,
        name,
        origin="workspace",
        allow_user_shadow=allow_user_shadow,
    )


def load_user_pack(packs_dir: Path | str, name: str) -> Any | None:
    """Load tool *name* from ``<packs_dir>/<suite>/<version>/``."""
    return _load_unreviewed_pack(Path(packs_dir).resolve(), name, origin="user")


def _allowed_pack_py(rel: Path, *, is_suite: bool) -> bool:
    if is_suite:
        return (
            (len(rel.parts) >= 4 and rel.parts[0] in ("tools", "skills") and rel.parts[2] == "scripts")
            or (len(rel.parts) >= 2 and rel.parts[0] == "checks")
        )
    return rel.parts[0] == "scripts"


def python_file_violations(d: Path) -> tuple[list[str], list[str]]:
    """(hooks.py files, Python files outside allowed script dirs) under an unreviewed pack directory."""
    is_suite = (d / SUITE_FILENAME).is_file() or (d / "tools").is_dir()
    _, py_files = _walk_pack_entries(d)
    hooks = [str(f) for f in py_files if f.name == "hooks.py"]
    misplaced = [str(f) for f in py_files if f.name != "hooks.py" and not _allowed_pack_py(f, is_suite=is_suite)]
    return hooks, misplaced


@contextmanager
def smoke_workspace(work_root: Path):
    """Allow the isolated staging workspace of ``user_packs.smoke`` to shadow a user pack being replaced."""
    token = _SMOKE_SHADOW_WORKSPACE.set(Path(work_root).resolve())
    try:
        yield
    finally:
        _SMOKE_SHADOW_WORKSPACE.reset(token)


def _load_unreviewed_pack(
    root: Path,
    name: str,
    *,
    origin: str,
    allow_user_shadow: bool = False,
) -> Any | None:
    """Locate and load tool *name* from an unreviewed pack root (user or workspace)."""
    if not isinstance(name, str) or not _NAME_RE.match(name):
        raise ToolpackError(f"{origin} toolpack name {name!r} must match {_NAME_RE.pattern}")
    if not root.is_dir():
        return None
    direct = root / name
    if direct.is_symlink():
        raise ToolpackError(f"{origin} toolpack {name!r} resolves outside {root}")
    if direct.is_dir() and (direct / "tool.yaml").is_file():
        raise ToolpackError(legacy_pack_error(direct)[1])

    matches = [
        sdir for sdir in _iter_suite_candidates(root)
        if (sdir / "tools" / name).exists() or (sdir / "tools" / name).is_symlink()
    ]
    if len(matches) > 1:
        raise ToolpackError(f"{origin} toolpack {name!r} is declared by multiple packs: {matches}")
    if len(matches) == 1:
        shadow = frozenset({name}) if allow_user_shadow else frozenset()
        loaded = load_unreviewed_suite(matches[0], root=root, origin=origin, strict=False, allow_user_shadow=shadow)
        return loaded.get(name)
    if direct.is_dir():
        suite_dir, _, err_en = resolve_suite_dir(direct)
        if suite_dir is None:
            raise ToolpackError(err_en or f"{direct}: no {SUITE_FILENAME}")
        shadow = frozenset({name}) if allow_user_shadow else frozenset()
        loaded = load_unreviewed_suite(suite_dir, root=root, origin=origin, strict=False, allow_user_shadow=shadow)
        return loaded.get(name)
    return None
