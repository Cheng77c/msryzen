"""Which tools a thread can see, and whether each can run here.

Every consumer that used to read TOOL_SPECS directly — the DAG runner, the
template loader, semantic preflight, the /api/tools endpoint — asks this module
instead, so a pack the agent wrote into its workspace is visible to the one
thread that owns it and to nobody else.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Mapping

from . import tool_settings, toolpacks
from topdown_agent.path_bounds import is_within
from .pack_check import Availability, check_environment
from .specs import TOOL_SPECS
from .toolpacks import (
    WORKSPACE_SUBDIR,
    format_static_errors,
    validate_draft_pack,
)

Locator = Callable[[Any], "tuple[str, str | None]"]


def default_locator(spec: Any) -> tuple[str, str | None]:
    """Where a spec says its program is, with no deployment overrides.

    ONLY for checks made before a pack is registered ("not registered yet, so
    all there is to look at is the default"). It ignores tool_service.toml and
    `launcher = wine`, so it misreports tools the product runs fine. Every
    other entry asks `tool_status` (which uses `ToolService.locate`).
    """
    return spec.default_binary, spec.launcher


@dataclass(frozen=True)
class RegistryView:
    # enabled tools: every existing consumer sees only these
    tools: dict[str, Any]
    # workspace / user pack directory name -> why the loader refused it
    invalid: dict[str, str]
    # global tools switched off in settings (tool management §2.2)
    disabled: dict[str, Any] = field(default_factory=dict)
    # the directory each refused pack actually sits in. A pack with no spec has
    # no origin to report, and guessing it from "is there a user pack by that
    # name" got it exactly backwards for the case that matters: a workspace
    # draft that fails to load BECAUSE a registered pack already has its name.
    invalid_roots: dict[str, str] = field(default_factory=dict)


def is_pack_dir(d: Path) -> bool:
    """A directory that may hold a pack: not hidden or private, not a copy in flight."""
    return d.is_dir() and not d.name.startswith((".", "_")) and ".tmp-" not in d.name


def view(workspace: str | Path | None, *, draft_tools: tuple[str, ...] | list[str] = ()) -> RegistryView:
    """The global registry (builtin packs + user packs) plus the workspace's own packs.

    Sync (scans directories, reads YAML): call through asyncio.to_thread.
    A pack that fails to load is reported in `invalid`, never silently
    skipped — "malformed" must not read as "absent". Tools switched off in
    settings move to `disabled`; workspace packs are not under global management.
    """
    tools: dict[str, Any] = dict(TOOL_SPECS)
    base = tool_settings.registry_root()
    packs = tool_settings.user_packs_dir(base)
    u_tools, invalid, roots = toolpacks.scan_packs_root(packs, origin="user")
    tools.update(u_tools)
    disabled = {n: tools.pop(n) for n in sorted(tool_settings.read_disabled(base)) if n in tools}
    if workspace is not None:
        session = tool_settings.session_registry_root(workspace)
        if session is not None:
            session_packs = tool_settings.user_packs_dir(session)
            s_tools, s_inv, s_roots = toolpacks.scan_packs_root(session_packs, origin="user")
            invalid.update(s_inv)
            roots.update(s_roots)
            for name, spec in s_tools.items():
                tools[name] = spec
                disabled.pop(name, None)
                invalid.pop(name, None)
            disabled.update({n: tools.pop(n) for n in sorted(tool_settings.read_disabled(session))
                             if n in s_tools})
        draft_set = frozenset(
            n for n in draft_tools if isinstance(n, str) and n and n not in disabled and n not in TOOL_SPECS
        )
        w_tools, w_inv, w_roots = toolpacks.scan_packs_root(
            Path(workspace) / WORKSPACE_SUBDIR, origin="workspace", allow_user_shadow=draft_set,
        )
        tools.update(w_tools)
        invalid.update(w_inv)
        roots.update(w_roots)
    return RegistryView(tools=tools, invalid=invalid, disabled=disabled, invalid_roots=roots)


def validate_workspace_drafts(workspace: str | Path, v: RegistryView) -> RegistryView:
    """Validate workspace drafts strictly, moving or expanding failing drafts into `v.invalid`."""
    tools = getattr(v, "tools", None)
    if not isinstance(tools, dict):
        return v
    ws_path = Path(workspace).resolve()
    draft_root = ws_path / WORKSPACE_SUBDIR
    invalid = getattr(v, "invalid", None)
    roots = getattr(v, "invalid_roots", None)

    candidates: dict[str, Path] = {}
    for name, spec in list(tools.items()):
        if getattr(spec, "origin", None) != "workspace":
            continue
        suite_dir = toolpacks.pack_suite_dir(spec)
        if suite_dir is not None and (suite_dir / toolpacks.SUITE_FILENAME).is_file():
            candidates[name] = suite_dir
    if isinstance(invalid, dict):
        for name, reason in list(invalid.items()):
            reason_s = str(reason)
            if name in candidates or "would shadow" in reason_s or toolpacks.LEGACY_PACK_FORMAT in reason_s:
                continue
            raw_root = roots.get(name) if isinstance(roots, dict) else None
            if not raw_root or not is_within(draft_root, raw_root):
                continue
            suite_dir, _, _ = toolpacks.resolve_suite_dir(Path(raw_root))
            if suite_dir is None or toolpacks.python_file_violations(suite_dir)[0]:
                continue
            candidates[name] = suite_dir

    for name, suite_dir in candidates.items():
        kept, overflow = validate_draft_pack(suite_dir, origin="workspace")
        if not kept:
            continue
        tools.pop(name, None)
        if isinstance(invalid, dict):
            invalid[name] = format_static_errors(kept, overflow=overflow)
        if isinstance(roots, dict):
            roots[name] = str(suite_dir)
    return v


def draft_view(workspace: str | Path | None, *, draft_tools: tuple[str, ...] | list[str] = ()) -> RegistryView:
    """Like `view(workspace)`, plus draft-only static binding & dangling checks."""
    v = view(workspace, **({"draft_tools": draft_tools} if draft_tools else {}))
    if workspace is not None:
        validate_workspace_drafts(workspace, v)
    return v


def availability(spec: Any, locate: Locator) -> Availability:
    """Whether `spec` can start with the program `locate` names.

    When `locate` is `ToolService.locate`, the service's own `supply` says where
    the program comes from, and a source that is itself the problem (not in the
    package and not found, or found but unusable: no Java, wrong version, no
    license) answers here — so every entry that asks, asks the same thing.
    """
    owner = getattr(locate, "__self__", None)
    supply = getattr(owner, "supply", None)
    if not callable(supply):
        binary, launcher = locate(spec)
        return check_environment(binary, launcher)
    sup = supply(spec)
    if sup.state == "unverified":              # the scan has not said: not missing, not usable yet
        return Availability(False, (sup.reason or "",), False, None, sup.state, sup.reason_code,
                            located=sup.located)
    if sup.state in ("missing", "broken", "unconfirmed"):
        return Availability(False, (sup.reason or "",), True, sup.state, sup.state, sup.reason_code)
    a = check_environment(sup.binary, sup.launcher)
    return replace(a, source=sup.state if a.available or not a.verified else "missing",
                   state=None if a.available or not a.verified else "missing",
                   note=sup.reason if getattr(sup, "reason_code", None) == "SAC_MAY_AFFECT" else None)


def revision(v: RegistryView, availability: Mapping[str, str] | None = None) -> str:
    """Changes whenever the set of tools, their versions, their params or the disabled set change.

    `availability` ({tool: state}, from `tool_status.revision`) also folds in
    whether each tool can run here, so installing a program changes it too.
    """
    h = hashlib.sha256()
    for name in sorted(v.tools):
        s = v.tools[name]
        h.update(f"{name}\0{s.version}\0{s.origin}\0{','.join(sorted(s.param_defs))}\n".encode())
    for name in sorted(v.disabled):
        s = v.disabled[name]
        h.update(f"-{name}\0{s.version}\0{s.origin}\n".encode())
    for name in sorted(v.invalid):
        h.update(f"!{name}\0{v.invalid[name]}\n".encode())
    for name in sorted(availability or ()):
        h.update(f"?{name}\0{availability[name]}\n".encode())
    return h.hexdigest()[:16]
