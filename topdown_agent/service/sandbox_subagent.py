"""Narrowed sandbox mount scope for the tool-integration sub-agent."""
from __future__ import annotations

import os
import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from topdown_agent.workspace import layout

_TOOL_NAME_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")


@dataclass(frozen=True)
class SubagentMountScope:
    """Active sub-agent write-narrowing target inside a workspace."""

    workspace: str
    tool_name: str


@dataclass(frozen=True)
class WorkspaceMountPlan:
    """Bundled mount tables and emitters delegated from ``sandbox``."""

    ro_prods: list[str]
    rw_subs: list[str]
    deny_mounts: list[tuple[str, bool]]
    scratch_pairs: list[tuple[str, str]]
    tmp_dir: str | None
    empty: str | None
    append_deny: Any
    append_rebinds: Any
    used_fds: set[int] = field(default_factory=set)


_SUBAGENT_SCOPE: ContextVar[SubagentMountScope | None] = ContextVar(
    "subagent_mount_scope", default=None,
)


def _config_error(msg: str) -> ValueError:
    from .sandbox import SandboxConfigError  # avoid import cycle

    return SandboxConfigError(msg)


def validate_tool_name(tool_name: str) -> str:
    """Validate kebab-case draft tool name for sub-agent directory scoping."""
    if not isinstance(tool_name, str) or not tool_name or not _TOOL_NAME_RE.match(tool_name):
        raise _config_error(f"invalid subagent tool_name: {tool_name!r}")
    return tool_name


def current_scope() -> SubagentMountScope | None:
    """Return the active sub-agent mount scope for the current task, if any."""
    return _SUBAGENT_SCOPE.get()


@contextmanager
def narrowed_scope(workspace: str, tool_name: str) -> Iterator[SubagentMountScope]:
    """Bind narrowed sub-agent sandbox mounts for *workspace* and *tool_name*."""
    validate_tool_name(tool_name)
    if not workspace or "\x00" in workspace:
        raise _config_error("subagent workspace path is invalid")
    ws_real = os.path.realpath(os.path.expanduser(workspace))
    scope = SubagentMountScope(workspace=ws_real, tool_name=tool_name)
    token = _SUBAGENT_SCOPE.set(scope)
    try:
        yield scope
    finally:
        _SUBAGENT_SCOPE.reset(token)


def _assert_no_symlink_components(base: Path, rel_parts: tuple[str, ...]) -> Path:
    cur = base
    for part in rel_parts:
        cur = cur / part
        if os.path.islink(cur):
            raise _config_error(f"symlink blocked in subagent mount path: {cur}")
        if os.path.lexists(cur) and (not cur.is_dir() or os.path.realpath(cur) != str(cur)):
            raise _config_error(f"invalid directory component in subagent mount path: {cur}")
    return cur


def _ensure_chain_nofollow(ws_real: Path, rel_parts: tuple[str, ...]) -> Path:
    _assert_no_symlink_components(ws_real, rel_parts)
    cur = ws_real
    for part in rel_parts:
        cur = cur / part
        if os.path.islink(cur):
            raise _config_error(f"symlink blocked in subagent mount path: {cur}")
        if not os.path.lexists(cur):
            try:
                layout.ensure_dir_nofollow(ws_real, cur)
            except OSError as exc:
                raise _config_error(str(exc)) from exc
        if os.path.islink(cur) or not cur.is_dir() or os.path.realpath(cur) != str(cur):
            raise _config_error(f"invalid directory component in subagent mount path: {cur}")
    return cur


def scope_dirs(workspace: str, tool_name: str, *, create: bool = False) -> tuple[Path, Path]:
    """Return validated ``(draft_dir, integ_dir)`` paths inside *workspace*."""
    validate_tool_name(tool_name)
    ws_real = Path(os.path.realpath(os.path.expanduser(workspace)))
    if not ws_real.is_dir():
        raise _config_error(f"workspace directory does not exist: {workspace}")
    draft_rel = (*Path(layout.TOOLPACK_DRAFTS_DIR).parts, tool_name)
    integ_rel = (*Path(layout.INTEGRATIONS_DIR).parts, tool_name)
    resolver = _ensure_chain_nofollow if create else _assert_no_symlink_components
    return resolver(ws_real, draft_rel), resolver(ws_real, integ_rel)


def _require_matching_allow_write(
    allow_write: list[str], norm: Callable[[str], str],
) -> SubagentMountScope | None:
    scope = current_scope()
    if scope is None:
        return None
    if len(allow_write) != 1 or norm(allow_write[0]) != scope.workspace:
        raise _config_error("narrowed subagent scope workspace mismatch")
    return scope


def shell_package_dir(
    workspace: str, shared: str | None, resolver: Any, norm: Callable[[str], str],
) -> str | None:
    """Drop per-session writable package dir when a sub-agent scope is active."""
    scope = current_scope()
    if scope is None:
        return resolver(workspace, shared)
    if norm(workspace) != scope.workspace:
        raise _config_error("narrowed subagent scope workspace mismatch")
    return None


def prepare_lease_inputs(
    allow_write: list[str], package_dir: str | None, norm: Callable[[str], str],
) -> tuple[list[str], str | None]:
    """Normalize lease inputs to the workspace root and pre-create narrowed subdirs."""
    scope = _require_matching_allow_write(allow_write, norm)
    if scope is None:
        return allow_write, package_dir
    scope_dirs(scope.workspace, scope.tool_name, create=True)
    return [scope.workspace], None


def prepare_build_inputs(
    allow_write: list[str], package_dir: str | None, norm: Callable[[str], str],
) -> tuple[list[str], str | None]:
    """Resolve allow_write and package_dir before layout/deny-write expansion."""
    scope = _require_matching_allow_write(allow_write, norm)
    if scope is None:
        if package_dir is not None:
            return list(allow_write) + [package_dir], package_dir
        return allow_write, None
    scope_dirs(scope.workspace, scope.tool_name, create=True)
    return [scope.workspace], None


def cache_root(package_dir: str | None, cwd: str, norm: Callable[[str], str]) -> str:
    """Use ephemeral ``/tmp`` for caches inside narrowed sub-agent sandboxes."""
    if current_scope() is not None:
        return "/tmp"
    return norm(package_dir if package_dir is not None else cwd)


def rebind_key(path: str) -> tuple[str, str]:
    """Return the secondary bind-fd key for *path*."""
    return ("rebind", path)


def take_bind_fd(bind_fds: dict[Any, int], key: Any, used_fds: set[int] | None) -> int:
    """Claim an unused bind descriptor for *key*, refusing missing or duplicate fds."""
    if key not in bind_fds:
        raise _config_error(f"missing demo bind descriptor for {key!r}")
    fd = bind_fds[key]
    if used_fds is not None:
        if fd in used_fds:
            raise _config_error(f"duplicate demo bind descriptor {fd} for {key!r}")
        used_fds.add(fd)
    return fd


def append_workspace_mounts(
    argv: list[str],
    allowed: list[str],
    bind_fds: dict[Any, int] | None,
    plan: WorkspaceMountPlan,
) -> None:
    """Emit workspace, deny-write, and writable subdir binds for the sandbox."""
    scope = current_scope()
    if scope is None:
        for p in allowed:
            if bind_fds is not None:
                argv += ["--bind-fd", str(take_bind_fd(bind_fds, p, plan.used_fds)), p]
            else:
                argv += ["--bind", p, p]
        plan.append_deny(argv, plan.deny_mounts, plan.ro_prods, plan.empty)
        plan.append_rebinds(argv, plan.rw_subs, plan.scratch_pairs, plan.tmp_dir, bind_fds, plan.used_fds)
        return

    draft_dir, integ_dir = scope_dirs(scope.workspace, scope.tool_name, create=True)
    if any(p != scope.workspace for p in allowed):
        raise _config_error("narrowed subagent scope workspace mismatch")
    for p in allowed:
        if bind_fds is not None:
            argv += ["--ro-bind-fd", str(take_bind_fd(bind_fds, p, plan.used_fds)), p]
        else:
            argv += ["--ro-bind", p, p]
    plan.append_deny(argv, plan.deny_mounts, plan.ro_prods, plan.empty)
    plan.append_rebinds(argv, [], plan.scratch_pairs, plan.tmp_dir, bind_fds, plan.used_fds)
    argv += ["--bind", str(draft_dir), str(draft_dir), "--bind", str(integ_dir), str(integ_dir)]
