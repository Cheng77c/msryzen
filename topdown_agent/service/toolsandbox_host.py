"""Core path boundary policy and host-side read/write validation helpers for toolsandbox."""
from __future__ import annotations

import errno
import hmac
import json
import logging
import os
import re
import secrets
import stat
import threading
from collections.abc import Iterable, Iterator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from ..common.jsonio import dumps as json_dumps
from ..config import settings
from ..path_bounds import is_link_or_junction, str_within, strip_win_prefix
from ..platform_layer import fd as fd_helpers
from ..workspace.paths import PathResolutionError, is_registered_read_path, resolve_host, workspace_registered_roots
from . import beneath_io, sandbox, tool_settings

PLATFORM_SYMLINKS_FILE, _SYMLINK_HMAC_FILE = "platform-symlinks.json", "platform-symlinks.hmac"
_HMAC_WRITE_FLAGS = os.O_WRONLY | os.O_CREAT | os.O_EXCL
_ESCAPE_READ_MSG = "output read refused: symlink escapes output directory"
_SYSTEM_RO = ("/usr", "/lib", "/lib64", "/bin", "/sbin", "/etc/ld.so.cache",
              "/etc/ld.so.conf", "/etc/ld.so.conf.d", "/etc/alternatives")


class ProgramLocationRefused(RuntimeError):
    """The tool's program sits where the sandbox must not reach. Never bound, never run."""


_NOFOLLOW, _UNSET = getattr(os, "O_NOFOLLOW", 0), object()
_ELOOP_ERRNOS = (errno.ELOOP, errno.ENOTDIR, getattr(os, "EMLINK", -1))
_HMAC_WARNED: set[tuple[str, str]] = set()
_DEGRADED_LOCK, _DEGRADED_LEDGER = threading.Lock(), {}


def _warn_hmac(kind: str, path: object, msg: str) -> None:
    with _DEGRADED_LOCK:
        if (k := (kind, str(path))) not in _HMAC_WARNED:
            _HMAC_WARNED.add(k)
            logging.getLogger(__name__).warning(msg, path)


@dataclass(frozen=True, slots=True)
class _ExecPolicy:
    """Resolved path policy boundaries for one sandbox launch check."""
    protected: tuple[str, ...]
    home: str | None
    ws_root: str | None
    etc_real: str
    opt_roots: tuple[str, ...]
    pack_real: str | None
    backend: tuple[str, ...]
    extra_exec: tuple[str, ...]
    own_ws_real: str | None = None
    pack_ancestors: tuple[str, ...] = ()
    out_real: str | None = None


@dataclass(frozen=True, slots=True)
class _PathScope:
    """Mode flags controlling path validation exceptions."""
    allow_own_ws: bool = False
    allow_shared: bool = False
    allow_pack: bool = True
    allow_dev_shm: bool = False
    sock: bool = False
    allow_other_ws: bool = False
    allow_source: bool = False


_RO_SCOPE, _DEV_SHM_SCOPE = _PathScope(), _PathScope(allow_dev_shm=True)
_INPUT_SCOPE = _PathScope(allow_own_ws=True, allow_shared=True)
_HOST_OUTPUT_SCOPE = _PathScope(allow_own_ws=True, allow_pack=False, allow_dev_shm=True)
_SOURCE_DENY_ROOTS = frozenset(sandbox._expand_deny_read(list(sandbox.DEFAULT_DENY_READ_SOURCE)))


@dataclass(frozen=True, slots=True)
class HostPathPolicy:
    """Host-side path validation policy combining sandbox boundaries with registered roots."""
    exec_policy: _ExecPolicy
    registered_roots: tuple[str, ...] = ()
    isolate_sessions: bool = True


def _within(path: str, root: str) -> bool:
    return str_within(root, path)

def _system(path: str) -> bool:
    return any(_within(path, os.path.realpath(p)) or _within(path, p) for p in _SYSTEM_RO)

def _too_wide(path: str) -> bool:
    return path == "/" or (len(Path(path).parts) <= 2 and not _system(path))

def _reason_label(reason: str) -> str:
    return "cross-session workspace path" if reason == "thread workspace root" else reason


@contextmanager
def _refuse_link_error(msg: str, errnos: tuple[int, ...] = _ELOOP_ERRNOS) -> Iterator[None]:
    try:
        yield
    except (beneath_io.BeneathPathError, OSError) as exc:
        if isinstance(exc, OSError) and exc.errno not in errnos:
            raise
        raise ProgramLocationRefused(msg) from exc


def _extra_ancestors(cand: str, protected: tuple[str, ...], *roots: str | Path | None) -> tuple[str, ...]:
    core = sandbox.core_protected_set(writable_roots=(cand, *roots))
    return tuple(p for p in protected if p not in core and _within(cand, p) and p != cand)


def _in_shared_workspace_dir(cand: str, policy: _ExecPolicy) -> bool:
    return policy.ws_root is not None and any(
        cand != (s := os.path.join(policy.ws_root, n)) and _within(cand, s) for n in sandbox.THREAD_WORKSPACE_SHARED)


def _ws_refuse_reason(cand: str, policy: _ExecPolicy, scope: _PathScope) -> str | None:
    if (ws := policy.ws_root) is None or scope.allow_other_ws:
        return None
    pr = policy.pack_real
    if ((scope.allow_pack and pr and not _within(ws, pr) and _within(cand, pr))
            or (scope.allow_own_ws and policy.own_ws_real and _within(cand, policy.own_ws_real))
            or (scope.allow_shared and _in_shared_workspace_dir(cand, policy))):
        return None
    return "thread workspace root" if (_within(cand, ws) or _within(ws, cand)) else None


def _hard_refuse_reason(cand: str, policy: _ExecPolicy, *, wide: bool, scope: _PathScope = _RO_SCOPE) -> str | None:
    base_prot = (tuple(p for p in policy.protected if p not in _SOURCE_DENY_ROOTS)
                 if scope.allow_source else policy.protected)
    prot: Iterable[str] = base_prot
    if scope.allow_pack and policy.pack_real is not None and _within(cand, policy.pack_real):
        prot = (p for p in prot if p not in policy.pack_ancestors)
    elif scope.sock and (skip := set(_extra_ancestors(cand, base_prot))):
        prot = (p for p in prot if p not in skip)
    shm = os.path.realpath("/dev/shm")
    if (_within(cand, "/proc") or _within(cand, "/sys")
            or (_within(cand, "/dev") and not (scope.allow_dev_shm and _within(cand, shm) and cand != shm))
            or any(_within(cand, p) for p in prot) or any(_within(d, cand) for d in base_prot)):
        return "protected directory"
    if cand == "/" or (wide and _too_wide(cand)):
        return "too wide"
    if policy.home is not None and _within(policy.home, cand):
        return "user home directory"
    if any(_within(cand, r) for r in ("/etc", policy.etc_real)) and not _system(cand):
        return "non-system /etc path"
    return _ws_refuse_reason(cand, policy, scope)


def _assert_direct_path(raw: str | Path, what: str) -> str:
    s = str(raw).rstrip("/\\") or str(raw)
    real = os.path.realpath(s)
    if not os.path.isabs(s) or ".." in re.split(r"[\\/]", s) or is_link_or_junction(s) or os.path.normpath(s) != real:
        raise ProgramLocationRefused(f"the {what} {raw} cannot run in the sandbox: symlink or invalid path")
    return real


def _base_policy(*, protected: tuple[str, ...] | None = None, home: str | None | object = _UNSET,
                 roots: tuple[Any, ...] = (), ws: Any = None) -> _ExecPolicy:
    prot = sandbox.protected_with_state_ancestors(protected, roots=roots, session=(ws,), err=ProgramLocationRefused)
    home_v: str | None = None if home is _UNSET or home is None else str(home)
    with suppress(OSError, RuntimeError):
        home_v = os.path.realpath(str(Path.home())) if home is _UNSET else home_v
    ws_raw, opt = sandbox.thread_workspace_root(), tuple(dict.fromkeys(("/opt", os.path.realpath("/opt"))))
    return _ExecPolicy(prot, home_v, os.path.realpath(ws_raw) if ws_raw else None, os.path.realpath("/etc"),
                       opt, None, (), ())


def _allowed_roots_for(raw_list: tuple[str, ...] | list[str], base: _ExecPolicy) -> tuple[str, ...]:
    return tuple(dict.fromkeys(
        r for x in raw_list if x and os.path.isabs(p := os.path.expanduser(x))
        and _hard_refuse_reason((r := os.path.realpath(p)), base, wide=True, scope=_DEV_SHM_SCOPE) is None))


def _refuse(reason: str, what: str, program: str) -> None:
    if reason == "protected directory":
        raise ProgramLocationRefused(f"the tool's program {program} is in a protected directory and cannot run "
                                     f"in the sandbox (its {what} is, or holds, a location the sandbox keeps hidden)")
    msgs = {"outside allowlist": "outside the allowed executable locations",
            "inside user home directory": "inside the user home directory (outside the allowed executable locations)",
            "too wide": ("too wide to bind (the root or a whole top-level directory); "
                         "put the program in a directory of its own")}
    sfx = msgs.get(reason, f"refused ({_reason_label(reason)})")
    raise ProgramLocationRefused(f"the tool's program {program} cannot run in the sandbox: its {what} is {sfx}")


def _advance_ws_walk(resolved: list[str], part: str, pending: list[str], own_ws_real: str) -> tuple[bool, int]:
    if part == "..":
        return (resolved.pop(), 0) if resolved else (False, 0)
    if _within(cur := os.path.join("/", *resolved, part), own_ws_real):
        return True, 0
    try:
        if not is_link_or_junction(cur):
            return bool(resolved.append(part)), 0
        target = strip_win_prefix(os.readlink(cur))
    except OSError:
        return True, 0
    resolved.clear() if os.path.isabs(target) else None
    pending[:0] = [p for p in Path(target).parts if not p.startswith("/")]
    return False, 1


def _touches_own_ws(s_norm: str, own_ws_real: str) -> bool:
    if _within(clean := strip_win_prefix(s_norm), own_ws_real):
        return True
    resolved, pending, hops = [], [p for p in Path(clean).parts if not p.startswith("/")], 0
    while pending:
        if (part := pending.pop(0)) not in ("", "."):
            hit, hop = _advance_ws_walk(resolved, part, pending, own_ws_real)
            if hit or (hops := hops + hop) > 40:
                return True
    return False


def _real_escaped_ws(real: str, policy: _ExecPolicy, *, extra_allowed: tuple[str, ...] = ()) -> bool:
    if policy.own_ws_real is None or _within(real, policy.own_ws_real) or _in_shared_workspace_dir(real, policy):
        return False
    return not ((extra_allowed and is_registered_read_path(real, extra_allowed))
                or any(_within(real, root) for root in policy.extra_exec))


def _session_subdir(cand: str | None, ws_root: str | None) -> str | None:
    if not cand or ws_root is None or not _within(cand, ws_root) or cand == ws_root:
        return None
    first = Path(cand).relative_to(ws_root).parts[0]
    return None if first in sandbox.THREAD_WORKSPACE_SHARED else os.path.join(ws_root, first)


def _resolve_host_own_ws(workspace_root: str | Path | None, output_root: str | Path | None,
                         base: _ExecPolicy) -> tuple[str | None, _ExecPolicy]:
    if not (multi_ws := settings.has_thread_workspace_root()) and workspace_root is None:
        return None, replace(base, ws_root=None)
    if workspace_root is None:
        sub = _session_subdir(os.path.realpath(str(output_root)) if output_root else None, base.ws_root)
        if sub is None and output_root and (raw_ws := sandbox.thread_workspace_root()):
            cand = _session_subdir(os.path.abspath(str(output_root)), os.path.abspath(raw_ws))
            sub = os.path.realpath(cand) if cand else None
        return sub, base
    raw_ws = str(workspace_root).rstrip("/\\") or str(workspace_root)
    if not os.path.isabs(raw_ws) or ".." in re.split(r"[\\/]", raw_ws):
        _refuse("symlink or invalid path", "workspace root", raw_ws)
    ws_own = os.path.realpath(raw_ws)
    adj = replace(base, ws_root=None) if base.ws_root and not multi_ws and _within(base.ws_root, ws_own) else base
    if multi_ws and adj.ws_root and _within(ws_own, adj.ws_root) and _session_subdir(ws_own, adj.ws_root) is None:
        _refuse("thread workspace root", "workspace root", ws_own)
    return ws_own, adj


def build_host_policy(workspace_root: str | Path | None = None, *, output_root: str | Path | None = None,
                      registered_roots: Iterable[str | Path] | None = None,
                      isolate_sessions: bool | None = None) -> HostPathPolicy:
    """Build host-side read/write boundary policy reusing sandbox and workspace root rules."""
    iso = (not sandbox.is_desktop()) if isolate_sessions is None else isolate_sessions
    raw_extra = sandbox._configured_path_list(settings.studio_sandbox_exec_prefixes, "STUDIO_SANDBOX_EXEC_PREFIXES")
    own_ws, adj = _resolve_host_own_ws(ws := workspace_root, output_root, _base_policy(roots=(output_root,), ws=ws))
    extra = _allowed_roots_for(raw_extra, adj)
    reg = (tuple(dict.fromkeys(os.path.realpath(str(r)) for r in registered_roots)) if registered_roots is not None
           else (workspace_registered_roots(own_ws) if own_ws is not None else ()))
    return HostPathPolicy(replace(adj, extra_exec=extra, own_ws_real=own_ws), reg, iso)


def _join_host_candidate(path: str | Path, base_dir: str | Path | None) -> str:
    if os.path.isabs(raw := str(path)) or base_dir is None:
        return raw
    base, parts = Path(os.path.realpath(str(base_dir))), list(Path(raw).parts)
    while parts and parts[0] in (".", ".."):
        base = base.parent if parts.pop(0) == ".." else base
    return str(base.joinpath(*parts)) if parts else str(base)


def _input_scope_for(real: str, ep: _ExecPolicy) -> _PathScope:
    return replace(_INPUT_SCOPE, allow_dev_shm=True) if any(_within(real, r) for r in ep.extra_exec) else _INPUT_SCOPE


def validate_host_read_path(path: str | Path, policy: HostPathPolicy, *, base_dir: str | Path | None = None,
                            output_root: str | Path | None = None) -> str:
    """Refuse host reads of workspace paths whose symlink resolution escapes allowed scope."""
    cand = _join_host_candidate(path, base_dir)
    try:
        real = str(resolve_host(Path(cand)))
    except (OSError, ValueError, PathResolutionError) as exc:
        raise ProgramLocationRefused("path refused: cannot resolve path") from exc
    if (ep := policy.exec_policy).own_ws_real is not None:
        touched = _touches_own_ws(os.path.normpath(cand), ep.own_ws_real) or (
            ".." in Path(cand).parts and _touches_own_ws(cand, ep.own_ws_real))
        if ((output_root or touched) and not (output_root and _within(real, os.path.realpath(str(output_root))))
                and _real_escaped_ws(real, ep, extra_allowed=policy.registered_roots)):
            raise ProgramLocationRefused("path refused: symlink escapes workspace scope")
    scope = replace(_input_scope_for(real, ep), allow_other_ws=not policy.isolate_sessions,
                    allow_source=ep.own_ws_real is None)
    if (reason := _hard_refuse_reason(real, ep, wide=os.path.isdir(real), scope=scope)) is not None:
        raise ProgramLocationRefused(f"path refused: {_reason_label(reason)}")
    return real


def _walk_host_tree(cur_dir: str, policy: HostPathPolicy, skip: frozenset[str],
                    seen: set[tuple[int, int, bool]]) -> None:
    try:
        st = os.stat(cur_dir)
        with os.scandir(cur_dir) as it:
            entries = sorted(it, key=lambda e: e.name)
    except OSError as exc:
        raise ProgramLocationRefused("path refused: cannot inspect directory") from exc
    own_ws = policy.exec_policy.own_ws_real or ""
    if (key := (st.st_dev, st.st_ino, _touches_own_ws(os.path.normpath(cur_dir), own_ws))) in seen:
        return
    seen.add(key)
    for child in (os.path.join(cur_dir, e.name) for e in entries if e.name not in skip):
        if os.path.isdir(validate_host_read_path(child, policy) if is_link_or_junction(child) else child):
            _walk_host_tree(child, policy, skip, seen)


def validate_host_tree_reads(root_path: str | Path, policy: HostPathPolicy,
                             *, skip_names: frozenset[str] = frozenset()) -> None:
    """Validate a directory tree recursively, checking every file and directory symlink."""
    if os.path.isdir(validate_host_read_path(root_path, policy)) and policy.exec_policy.own_ws_real is not None:
        _walk_host_tree(str(root_path), policy, skip_names, set())


def _resolve_anchored_output_dir(output_dir: str | Path,
                                 *, workspace_root: str | Path | None = None) -> tuple[str, str]:
    raw_s = str(output_dir).rstrip("/\\") or str(output_dir)
    try:
        real_out = os.path.realpath(raw_s)
    except (OSError, ValueError) as exc:
        raise ProgramLocationRefused("output directory refused: invalid path") from exc
    if not os.path.isabs(raw_s) or ".." in re.split(r"[\\/]", raw_s):
        raise ProgramLocationRefused("output directory refused: symlink or invalid path")
    match = beneath_io._best_host_anchor(os.path.abspath(raw_s), workspace_root,
                                         (settings.studio_workspace(), sandbox.thread_workspace_root()))
    exp = None if match is None else (match[0] if not match[1] else os.path.normpath(os.path.join(match[0], *match[1])))
    bad = ((is_link_or_junction(raw_s) or os.path.normpath(raw_s) != real_out) if exp is None
           else ((bool(match[1]) and is_link_or_junction(raw_s)) or exp != real_out))
    if bad:
        raise ProgramLocationRefused("output directory refused: symlink or invalid path")
    return os.path.abspath(raw_s), real_out


def _overlaps_tools_or_state(real: str) -> bool:
    s = os.path.realpath(str(settings.studio_state_dir()))
    if _within(s, real) or (s != os.path.realpath(str(settings.studio_workspace())) and _within(real, s)):
        return True
    t = settings.studio_tools_root_env()
    return t is not None and (_within(real, r := os.path.realpath(str(t))) or _within(r, real))


def validate_host_output_dir(output_dir: str | Path, *, workspace_root: str | Path | None = None,
                             pack_root: str | Path | None = None) -> str:
    """Validate an execution output path before any host directory creation or writes."""
    _, real_out = _resolve_anchored_output_dir(output_dir, workspace_root=workspace_root)
    base = _base_policy(roots=(real_out, pack_root), ws=workspace_root)
    own_ws, adjusted = _resolve_host_own_ws(workspace_root, real_out, base)
    policy = replace(adjusted, own_ws_real=own_ws,
                     pack_real=(pack_real := os.path.realpath(str(pack_root)) if pack_root is not None else None))
    if (r := _hard_refuse_reason(real_out, policy, wide=True, scope=_HOST_OUTPUT_SCOPE)) is not None:
        raise ProgramLocationRefused(f"output directory refused: {_reason_label(r)}")
    packs_real = os.path.realpath(tool_settings.user_packs_dir())
    if (_system(real_out) or _within(real_out, packs_real)
            or (pack_real and _within(real_out, pack_real)) or _overlaps_tools_or_state(real_out)):
        raise ProgramLocationRefused("output directory refused: outside allowed output locations")
    return real_out


def _output_rel_parts(target: str | Path, out_real: Path, what: str,
                      out_raw: Path | None = None, *, forbid_run: bool = False) -> tuple[tuple[str, ...], bool]:
    if ".." in (raw := Path(str(target))).parts:
        raise ProgramLocationRefused(f"{what} refused: invalid path")
    norm_s = os.path.normpath(str(raw if raw.is_absolute() else out_real / raw))
    bases = (out_real, out_raw) if raw.is_absolute() else (out_real,)
    base = next((b for b in bases if b is not None and _within(norm_s, os.path.normpath(str(b)))), None)
    if base is None:
        raise ProgramLocationRefused(f"{what} refused: outside output directory")
    rel = Path(norm_s).relative_to(os.path.normpath(str(base)))
    if forbid_run and (not rel.parts or ".run" in rel.parts):
        raise ProgramLocationRefused(f"{what} refused: invalid or protected subpath")
    return rel.parts, any(is_link_or_junction(out_real.joinpath(*rel.parts[:i + 1])) for i in range(len(rel.parts)))


def _write_rel_parts(target: str | Path, output_root: str | Path, ws: str | Path | None,
                     pack_root: str | Path | None) -> tuple[Path, tuple[str, ...]]:
    out_real = Path(validate_host_output_dir(output_root, workspace_root=ws, pack_root=pack_root))
    parts, has_link = _output_rel_parts(target, out_real, "output target", Path(os.path.abspath(str(output_root))))
    if not parts or has_link:
        raise ProgramLocationRefused("output target refused: symlink or invalid path")
    return out_real, parts


def validate_host_output_write(target: str | Path, *, output_root: str | Path,
                               workspace_root: str | Path | None = None, pack_root: str | Path | None = None) -> Path:
    """Validate *target* inside *output_root* has no symlink components."""
    return (pair := _write_rel_parts(target, output_root, workspace_root, pack_root))[0].joinpath(*pair[1])


def open_host_output_write(target: str | Path, *, output_root: str | Path, workspace_root: str | Path | None = None,
                           pack_root: str | Path | None = None, mode: int = 0o600) -> int:
    """Validate and open a host output file under *output_root* with O_NOFOLLOW."""
    out_real, parts = _write_rel_parts(target, output_root, workspace_root, pack_root)
    with _refuse_link_error("output target refused: symlink in path"):
        return beneath_io.open_write(out_real, "/".join(parts), mode=mode, truncate=True)


def check_host_dir_nofollow(dir_path: str | Path, *, output_root: str | Path, workspace_root: str | Path | None = None,
                            pack_root: str | Path | None = None, check_entries: bool = False) -> None:
    """Refuse symlinks on a host output subdirectory and optionally its direct entries."""
    out_real, parts = _write_rel_parts(dir_path, output_root, workspace_root, pack_root)
    try:
        fd = beneath_io.open_dir(out_real, "/".join(parts) if parts else ".")
    except FileNotFoundError:
        return
    except (beneath_io.BeneathPathError, OSError) as exc:
        raise ProgramLocationRefused("output directory refused: symlink or invalid path") from exc
    try:
        if check_entries and beneath_io.has_link_entry(fd, out_real.joinpath(*parts)):
            raise ProgramLocationRefused("output directory refused: symlink entry present")
    finally:
        os.close(fd)


def _read_policy_ok(real: str, ep: _ExecPolicy, *, dev_shm: bool, other_ws: bool, wide: bool = False) -> bool:
    scope = replace(_input_scope_for(real, ep), allow_pack=False, allow_dev_shm=dev_shm,
                    allow_other_ws=other_ws, allow_source=ep.own_ws_real is None)
    return _hard_refuse_reason(real, ep, wide=wide, scope=scope) is None


def _check_sandbox_read_real(cand: str, out_real: Path, hp: HostPathPolicy, *, allow_other_ws: bool = False) -> str:
    real = os.path.realpath(cand)
    if not _within(real, str(out_real)) or _within(real, str(out_real / ".run")):
        raise ProgramLocationRefused(_ESCAPE_READ_MSG)
    if not _read_policy_ok(real, hp.exec_policy, dev_shm=True, other_ws=allow_other_ws):
        raise ProgramLocationRefused("output read refused: protected target")
    return real


def _validate_desktop_output_read(path: str | Path, out_real: Path, hp: HostPathPolicy,
                                  out_raw: Path | None = None) -> str:
    parts, has_link = _output_rel_parts(path, out_real, "output read", out_raw=out_raw, forbid_run=True)
    cand_norm = out_real.joinpath(*parts)
    try:
        real = os.path.realpath(cand_norm)
        if has_link:
            os.stat(cand_norm)
    except OSError as exc:
        if exc.errno != errno.ENOENT:
            raise ProgramLocationRefused("output read refused: invalid symlink target") from exc
    if _within(real, str(out_real / ".run")):
        raise ProgramLocationRefused("output read refused: invalid or protected subpath")
    ep = hp.exec_policy
    if has_link and not _within(real, str(out_real)) and _real_escaped_ws(real, ep, extra_allowed=hp.registered_roots):
        raise ProgramLocationRefused("output read refused: symlink escapes allowed scope")
    dev_shm = _input_scope_for(real, ep).allow_dev_shm or _within(real, str(out_real))
    if not _read_policy_ok(real, ep, dev_shm=dev_shm, other_ws=True):
        raise ProgramLocationRefused("output read refused: protected target")
    return real


def _prepare_output_read(path: str | Path, output_root: str | Path, policy: HostPathPolicy | None,
                         workspace_root: str | Path | None) -> tuple[Path | None, str, str, str | Path | None]:
    ws_eff = workspace_root or (policy.exec_policy.own_ws_real if policy else None)
    out_raw, out_real_s = _resolve_anchored_output_dir(output_root, workspace_root=ws_eff)
    out_real = Path(out_real_s)
    hp = policy or build_host_policy(ws_eff, output_root=out_real)
    if not hp.isolate_sessions:
        return None, (r := _validate_desktop_output_read(path, out_real, hp, out_raw=Path(out_raw))), r, ws_eff
    parts, _ = _output_rel_parts(path, out_real, "output read", out_raw=Path(out_raw), forbid_run=True)
    return out_real, "/".join(parts), _check_sandbox_read_real(str(out_real.joinpath(*parts)), out_real, hp), ws_eff


def validate_host_output_read(path: str | Path, *, output_root: str | Path, policy: HostPathPolicy | None = None,
                              workspace_root: str | Path | None = None, root_fd: int | None = None) -> str:
    """Validate a host-side read inside *output_root*, allowing intra-root symlinks while blocking escapes."""
    out_real, target, real, ws = _prepare_output_read(path, output_root, policy, workspace_root)
    if out_real is not None:
        with suppress(FileNotFoundError), _refuse_link_error(_ESCAPE_READ_MSG, ()), beneath_io.anchor_scope(ws):
            beneath_io.stat_beneath(out_real if root_fd is None else root_fd, target)
    return real


def open_host_output_read(path: str | Path, *, output_root: str | Path, policy: HostPathPolicy | None = None,
                          workspace_root: str | Path | None = None, root_fd: int | None = None) -> int:
    """Validate and open a host output file strictly beneath *output_root*."""
    out_real, target, _, ws = _prepare_output_read(path, output_root, policy, workspace_root)
    with _refuse_link_error("output read refused: symlink loop or swap", (errno.ELOOP, errno.ENOTDIR)):
        if out_real is None:
            return os.open(target, os.O_RDONLY | _NOFOLLOW)
        with beneath_io.anchor_scope(ws), beneath_io.open_root(out_real if root_fd is None else root_fd) as rfd:
            return beneath_io.open_read_beneath(rfd, target)


def _write_run_json_root(root_target: str | Path | int, filename: str, payload: object, indent: int | None) -> None:
    if "/" in filename or "\\" in filename or filename in ("", ".", ".."):
        raise ProgramLocationRefused("output target refused: invalid run filename")
    text = json_dumps(payload, indent=indent, ensure_ascii=False, default=str)
    with _refuse_link_error("output target refused: symlink in .run"):
        beneath_io.write_text_atomic(root_target, f".run/{filename}", text, mode=0o600, mkdir_parents=True, sync=True)


def write_host_run_json(output_root: str | Path, filename: str, payload: object, *,
                        workspace_root: str | Path | None = None, indent: int | None = 2,
                        validate_dir: bool = True) -> None:
    """Atomically write *filename* under *output_root*/.run via O_NOFOLLOW."""
    out_target = (validate_host_output_dir(output_root, workspace_root=workspace_root)
                  if validate_dir else _resolve_anchored_output_dir(output_root, workspace_root=workspace_root)[1])
    with _refuse_link_error("output target refused: symlink in .run"), beneath_io.anchor_scope(workspace_root):
        beneath_io.ensure_root_dir(out_target)
        _write_run_json_root(out_target, filename, payload, indent)


def _hmac_dir_unsafe(state_root: Path, output_root: str | Path | None, workspace_root: str | Path | None) -> bool:
    targets = tuple(fn(str(p)) for p in (state_root, state_root / "secrets" / "models")
                    for fn in (os.path.abspath, os.path.realpath))
    writable = (output_root, workspace_root, settings.studio_workspace(), sandbox.thread_workspace_root(),
                sandbox.package_dir(), "/dev/shm")
    return any(str_within(w, t) for cand in writable if cand is not None
               for w in (os.path.abspath(str(cand)), os.path.realpath(str(cand))) for t in targets)


def _open_hmac_models_dir(state_root: Path, create: bool, output_root: str | Path | None = None,
                          workspace_root: str | Path | None = None) -> int | None:
    if _hmac_dir_unsafe(state_root, output_root, workspace_root):
        _warn_hmac("unsafe", state_root, "HMAC key dir %s inside writable location; using degraded ledger")
        return None
    cur: int | Path = state_root
    try:
        if create:
            beneath_io.ensure_root_dir(state_root, mode=0o755, anchor=state_root)
        for seg, mode, anc in ((".", 0o755, state_root), ("secrets", 0o700, None), ("models", 0o700, None)):
            nxt = beneath_io.open_dir(cur, seg, mkdir_parents=create and anc is None, mode=mode, anchor=anc)
            old, cur = cur, nxt
            os.close(old) if isinstance(old, int) else None
            st = beneath_io.fstat_fd(cur)
            if fd_helpers.use_dir_fd() and (st.st_uid != os.getuid() or (stat.S_IMODE(st.st_mode) & 0o022) != 0):
                _warn_hmac("perms", state_root, f"HMAC key dir %s unsafe mode {stat.S_IMODE(st.st_mode):#05o}")
                return None
        if create and fd_helpers.use_dir_fd() and stat.S_IMODE(st.st_mode) != 0o700:
            os.fchmod(cur, 0o700)
        fd, cur = cur, -1
        return fd
    except (FileNotFoundError, beneath_io.BeneathPathError, OSError) as exc:
        if create or not isinstance(exc, FileNotFoundError):
            _warn_hmac("open", state_root, "HMAC key dir %s unavailable; degrading symlink ledger")
        return None
    finally:
        os.close(cur) if isinstance(cur, int) and cur >= 0 else None
def _hmac_perm_bad(st: os.stat_result) -> bool:
    return fd_helpers.use_dir_fd() and (stat.S_IMODE(st.st_mode) != 0o600 or st.st_uid != os.getuid())
def _read_existing_hmac(mfd: int) -> bytes | None:
    with os.fdopen(beneath_io.open_read(mfd, _SYMLINK_HMAC_FILE), "r", encoding="ascii") as fh:
        st = os.fstat(fh.fileno())
        if not stat.S_ISREG(st.st_mode) or _hmac_perm_bad(st):
            _warn_hmac("key_perm", _SYMLINK_HMAC_FILE, "HMAC key file %s refused due to unsafe uid/mode")
            return None
        return raw if len(raw := bytes.fromhex(fh.read().strip())) >= 16 else None
def _read_hmac_key(*, create: bool, output_root: Any = None, workspace_root: Any = None) -> bytes | None:
    if (mfd := _open_hmac_models_dir(beneath_io._state_root_dir(), create, output_root, workspace_root)) is None:
        return None
    try:
        with suppress(FileNotFoundError):
            return _read_existing_hmac(mfd)
        if not create:
            return None
        raw = secrets.token_bytes(32)
        with (
            suppress(FileExistsError),
            os.fdopen(beneath_io.open_file(mfd, _SYMLINK_HMAC_FILE, _HMAC_WRITE_FLAGS, 0o600), "wb") as fh,
        ):
            fd_helpers.safe_fchmod(fh.fileno(), 0o600)
            fh.write(raw.hex().encode("ascii"))
            os.fsync(fh.fileno())
            return raw
        return _read_existing_hmac(mfd)
    except (ProgramLocationRefused, beneath_io.BeneathPathError, OSError, ValueError):
        _warn_hmac("key_err", _SYMLINK_HMAC_FILE, "HMAC key file %s unreadable or corrupt")
        return None
    finally:
        os.close(mfd)
def ensure_symlink_hmac_key(workspace_root: str | Path | None = None) -> bool:
    """Create the platform symlink HMAC key via O_CREAT|O_EXCL when the key dir is safe; else return False."""
    return _read_hmac_key(create=True, workspace_root=workspace_root) is not None


def _ledger_entry_mac(key: bytes, out_real: str, run_id: str, rel: str, target: str) -> str:
    msg = json.dumps([out_real, run_id, rel, target], separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hmac.new(key, msg, "sha256").hexdigest()


def _verify_ledger_entries(doc: Any, out_real: str, run_id: str, allow_prior_run: bool,
                           workspace_root: str | Path | None = None) -> tuple[dict[str, str], bool, frozenset[str]]:
    if (not isinstance(doc, dict) or not isinstance(doc_run := doc.get("run_id"), str) or doc.get("version") != 2
            or not isinstance(links := doc.get("links"), dict) or not isinstance(macs := doc.get("macs"), dict)
            or not (allow_prior_run or doc_run == run_id)):
        raw = doc.get("links") if isinstance(doc, dict) else None
        return {}, True, frozenset(k for k in raw if isinstance(k, str)) if isinstance(raw, dict) else frozenset()
    if not links and not macs:
        return {}, False, frozenset()
    if (key := _read_hmac_key(create=False, output_root=out_real, workspace_root=workspace_root)) is None:
        _warn_hmac("verify_nokey", out_real, "Refusing disk symlink ledger at %s without trusted HMAC key")
        return {}, True, frozenset(k for k in links if isinstance(k, str))
    valid = {k: v for k, v in links.items()
             if isinstance(k, str) and isinstance(v, str) and isinstance(m := macs.get(k), str)
             and hmac.compare_digest(m, _ledger_entry_mac(key, out_real, doc_run, k, v))}
    tampered = frozenset(k for k in links if isinstance(k, str) and k not in valid)
    return valid, bool(tampered) or set(macs) != set(links), tampered


def inspect_host_symlink_ledger(
    output_root: str | Path, *, run_id: str = "", allow_prior_run: bool = False,
    workspace_root: str | Path | None = None, root_fd: int | None = None,
) -> tuple[dict[str, str], bool, frozenset[str]]:
    """Verify and return ``(valid_links, forged, tampered_rels)`` from ``.run/platform-symlinks.json``."""
    _, out_real = _resolve_anchored_output_dir(output_root, workspace_root=workspace_root)
    try:
        with _refuse_link_error("output target refused: symlink in .run", ()), beneath_io.anchor_scope(workspace_root):
            src = out_real if root_fd is None else root_fd
            doc = json.loads(beneath_io.read_text(src, f".run/{PLATFORM_SYMLINKS_FILE}"))
    except FileNotFoundError:
        if _read_hmac_key(create=False, output_root=out_real, workspace_root=workspace_root) is None:
            with _DEGRADED_LOCK:
                return _DEGRADED_LEDGER.get(out_real, {}).copy(), False, frozenset()
        return {}, False, frozenset()
    except (ValueError, TypeError):
        return {}, True, frozenset()
    return _verify_ledger_entries(doc, out_real, run_id, allow_prior_run, workspace_root=workspace_root)


def is_allowed_ledger_target(resolved: str, *, out_real: str, policy: HostPathPolicy,
                             allowed_inputs: frozenset[str] = frozenset()) -> bool:
    """Re-verify a verified ledger symlink target sits within L2b-F10 allowed roots and outside .run."""
    if _within(resolved, os.path.join(out_real, ".run")):
        return False
    if _within(resolved, out_real):
        return _read_policy_ok(resolved, policy.exec_policy, dev_shm=True, other_ws=False, wide=os.path.isdir(resolved))
    with suppress(ProgramLocationRefused):
        validate_host_read_path(resolved, policy, output_root=None if resolved in allowed_inputs else out_real)
        return True
    return False


def _read_link_beneath(root: int | str, out_real: str, entry: str | Path,
                       out_raw: str | Path | None = None) -> tuple[str | None, str]:
    for cand_base in ((out_real, out_raw) if out_raw is not None else (out_real,)):
        with suppress(beneath_io.BeneathPathError):
            rel = beneath_io.rel_from_path(cand_base, entry)
            with suppress(FileNotFoundError, beneath_io.BeneathPathError, OSError):
                return rel, beneath_io.readlink_entry(root, rel)
            return None, ""
    return None, ""


def record_host_symlinks(output_root: str | Path, paths: Iterable[str | Path], *,
                         workspace_root: str | Path | None = None, prune_missing: bool = False,
                         run_id: str = "", allow_prior_run_carryover: bool = False) -> dict[str, str]:
    """Record HMAC-signed platform symlinks under *output_root* into ``.run/platform-symlinks.json``."""
    out_real = validate_host_output_dir(output_root, workspace_root=workspace_root)
    with beneath_io.anchor_scope(workspace_root), beneath_io.open_root(output_root) as rfd:
        ledger, forged, _ = inspect_host_symlink_ledger(out_real, run_id=run_id, workspace_root=workspace_root,
                                                        allow_prior_run=allow_prior_run_carryover, root_fd=rfd)
        if forged:
            raise ProgramLocationRefused("output refused: forged platform symlink ledger")
        prior_exists = os.path.lexists(os.path.join(out_real, ".run", PLATFORM_SYMLINKS_FILE))
        if prune_missing:
            ledger = {r: t for r, t in ledger.items() if _read_link_beneath(rfd, out_real, f"{out_real}/{r}")[0]}
        changed = prune_missing and bool(prior_exists or ledger)
        for entry in paths:
            rel, tgt = _read_link_beneath(rfd, out_real, entry, out_raw=output_root)
            if rel and ledger.get(rel) != tgt:
                ledger[rel], changed = tgt, True
        if (key := _read_hmac_key(create=True, output_root=out_real, workspace_root=workspace_root)) is None:
            _warn_hmac("degraded", out_real, "HMAC key unavailable for %s; using degraded in-process ledger")
            with _DEGRADED_LOCK:
                _DEGRADED_LEDGER[out_real] = dict(ledger)
            return {}
        if changed or (ledger and not prior_exists):
            doc = {"version": 2, "run_id": run_id, "links": ledger,
                   "macs": {r: _ledger_entry_mac(key, out_real, run_id, r, t) for r, t in ledger.items()}}
            _write_run_json_root(rfd, PLATFORM_SYMLINKS_FILE, doc, 2)
    return ledger


@dataclass(frozen=True, slots=True)
class FactReadScope:
    """Host read confinement scope inherited across thread boundaries during fact extraction."""
    output_root: Path | None
    policy: HostPathPolicy
    out_real: Path | None = None
    root_fd: int | None = None
    root_refused: bool = False
    ws_raw: Path | None = None


_FACT_READ_SCOPE: ContextVar[FactReadScope | None] = ContextVar("_FACT_READ_SCOPE", default=None)


@contextmanager
def host_read_scope(output_root: str | Path | None = None, workspace_root: str | Path | None = None) -> Iterator[None]:
    """Bind host-side artifact/input confinement roots for the current execution context."""
    out_p, ws_p = (Path(os.path.abspath(str(p))) if p is not None else None for p in (output_root, workspace_root))
    policy = build_host_policy(ws_p, output_root=out_p)
    out_real, rfd = (Path(os.path.realpath(str(out_p))) if out_p is not None else None), None
    own = (ep := policy.exec_policy).own_ws_real and str(out_real) == ep.own_ws_real
    refused = bool(out_p is not None and policy.isolate_sessions and not own
                   and not _read_policy_ok(str(out_real), ep, dev_shm=True, other_ws=False, wide=True))
    if out_p is not None and policy.isolate_sessions and not refused:
        with beneath_io.anchor_scope(ws_p):
            try:
                rfd = beneath_io._open_root_fd(out_p)[0]
            except (beneath_io.BeneathPathError, OSError) as exc:
                refused = not isinstance(exc, FileNotFoundError)
    tok = _FACT_READ_SCOPE.set(FactReadScope(out_p, policy, out_real, rfd, refused, ws_p))
    try:
        yield
    finally:
        _FACT_READ_SCOPE.reset(tok)
        with suppress(OSError):
            os.close(rfd) if rfd is not None else None


def _common_parent_dir(cands: list[str]) -> Path | None:
    dirs = [Path(c).parent.parts for c in cands]
    if not dirs or len({d[0] for d in dirs if d}) > 1:
        return None
    n = next((i for i, segs in enumerate(zip(*dirs, strict=False)) if len(set(segs)) > 1), min(len(d) for d in dirs))
    return Path(*dirs[0][:n]) if n else None


def infer_output_root(output_files: tuple[str, ...], log_file: Path | None) -> Path | None:
    """Infer a confinement root directory when ``compute_facts`` is invoked without an explicit scope."""
    cands = [os.path.abspath(str(f)) for f in output_files]
    log_d = Path(os.path.abspath(str(log_file))).parent if log_file is not None else None
    use_log = log_d is not None and (not cands or all(_within(c, str(log_d)) for c in cands))
    return (beneath_io.strip_link_ancestors(root, is_link_or_junction)
            if (root := log_d if use_log else _common_parent_dir(cands)) else None)


def _fact_confined_pair(path: str | Path, scope: FactReadScope | None, *, input_only: bool) -> tuple[Path, str] | None:
    out, abs_p = (scope.output_root if scope else None), Path(os.path.abspath(str(path)))
    if not input_only and out is None and scope is None:
        out = beneath_io.strip_link_ancestors(abs_p.parent, is_link_or_junction)
    if input_only or out is None:
        return None
    out_real = scope.out_real if scope and scope.out_real is not None else Path(os.path.realpath(str(out)))
    if not (_within(str(abs_p), str(out)) or _within(str(abs_p), str(out_real))):
        return None
    return out_real, "/".join(_output_rel_parts(abs_p, out_real, "output read", out_raw=out, forbid_run=True)[0])


def _open_confined_fact(out_real: Path, rel: str, scope: FactReadScope | None, policy: HostPathPolicy,
                        open_mode: str | None) -> Any:
    if scope is not None and scope.root_refused:
        raise ProgramLocationRefused(_ESCAPE_READ_MSG)
    if not policy.isolate_sessions:
        real = _validate_desktop_output_read(out_real / rel, out_real, policy)
        return os.stat(real, follow_symlinks=True) if open_mode is None else os.open(real, os.O_RDONLY | _NOFOLLOW)
    root = scope.root_fd if scope and scope.root_fd is not None else ((scope and scope.output_root) or out_real)
    _check_sandbox_read_real(str(out_real.joinpath(*rel.split("/"))), out_real, policy, allow_other_ws=False)
    anc = (scope.ws_raw if scope else None) or policy.exec_policy.own_ws_real
    with _refuse_link_error(_ESCAPE_READ_MSG, ()), beneath_io.anchor_scope(anc):
        return beneath_io.stat_beneath(root, rel) if open_mode is None else beneath_io.open_read_beneath(root, rel)


def _fact_op(path: str | Path, *, input_only: bool, open_mode: str | None = None, encoding: str | None = "utf-8",
             errors: str | None = "replace"):
    scope = _FACT_READ_SCOPE.get()
    policy = scope.policy if scope is not None else build_host_policy(None)
    if (pair := _fact_confined_pair(path, scope, input_only=input_only)) is not None:
        res = _open_confined_fact(pair[0], pair[1], scope, policy, open_mode)
    else:
        real = validate_host_read_path(path, policy, output_root=scope.output_root if scope else None)
        res = os.stat(real, follow_symlinks=True) if open_mode is None else os.open(real, os.O_RDONLY | _NOFOLLOW)
    return (res if open_mode is None else os.fdopen(
        int(res), "rb" if "b" in open_mode else open_mode,
        **({} if "b" in open_mode else {"encoding": encoding, "errors": errors})))


def open_host_fact_file(path: str | Path, *, mode: str = "r", encoding: str | None = "utf-8",
                        errors: str | None = "replace", input_only: bool = False):
    """Open *path* safely using ``beneath_io`` for outputs and policy validation for inputs."""
    return _fact_op(path, input_only=input_only, open_mode=mode, encoding=encoding, errors=errors)


def stat_host_fact_file(path: str | Path, *, input_only: bool = False) -> os.stat_result:
    """Stat *path* safely beneath its confinement root or after policy validation."""
    return _fact_op(path, input_only=input_only, open_mode=None)


def write_host_final_records(output_dir: str | Path, execution: dict[str, object], status_doc: dict[str, object],
                             *, workspace_root: str | Path | None = None) -> None:
    """Safely write execution, optional facts, and status JSON records under ``<output_dir>/.run``."""
    _, out_real = _resolve_anchored_output_dir(output_dir, workspace_root=workspace_root)
    with beneath_io.anchor_scope(workspace_root):
        beneath_io.ensure_root_dir(output_dir)
        beneath_io.write_final_records(out_real, execution, status_doc)
