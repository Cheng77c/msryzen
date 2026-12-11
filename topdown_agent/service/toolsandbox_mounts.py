"""Path policy, allowlist, and mount-source verification helpers for toolsandbox."""
from __future__ import annotations

import ntpath
import os
import re
import stat
import sys
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path, PureWindowsPath
from typing import Any

from .. import wine_display
from ..config import settings
from ..path_bounds import is_link_or_junction
from ..workspace.layout import PRODUCT_DIR, REGISTRY_DIR
from . import bounded_walk, netproxy, sandbox, state_dir_guard, tool_settings, toolpacks
from .toolsandbox_host import (
    _DEV_SHM_SCOPE as _DEV_SHM_SCOPE,
)
from .toolsandbox_host import (
    _RO_SCOPE,
    _allowed_roots_for,
    _assert_direct_path,
    _base_policy,
    _ExecPolicy,
    _extra_ancestors,
    _hard_refuse_reason,
    _input_scope_for,
    _overlaps_tools_or_state,
    _PathScope,
    _real_escaped_ws,
    _reason_label,
    _refuse,
    _touches_own_ws,
)
from .toolsandbox_host import (
    _SYSTEM_RO as _SYSTEM_RO,
)
from .toolsandbox_host import (
    HostPathPolicy as HostPathPolicy,
)
from .toolsandbox_host import (
    ProgramLocationRefused as ProgramLocationRefused,
)
from .toolsandbox_host import (
    _system as _system,
)
from .toolsandbox_host import (
    _too_wide as _too_wide,
)
from .toolsandbox_host import (
    _within as _within,
)
from .toolsandbox_host import (
    build_host_policy as build_host_policy,
)
from .toolsandbox_host import (
    check_host_dir_nofollow as check_host_dir_nofollow,
)
from .toolsandbox_host import (
    open_host_output_read as open_host_output_read,
)
from .toolsandbox_host import (
    open_host_output_write as open_host_output_write,
)
from .toolsandbox_host import (
    validate_host_output_dir as validate_host_output_dir,
)
from .toolsandbox_host import (
    validate_host_output_read as validate_host_output_read,
)
from .toolsandbox_host import (
    validate_host_output_write as validate_host_output_write,
)
from .toolsandbox_host import (
    validate_host_read_path as validate_host_read_path,
)
from .toolsandbox_host import (
    validate_host_tree_reads as validate_host_tree_reads,
)
from .toolsandbox_host import (
    write_host_run_json as write_host_run_json,
)

_PICKED_PACK: ContextVar[str | None] = ContextVar("_picked_pack", default=None)
_Pairs = list[tuple[str, str]]
_REGISTRY_PACKS_PARTS = (*Path(REGISTRY_DIR).parts, "toolpacks")
_BWRAP_ARITY = {
    **dict.fromkeys(("--unshare-user", "--unshare-ipc", "--unshare-uts", "--die-with-parent",
                     "--unshare-pid", "--unshare-net", "--clearenv", "--new-session", "--as-pid-1"), 0),
    **dict.fromkeys(("--seccomp", "--dev", "--proc", "--tmpfs", "--chdir", "--dir", "--hostname", "--uid", "--gid"), 1),
    **dict.fromkeys(("--ro-bind", "--ro-bind-try", "--bind", "--bind-try",
                     "--dev-bind", "--dev-bind-try", "--setenv", "--symlink", "--chmod"), 2),
}

_OUTPUT_SCOPE = _PathScope(allow_own_ws=True, allow_pack=False)
_WS_IN_SESS_SCOPE = _PathScope(allow_own_ws=True, allow_pack=False)
_WS_OUT_SESS_SCOPE = _PathScope(allow_pack=False)
_SOCK_SCOPE = _PathScope(allow_pack=False, sock=True)
_WINE_PREFIX_SCOPE = _PathScope(allow_pack=False, allow_dev_shm=True)


@contextmanager
def picked_pack_scope(pack_root: str | Path):
    """Allow *pack_root* for user-pack inspection/probe without mutating disk state."""
    tok = _PICKED_PACK.set(_assert_direct_path(pack_root, "toolpack"))
    try:
        yield
    finally:
        _PICKED_PACK.reset(tok)


def _user_packs_dir_real() -> str:
    return os.path.realpath(tool_settings.user_packs_dir())


def _pack_storage_origin(real: str) -> tuple[str, Path] | None:
    p, rlen = Path(real), len(_REGISTRY_PACKS_PARTS)
    if (not p.name or p.name.startswith((".", "_")) or ".tmp-" in p.name
            or not p.parent.name or p.parent.name.startswith((".", "_")) or ".tmp-" in p.parent.name):
        return None
    pts = p.parts
    storage = p.parent.parent
    if str(storage) == _user_packs_dir_real():
        return "user", storage
    if len(pts) >= rlen + 3 and pts[-rlen - 2:-2] == _REGISTRY_PACKS_PARTS:
        return "user", storage
    if len(pts) >= 5 and pts[-4:-2] == (PRODUCT_DIR, "toolpacks"):
        return "workspace", storage
    return None


def _is_pack_storage_dir(real: str) -> bool:
    info = _pack_storage_origin(real)
    if info is None:
        return False
    return toolpacks.is_registered_suite_dir(Path(real), origin=info[0])


def _is_global_user_pack(real: str) -> bool:
    info = _pack_storage_origin(real)
    if info is None or info[0] != "user" or str(info[1]) != _user_packs_dir_real():
        return False
    return toolpacks.is_registered_suite_dir(Path(real), origin="user")


def _pack_ancestors(real: str, protected: tuple[str, ...], *roots: str | Path | None) -> tuple[str, ...]:
    if not _is_global_user_pack(real):
        return ()
    return _extra_ancestors(_user_packs_dir_real(), protected, *roots)


def _allowlist_ok(cand: str, policy: _ExecPolicy) -> bool:
    return (_system(cand) or any(_within(cand, r) and cand != r for r in policy.opt_roots)
            or bool(policy.pack_real and _within(cand, policy.pack_real))
            or any(_within(cand, root) for root in (*policy.backend, *policy.extra_exec)))


def _has_symlink_component(path: str) -> bool:
    parts = Path(path).parts
    if not parts:
        return False
    cur = Path(parts[0])
    for seg in parts[1:]:
        cur = cur / seg
        if is_link_or_junction(str(cur)):
            return True
    return False


def _collect_colocated_state_paths(ws_own: str) -> set[str] | None:
    allowed: set[str] = set()
    for raw_p in state_dir_guard.default_state_secret_paths(ws_own):
        p = os.path.normpath(raw_p)
        if not (_within(p, ws_own) and p != ws_own):
            continue
        cur = Path(ws_own)
        for seg in Path(p).relative_to(ws_own).parts:
            cur = cur / seg
            cur_s = os.path.normpath(str(cur))
            if is_link_or_junction(cur_s) or (os.path.lexists(cur_s) and os.path.realpath(cur_s) != cur_s):
                return None
            allowed.add(cur_s)
    return allowed


def _colocated_default_state_allowlist(ws_own: str) -> frozenset[str]:
    raw_state = str(settings.studio_state_dir()).rstrip("/\\") or str(settings.studio_state_dir())
    if (
        not os.path.isabs(raw_state)
        or ".." in re.split(r"[\\/]", raw_state)
        or _has_symlink_component(raw_state)
        or os.path.normpath(raw_state) != ws_own
        or os.path.realpath(raw_state) != ws_own
    ):
        return frozenset()
    if (sec := sandbox._secrets_env_file()):
        sec_norm = os.path.normpath(sec)
        if _within(sec_norm, ws_own) or _within(os.path.realpath(sec_norm), ws_own):
            return frozenset()
    if (allowed := _collect_colocated_state_paths(ws_own)) is None:
        return frozenset()
    fixed = {
        cand
        for raw in (*sandbox.DEFAULT_DENY_READ, *sandbox.deny_read_extra())
        for exp in (os.path.expanduser(raw),)
        for cand in (os.path.normpath(exp), os.path.realpath(exp))
    }
    return frozenset(allowed - fixed)


def _resolve_own_ws(ws_arg: str | Path | None, out_real: str | None,
                    pack_real: str | None, base: _ExecPolicy) -> str | None:
    def _sess(cand: str | None) -> str | None:
        if not cand or base.ws_root is None or not _within(cand, base.ws_root) or cand == base.ws_root:
            return None
        first = Path(cand).relative_to(base.ws_root).parts[0]
        return None if first in sandbox.THREAD_WORKSPACE_SHARED else os.path.join(base.ws_root, first)

    if ws_arg is None:
        pack_sess = None if (pack_real and _is_global_user_pack(pack_real)) else _sess(pack_real)
        return _sess(out_real) or pack_sess
    ws_own = _assert_direct_path(ws_arg, "workspace root")
    single_ws = (
        base.ws_root is not None
        and not settings.has_thread_workspace_root()
        and ws_own == base.ws_root
    )
    in_sess = single_ws or _sess(ws_own) is not None
    if base.ws_root is not None and _within(ws_own, base.ws_root) and not in_sess:
        _refuse("thread workspace root", "workspace root", ws_own)
    check = replace(base, own_ws_real=ws_own) if in_sess else base
    if single_ws and (allowed := _colocated_default_state_allowlist(ws_own)):
        # Workspace root itself is never mounted; only exact platform default state paths sit inside it.
        check = replace(check, protected=tuple(p for p in check.protected if p not in allowed))
    if (r := _hard_refuse_reason(ws_own, check, wide=True, scope=_WS_IN_SESS_SCOPE if in_sess else _WS_OUT_SESS_SCOPE)):
        _refuse(r, "workspace root", ws_own)
    return ws_own


def _validate_pack_root(
    pack_root: str | Path, base: _ExecPolicy, own_ws: str | None, *extra_roots: str | Path | None,
) -> tuple[str, tuple[str, ...]]:
    real = _assert_direct_path(pack_root, "toolpack directory")
    in_ws, multi_ws = (base.ws_root is not None and _within(real, base.ws_root)), settings.has_thread_workspace_root()
    if own_ws is not None and in_ws and not _within(real, own_ws) and not _is_global_user_pack(real):
        _refuse("thread workspace root", "toolpack directory", str(pack_root))
    allow_picked = real == _PICKED_PACK.get() and (not in_ws or not multi_ws)
    if not (_is_pack_storage_dir(real) or allow_picked):
        _refuse("outside allowlist", "toolpack directory", str(pack_root))
    ws_check = None if (allow_picked and not multi_ws) else base.ws_root
    ancestors = _pack_ancestors(real, base.protected, *extra_roots)
    check_policy = replace(base, ws_root=ws_check, pack_real=real, own_ws_real=own_ws, pack_ancestors=ancestors)
    if (r := _hard_refuse_reason(real, check_policy, wide=True)) or _system(real):
        _refuse(r or "outside allowlist", "toolpack directory", str(pack_root))
    return real, ancestors


def build_exec_policy(
    pack_root: str | Path | None, *, protected: tuple[str, ...], home: str | None,
    workspace_root: str | Path | None = None, output_root: str | Path | None = None,
) -> _ExecPolicy:
    """Build the path policy for *pack_root* and optional workspace/output roots."""
    raw_extra = sandbox._configured_path_list(settings.studio_sandbox_exec_prefixes, "STUDIO_SANDBOX_EXEC_PREFIXES")
    base = _base_policy(protected=protected, home=home, roots=(output_root, pack_root), ws=workspace_root)
    out_real = os.path.realpath(str(output_root)) if output_root else None
    pack_s = os.path.realpath(str(pack_root)) if pack_root is not None else None
    own_ws = _resolve_own_ws(workspace_root, out_real, pack_s, base)
    pack_real, ancestors = (
        _validate_pack_root(pack_root, base, own_ws, workspace_root, output_root)
        if pack_root is not None else (None, ())
    )
    return replace(base, pack_real=pack_real, extra_exec=_allowed_roots_for(raw_extra, base),
                   backend=_allowed_roots_for((sys.prefix, sys.base_prefix), base),
                   own_ws_real=own_ws, pack_ancestors=ancestors, out_real=out_real)


def _resolve_exe(exe_src: str) -> str | None:
    """Resolve explicit (even if absent) or PATH binaries without folding `..`."""
    if not exe_src or os.path.isabs(exe_src):
        return exe_src or None
    if os.sep in exe_src or (os.altsep and os.altsep in exe_src):
        return os.path.join(os.getcwd(), exe_src)
    return toolpacks.resolve_bare_program(exe_src)


def _resolve_exe_paths(raw_path: str) -> tuple[str, str, str]:
    joined = raw_path if os.path.isabs(raw_path) else os.path.join(os.getcwd(), raw_path)
    real_exe = os.path.realpath(joined)
    return real_exe, os.path.realpath(os.path.dirname(joined)), os.path.realpath(os.path.dirname(real_exe))


def _require_no_hardlink(path: str, what: str, program: str, policy: _ExecPolicy) -> None:
    if not any(_within(path, r) for r in (policy.pack_real, policy.ws_root, policy.own_ws_real) if r):
        return
    try:
        st = os.lstat(path)
    except OSError:
        return
    if stat.S_ISREG(st.st_mode) and st.st_nlink > 1:
        raise ProgramLocationRefused(
            f"the tool's program {program} cannot run in the sandbox: its {what} has multiple hardlinks")


def _outside_allowlist_reason(cand: str, policy: _ExecPolicy) -> str:
    if policy.home is not None and _within(cand, policy.home):
        return "inside user home directory"
    return "outside allowlist"


def _validate_resolved_path(cand: str, what: str, program: str, policy: _ExecPolicy, *, wide: bool = True) -> None:
    if (reason := _hard_refuse_reason(cand, policy, wide=wide, scope=_DEV_SHM_SCOPE)) is not None:
        _refuse(reason, what, program)
    if not _allowlist_ok(cand, policy):
        _refuse(_outside_allowlist_reason(cand, policy), what, program)


def _check_lib_files(lib_real: str, program: str, policy: _ExecPolicy, needed: tuple[str, ...] = ()) -> None:
    if not any(_within(lib_real, r) for r in (policy.pack_real, policy.ws_root, policy.own_ws_real) if r):
        return
    try:
        entries = [e for e in os.scandir(lib_real) if (e.name.endswith(".so") or ".so." in e.name or e.name in needed)]
    except OSError:
        return
    for entry in entries:
        _require_no_hardlink(entry.path, "library file", program, policy)
        if os.path.islink(entry.path):
            _validate_resolved_path(real_f := os.path.realpath(entry.path), "library file", program, policy, wide=False)
            _require_no_hardlink(real_f, "library file", program, policy)


def _validate_extra_ro(extra_ro: tuple[str, ...], policy: _ExecPolicy) -> list[str]:
    pairs = [(_assert_direct_path(p, "extra read-only mount") if os.path.isabs(p) else os.path.realpath(p), p)
             for p in dict.fromkeys(extra_ro) if p]
    for real, item in pairs:
        _validate_resolved_path(real, "extra read-only mount", item, policy, wide=not os.path.isfile(real))
    return list(dict.fromkeys(real for real, _ in pairs))


def _validate_output_root(output_root: str | Path, policy: _ExecPolicy) -> str:
    real = _assert_direct_path(output_root, "output root")
    packs_real = _user_packs_dir_real()
    if (r := _hard_refuse_reason(real, policy, wide=True, scope=_OUTPUT_SCOPE)) is not None:
        _refuse(r, "output root", str(output_root))
    if (
        _system(real)
        or _within(real, packs_real)
        or (policy.pack_real and _within(real, policy.pack_real))
        or _overlaps_tools_or_state(real)
    ):
        _refuse("outside allowlist", "output root", str(output_root))
    run_p = os.path.join(real, ".run")
    if is_link_or_junction(run_p) or (os.path.lexists(run_p) and not os.path.isdir(run_p)):
        _refuse("symlink or invalid path", "output root", str(output_root))
    return real


def _ws_input_escaped(s_norm: str, real: str, policy: _ExecPolicy) -> bool:
    return bool(policy.own_ws_real and _touches_own_ws(s_norm, policy.own_ws_real) and _real_escaped_ws(real, policy))


def _validate_inputs(inputs: tuple[Path, ...], policy: _ExecPolicy) -> list[str]:
    out = []
    for s in (str(p).rstrip("/\\") or str(p) for p in inputs):
        if not os.path.isabs(s) or ".." in re.split(r"[\\/]", s):
            _refuse("outside allowlist", "input path", s)
        real, is_lnk, s_norm = os.path.realpath(s), is_link_or_junction(s), os.path.normpath(s)
        parent_real = os.path.realpath(os.path.dirname(s))
        if (is_lnk or s_norm != real) and (pr := _hard_refuse_reason(
                parent_real, policy, wide=True, scope=_input_scope_for(parent_real, policy))):
            _refuse(pr, "input link parent", s)
        r = _hard_refuse_reason(real, policy, wide=not os.path.isfile(real), scope=_input_scope_for(real, policy))
        if r is not None or (not os.path.exists(real) and is_lnk):
            _refuse(r or "outside allowlist", "broken input symlink" if r is None else "input path", s)
        if _ws_input_escaped(s_norm, real, policy):
            _refuse("outside allowlist", "input path", s)
        if not _system(real) and real not in out:
            out.append(real)
    return out


def _validate_readonly_extra(
    ro_root: str | None, policy: _ExecPolicy, *, empty_dir: str | None = None,
) -> _Pairs:
    pairs = sandbox._readonly_extra_mounts([ro_root]) if ro_root else []
    for src, dst in pairs:
        r = _hard_refuse_reason(_assert_direct_path(src, "read-only extra mount"), policy,
                                wide=not os.path.isfile(src), scope=_PathScope(allow_own_ws=True))
        if src != dst or r is not None:
            _refuse("outside allowlist" if src != dst else (r or "outside allowlist"), "read-only extra mount", src)
    if policy.out_real is not None:
        empty = empty_dir if empty_dir is not None else os.path.realpath(sandbox._empty_dir())
        pairs.append((empty, os.path.join(policy.out_real, ".run")))
    return pairs


def _validated_jdk_conf(policy: _ExecPolicy) -> list[str]:
    return list(dict.fromkeys(
        real for p in sorted(bounded_walk.glob(Path("/etc"), "java-*"), key=str)
        if ".." not in p.parts and os.path.isdir(real := os.path.realpath(p)) and real != policy.etc_real
        and _within(real, policy.etc_real) and _hard_refuse_reason(real, policy, wide=True) == "non-system /etc path"))


def _bwrap_mounts_and_tail(detached: list[str]) -> tuple[_Pairs, _Pairs, str | None, list[str]]:
    idx = detached.index("--") if "--" in detached else len(detached)
    head, tail, ro, rw, out, i = detached[:idx], detached[idx + 1:], [], [], None, 1
    while i < len(head):
        tok, arity = head[i], _BWRAP_ARITY.get(head[i])
        if arity is None or i + arity >= len(head):
            raise ProgramLocationRefused(f"unsupported or malformed bwrap option in launch argv: {tok!r}")
        out = head[i + 1] if tok == "--chdir" else out
        if tok in ("--ro-bind", "--ro-bind-try"):
            ro.append((head[i + 1], head[i + 2]))
        elif arity == 2 and tok.endswith(("--bind", "--bind-try")):
            rw.append((head[i + 1], head[i + 2]))
        i += 1 + arity
    return ro, rw, out, tail


def _unwrap_prlimit(args: list[str]) -> list[str]:
    i = 1
    while i < len(args) and args[i].startswith("-"):
        i += 1
        if args[i - 1] == "--":
            break
    return args[i:]


def _unwrap_tail(tail: list[str]) -> list[str]:
    extra, cur = [], list(tail)
    for _ in range(6):
        is_br = (len(cur) >= 4 and cur[:2] == ["/bin/sh", "-c"] and cur[3] == "sh"
                 and cur[2] == netproxy.bridge_prelude() + 'exec "$@"')
        is_wt = len(cur) >= 4 and cur[1:4] == ["-c", wine_display.SANDBOX_WAIT, wine_display.SANDBOX_WAIT_FD]
        if is_br or is_wt:
            extra, cur = [*extra, cur[0]], cur[4:]
        elif len(cur) >= 5 and cur[:4] == ["/bin/bash", "-c", wine_display._START_DISPLAY, "wine-display"]:
            extra, cur = [*extra, cur[0], cur[4]], cur[5:]
        elif cur and os.path.basename(cur[0]) == "prlimit":
            extra, cur = [*extra, cur[0]], _unwrap_prlimit(cur)
        else:
            break
    return [*extra, cur[0]] if cur else extra


def _verify_bwrap_mounts(
    ro_pairs: _Pairs, rw_pairs: _Pairs, policy: _ExecPolicy, allowed_ro: set[str], *, empty_dir: str | None = None,
) -> None:
    from .executors import script_support

    bridge = (os.path.realpath(netproxy.bridge_source()), netproxy.SANDBOX_BRIDGE)
    script_io_pair = (os.path.realpath(script_support.script_io_source()), script_support.SANDBOX_SCRIPT_IO)
    empty = empty_dir if empty_dir is not None else os.path.realpath(sandbox._empty_dir())
    run_mask = os.path.join(policy.out_real, ".run") if policy.out_real else None
    masked_run = False
    for src, dst in ro_pairs:
        if src == "/proc" or src in _SYSTEM_RO:
            continue
        real = _assert_direct_path(src, "sandbox mount")
        if run_mask is not None and (real, dst) == (empty, run_mask):
            masked_run = True
        elif real == empty or ((real, dst) not in (bridge, script_io_pair) and real not in allowed_ro):
            _validate_resolved_path(real, "sandbox mount", "command", policy, wide=not os.path.isfile(real))
    if run_mask is not None and not masked_run:
        _refuse("missing .run mask", "sandbox mount", run_mask)
    for src, dst in rw_pairs:
        real = _assert_direct_path(src, "writable mount")
        if dst == netproxy.SANDBOX_SOCKET:
            if (r := _hard_refuse_reason(real, policy, wide=False, scope=_SOCK_SCOPE)) is not None:
                _refuse(r, "network proxy socket", src)
            continue
        _validate_output_root(src, policy) if src == dst else _refuse("outside allowlist", "writable mount", src)


def _strip_mount_root_sep(path: str, pathmod: Any) -> str:
    cleaned = path.rstrip("/\\")
    if not cleaned:
        return path[:1] or path
    if pathmod is ntpath and len(cleaned) == 2 and cleaned[1] == ":" and cleaned[0].isalpha():
        return cleaned + "\\"
    return cleaned


def _same_mount_path(a: str, b: str, pathmod: Any) -> bool:
    return pathmod.normcase(pathmod.normpath(a)) == pathmod.normcase(pathmod.normpath(b))


def _within_mount_root(child: str, parent: str, pathmod: Any) -> bool:
    if pathmod is ntpath:
        c_parts = PureWindowsPath(ntpath.normcase(ntpath.normpath(child))).parts
        p_parts = PureWindowsPath(ntpath.normcase(ntpath.normpath(parent))).parts
        return len(c_parts) >= len(p_parts) and c_parts[: len(p_parts)] == p_parts
    return _within(child, parent)


def _check_mount_root_entry(
    base: str,
    rel_path: str,
    is_link_fn: Callable[[str], bool],
    *,
    pathmod: Any = os.path,
    lexists_fn: Callable[[str], bool] | None = None,
    realpath_fn: Callable[[str], str] | None = None,
) -> str | None:
    lexists = pathmod.lexists if lexists_fn is None else lexists_fn
    realpath = pathmod.realpath if realpath_fn is None else realpath_fn
    base_clean = _strip_mount_root_sep(base, pathmod)
    base_real = realpath(base_clean)
    if not pathmod.isabs(base_clean) or is_link_fn(base_clean) or not _same_mount_path(base_clean, base_real, pathmod):
        raise ProgramLocationRefused(f"wrapper mount_roots root refused: symlink or invalid path ({base})")
    cur = base_clean
    if rel_path:
        for seg in (p for p in re.split(r"[\\/]", rel_path) if p and p != "."):
            cur = pathmod.join(cur, seg)
            if is_link_fn(cur):
                raise ProgramLocationRefused(f"wrapper mount_roots path refused: symlink or junction ({cur})")
    if not lexists(cur):
        return None
    real = realpath(cur)
    if (
        is_link_fn(cur)
        or not _same_mount_path(cur, real, pathmod)
        or not _within_mount_root(real, base_real, pathmod)
    ):
        raise ProgramLocationRefused(f"wrapper mount_roots path refused: symlink or escape ({cur})")
    return real


def _refuse_protected_mount_root(real: str, label: str, *, wide: bool) -> None:
    policy = _base_policy(roots=(real,))
    if (reason := _hard_refuse_reason(real, policy, wide=wide, scope=_RO_SCOPE)) is not None:
        raise ProgramLocationRefused(f"wrapper mount_roots path refused: {_reason_label(reason)} ({label})")
    s_real = os.path.realpath(str(settings.studio_state_dir()))
    ws_real = os.path.realpath(str(settings.studio_workspace()))
    if _within(s_real, real) or (s_real != ws_real and _within(real, s_real)):
        raise ProgramLocationRefused(f"wrapper mount_roots path refused: protected state directory ({label})")


def resolve_mount_roots(
    spec: Any,
    *,
    is_link_fn: Callable[[str], bool] = is_link_or_junction,
) -> tuple[tuple[str, ...], dict[str, str]]:
    """Resolve existing ``run.mount_roots`` entries into ``(ro_mounts, mounted_roots)``."""
    from . import roots
    from .executors import script_support

    pack = getattr(spec, "pack", None)
    meta = getattr(pack, "meta", None)
    run = meta.get("run") if isinstance(meta, Mapping) else None
    raw_mounts = run.get("mount_roots") if isinstance(run, Mapping) else None
    if not raw_mounts:
        return (), {}
    entries = script_support.parse_mount_roots(str(getattr(spec, "name", "")), raw_mounts)
    mapping = roots.configured_roots()
    mounts: list[str] = []
    mounted_roots: dict[str, str] = {}
    for root_name, rel_path in entries:
        base = mapping.get(root_name, "").strip()
        if not base:
            continue
        real = _check_mount_root_entry(base, rel_path, is_link_fn)
        base_real = os.path.realpath(_strip_mount_root_sep(base, os.path))
        if os.path.lexists(base_real):
            _refuse_protected_mount_root(base_real, base, wide=True)
        if real is None:
            continue
        _refuse_protected_mount_root(real, base, wide=not os.path.isfile(real))
        if real not in mounts:
            mounts.append(real)
        mounted_roots[root_name] = base
    return tuple(mounts), dict(sorted(mounted_roots.items()))
