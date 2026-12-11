"""Isolation for the tool process itself.

The declarative adapter keeps a customer from shipping code, but the thing a
customer most wants to integrate IS a program — their tool's binary. That
binary runs, and until now it ran with the service's own reach: `runner.py`
hands it `os.environ.copy()` and the ambient filesystem, with resource limits
as the only boundary. A search engine has no business reading the deployment's
credentials or another customer's data, and it has no business reaching the
network at all.

So this wraps the tool's argv in bubblewrap with a **read whitelist**, which is
the opposite of the bash tool's sandbox on `feat/bash-sandbox-merge`. That one
mounts the root read-only and hides specific paths — fine when the code inside
is ours, wrong when it is not: anything nobody thought to blacklist stays
readable. Here the tool sees the system runtime, its own binary, its declared
inputs, and its output directory. Nothing else exists.

Three choices worth stating:

* **Network off unless the tool declares it and the deployment allows it.** A
  proteomics tool that phones home is either doing telemetry or checking a
  licence; neither should happen inside a customer's run without someone
  deciding it deliberately. The namespace is always unshared; a tool whose spec
  says `network = True`, in a deployment that turned the switch on and is
  running a proxy, additionally gets a Unix socket bridged to that proxy's
  allowlist (service/netproxy.py). Everything else sees an empty namespace.

* **The environment is cleared, not filtered.** A denylist of secret-looking
  variable names is a guess about what a secret is called. `--clearenv` and
  then adding back four names is a statement about what the tool needs.

* **Fail closed for untrusted tools, unchanged for in-tree ones.** Refusing to
  run a customer's binary when isolation is unavailable is correct. Applying
  the same rule to the thirty tools that already run in production would be a
  breaking change dressed as a security fix, so in-tree tools keep their
  current behaviour until a deployment turns this on for them.
"""
from __future__ import annotations

import logging
import os
import shutil
import struct
from collections.abc import Mapping
from contextlib import nullcontext, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .. import platform_layer, wine_display
from ..path_bounds import is_link_or_junction, is_within
from ..platform_layer import bwrap_probe
from . import bounded_walk, netproxy, sandbox, seccomp, toolsandbox_mounts
from .openms_env import DEFAULT_OPENMS_DATA_PATH, OPENMS_DATA_ENV
from .toolsandbox_mounts import (
    _DEV_SHM_SCOPE,
    _SOCK_SCOPE,
    _SYSTEM_RO,
    _WINE_PREFIX_SCOPE,
    ProgramLocationRefused,
    _allowlist_ok,
    _bwrap_mounts_and_tail,
    _check_lib_files,
    _ExecPolicy,
    _hard_refuse_reason,
    _outside_allowlist_reason,
    _refuse,
    _require_no_hardlink,
    _resolve_exe,
    _resolve_exe_paths,
    _system,
    _too_wide,
    _unwrap_tail,
    _validate_extra_ro,
    _validate_inputs,
    _validate_output_root,
    _validate_readonly_extra,
    _validate_resolved_path,
    _validated_jdk_conf,
    _verify_bwrap_mounts,
)
from .toolsandbox_mounts import _within as _within
from .toolsandbox_mounts import picked_pack_scope as picked_pack_scope

logger = logging.getLogger(__name__)

# Kept from the caller's environment. Everything else is dropped, including
# every API key the service happens to hold.
_KEEP_ENV = ("PATH", "HOME", "LANG", "LC_ALL")

ENV_DISABLE = "STUDIO_TOOL_SANDBOX_DISABLED"
ENV_ALLOW_NETWORK = "STUDIO_TOOL_SANDBOX_ALLOW_NETWORK"

# The loader names that mean "this command is a Windows program under wine".
_WINE_LOADERS = frozenset({"wine", "wine64", "wine-stable", "wine-development",
                           "wineloader", "wine-preloader"})

_OPENMS_SHARE_REL = Path(DEFAULT_OPENMS_DATA_PATH).relative_to("/usr")


class SandboxUnavailable(RuntimeError):
    """bubblewrap is missing or unusable. Never downgrade to running unsandboxed."""


def available() -> bool:
    return not platform_layer.IS_WINDOWS and shutil.which("bwrap") is not None


def _sandbox_unavailable_msg() -> str:
    if platform_layer.IS_WINDOWS:
        return (
            "tool sandbox is unavailable on Windows; untrusted workspace/user tool packs require isolation "
            "and cannot run unsandboxed on Windows."
        )
    reason = "bubblewrap (bwrap) is not installed"
    return f"{reason}; untrusted tools require isolation. {bwrap_probe.bwrap_remediation(reason)}"


def probe_sandbox_skip_reason() -> str | None:
    """Return a host-appropriate skip reason when the tool sandbox cannot run a startup probe."""
    if platform_layer.IS_WINDOWS:
        return "the tool sandbox is not available on Windows; untrusted packs cannot be probed unsandboxed."
    bwrap_ok, bwrap_reason = bwrap_functional()
    if not bwrap_ok:
        hint = bwrap_probe.bwrap_remediation(bwrap_reason)
        return f"the tool sandbox is not available on this host ({bwrap_reason}). {hint}"
    return None


def disabled() -> bool:
    """Deployment-level off switch, for hosts where bwrap cannot work."""
    return str(os.environ.get(ENV_DISABLE, "")).strip().lower() in ("1", "true", "yes", "on")


def network_allowed() -> bool:
    """Whether this deployment will bridge a network-declaring tool to the proxy.

    The switch used to mean "share the host's network namespace", which was
    all-or-nothing and reached the host's loopback. It now means "a tool that
    declares `network = True` may have the proxy socket bound in"; the
    namespace is unshared for every tool regardless.
    """
    return str(os.environ.get(ENV_ALLOW_NETWORK, "")).strip().lower() in ("1", "true", "yes", "on")


def wine_runtime(spec) -> bool:
    """Whether this tool runs a program through wine, by its declaration.

    The argv cannot say it reliably: a pack whose program is a Python script
    that calls `wine <tool>.exe` hands the sandbox a python argv, and the prefix
    was left out (`wine: chdir to /root/.wine : No such file or directory`).
    Declared as `runtime: wine`, a wine launcher, `default_binary: wine`, or a
    `.exe` program — unless that file is a Linux program that only carries the
    name, which runs directly.
    """
    if platform_layer.IS_WINDOWS:
        return False
    if getattr(spec, "runtime", "") == "wine":
        return True
    launcher = getattr(spec, "launcher", None)
    binary = str(getattr(spec, "default_binary", "") or "")
    if (os.path.basename(str(launcher or "")) in _WINE_LOADERS
            or os.path.basename(binary) in _WINE_LOADERS):
        return True
    from .toolpacks import file_kind
    return binary.lower().endswith(".exe") and file_kind(binary) != "elf"


_WINE_PREFIX_MSG = {
    "protected directory": ("受保护或过宽的位置", "protected or overly wide location"),
    "too wide": ("受保护或过宽的位置", "protected or overly wide location"),
    "user home directory": ("宿主主目录或过宽的位置", "at or above the home directory"),
    "non-system /etc path": ("沙箱不允许的目录", "non-system /etc path"),
    "thread workspace root": ("跨会话路径", "cross-session workspace"),
}


def _wine_prefix(command, *, declared: bool = False) -> str | None:
    """The wine bottle this command needs bound in, or None when it is not wine.

    The read whitelist has no $HOME, and wine will not start without its prefix:
    `wine: chdir to /root/.wine : No such file or directory`, before any of the
    tool's own code runs. Read-only is enough — wine only warns ("could not save
    registry branch to system.reg") and carries on; the host's prefix is never
    written from inside the sandbox. A prefix that does not exist yet cannot be
    created here either: the deployment initialises one (or points WINEPREFIX at
    one) before the first wine tool runs.

    Bound when the tool declares wine (`wine_runtime`, passed as `declared`), when
    a wine loader is anywhere in the argv (the runner prefixes the command with
    prlimit, so there is no single position it is guaranteed to be in), or when
    the argv hands something a `.exe`.
    """
    if not (declared
            or any(os.path.basename(str(a)) in _WINE_LOADERS for a in command)
            or any(str(a).lower().endswith(".exe") for a in command)):
        return None
    prefix = os.environ.get("WINEPREFIX") or (
        os.path.join(os.environ["HOME"], ".wine") if os.environ.get("HOME") else None)
    if prefix:
        # Judged on the resolved path, like a program's directory: no location echoed.
        real_prefix = os.path.realpath(prefix)
        reason = _hard_refuse_reason(real_prefix, _build_exec_policy(None), wide=True, scope=_WINE_PREFIX_SCOPE)
        if reason is not None:
            zh, en = _WINE_PREFIX_MSG[reason]
            raise ProgramLocationRefused(
                f"wine 前缀位于{zh}，不能挂入沙箱 (the wine prefix is in a {en} and is not bound)"
            )
        return real_prefix
    return prefix


def missing_wine_prefix_message() -> str | None:
    """Why a wine tool cannot be started here when its prefix is absent, else None.

    The sandbox does not create a prefix, but wine would make one wherever it can write
    (about 1 GB), so a start-up check says it is missing before wine is started."""
    home = os.environ.get("HOME")
    prefix = os.environ.get("WINEPREFIX") or (os.path.join(home, ".wine") if home else None)
    if not prefix or os.path.isdir(prefix):
        return None
    return (f"wine: the wine prefix {prefix!r} does not exist; initialise it (wineboot) "
            f"or point WINEPREFIX at one before registering a wine tool; a wine pack's declared "
            f"prefix must already exist at registration, it is never created here")


def _protected() -> list[str]:
    """What the bash sandbox masks, resolved: the built-ins, this product's own
    secrets and STUDIO_SANDBOX_DENY_READ_EXTRA (`sandbox.default_deny_read`)."""
    return [os.path.realpath(p) for p in sandbox._expand_deny_read(sandbox.default_deny_read())]


def _build_exec_policy(pack_root: str | Path | None, *, workspace_root: str | Path | None = None,
                       output_root: str | Path | None = None) -> _ExecPolicy:
    return toolsandbox_mounts.build_exec_policy(
        pack_root, protected=tuple(_protected()), home=_home_real(),
        workspace_root=workspace_root, output_root=output_root,
    )


def _check_program_with_policy(raw_path: str, program: str, policy: _ExecPolicy) -> tuple[list[str], list[str]]:
    if os.path.basename(raw_path.rstrip("/\\")) in ("", ".", ".."):
        raise ProgramLocationRefused(f"the tool's program {program} cannot run in the sandbox: invalid executable path")
    real_exe, exe_dir, target_dir = _resolve_exe_paths(raw_path)
    prefixes = _interpreter_prefixes(raw_path)
    checks = [(real_exe, "file", False), (exe_dir, "directory", True),
              *(([(target_dir, "target directory", True)]) if target_dir != exe_dir else ()),
              *((inst_dir, "installation prefix", True) for inst_dir in prefixes)]
    for cand, what, wide in checks:
        if (r := _hard_refuse_reason(cand, policy, wide=wide, scope=_DEV_SHM_SCOPE)) is not None:
            _refuse(r, what, program)
    for cand, what, _ in checks:
        if not _allowlist_ok(cand, policy):
            _refuse(_outside_allowlist_reason(cand, policy), what, program)
    _require_no_hardlink(real_exe, "file", program, policy)
    return prefixes, _library_dirs(raw_path, prefixes, policy, program=program, needed=_elf_needed(Path(real_exe)))


def resolve_mountable_input(
    path: Path,
    *,
    pack_root: str | Path | None = None,
    workspace_root: str | Path | None = None,
    output_root: str | Path | None = None,
) -> Path | None:
    """Return the validated real mount path ``build_argv`` binds for ``path``, or None if refused."""
    try:
        policy = _build_exec_policy(pack_root, workspace_root=workspace_root, output_root=output_root)
        validated = _validate_inputs((path,), policy)
    except ProgramLocationRefused:
        return None
    if validated:
        return Path(validated[0])
    s = str(path).rstrip("/\\") or str(path)
    return Path(os.path.realpath(s))


def check_program(binary: str, *, pack_root: str | Path | None = None) -> list[str]:
    """Refuse a program the sandbox must not bind; else the interpreter prefixes to bind."""
    policy = _build_exec_policy(pack_root)
    return _check_program_with_policy(binary, binary, policy)[0] if binary else []


def _interpreter_prefixes(binary: str) -> list[str]:
    """The installation an interpreter needs beside its own `bin/`, resolved, read-only.

    A Python outside the system paths (a conda `<prefix>/bin/python3`) finds
    its standard library as `<prefix>/lib/pythonX.Y` relative to itself. With
    only `bin/` bound it dies before running a line: `init_fs_encoding ... No
    module named 'encodings'`. So the prefix is bound — but only when it is a
    Python installation (a standard library, or a venv's `pyvenv.cfg`), not
    every directory that happens to have a `bin/`: `~/.local` has `bin/` and
    `lib/pythonX.Y/site-packages` and much else beside them. A venv's
    interpreter is a link into its base installation; both are bound.

    Every decision is on the resolved path. Deciding on the string while the
    standard-library check followed `..` and links let `/tmp/../bin/python3`,
    or a link to `/`, bind the host's root.
    """
    found: list[str] = []
    home = _home_real()
    joined = binary if os.path.isabs(binary) else os.path.join(os.getcwd(), binary)
    for exe_str in (joined, os.path.realpath(joined)):
        bin_dir = os.path.realpath(os.path.dirname(exe_str))
        if os.path.basename(bin_dir) != "bin":
            continue
        s = os.path.realpath(os.path.dirname(bin_dir))
        prefix = Path(s)
        if _system(s) or _too_wide(s) or (home is not None and _within(home, s)):
            continue      # already visible, too wide, or holds the user's own files
        is_python = (prefix / "pyvenv.cfg").is_file() or any(
            (p / "os.py").is_file()
            for p in bounded_walk.glob(prefix / "lib", "python[0-9]*"))
        if is_python and s not in found:
            found.append(s)
    return found


def _home_real() -> str | None:
    if home := os.environ.get("HOME"):
        return os.path.realpath(home)
    if platform_layer.IS_WINDOWS:
        with suppress(OSError, RuntimeError):
            return os.path.realpath(str(Path.home()))
    return None


def _library_dirs(binary: str, bound: list[str], policy: _ExecPolicy | None = None, *,
                  program: str | None = None, needed: tuple[str, ...] = ()) -> list[str]:
    """`<prefix>/lib` and `<prefix>/lib64` beside a program's non-system `<prefix>/bin`."""
    active, found = (policy or _build_exec_policy(None)), []
    joined = binary if os.path.isabs(binary) else os.path.join(os.getcwd(), binary)
    for exe_str in (joined, os.path.realpath(joined)):
        bin_dir = os.path.realpath(os.path.dirname(exe_str))
        pfx = os.path.realpath(os.path.dirname(bin_dir))
        if (os.path.basename(bin_dir) != "bin" or _system(pfx) or _too_wide(pfx)
                or (active.home and _within(active.home, pfx))):
            continue
        for real in [r for n in ("lib", "lib64")
                     if os.path.isdir(r := os.path.realpath(os.path.join(pfx, n))) and not _system(r)]:
            _validate_resolved_path(real, "library directory", program or binary, active, wide=True)
            _check_lib_files(real, program or binary, active, needed)
            if not any(_within(real, p) for p in bound) and real not in found:
                found.append(real)
    return found


def _elf64_dynamic_needed(fh, sections: list[tuple[int, ...]]) -> tuple[str, ...]:
    out: list[str] = []
    for sec in sections:
        if sec[1] != 6 or sec[6] >= len(sections):
            continue
        fh.seek(sections[sec[6]][4])
        dynstr = fh.read(min(sections[sec[6]][5], 1 << 20))
        fh.seek(sec[4])
        dyn = fh.read(min(sec[5], 1 << 20))
        for off in range(0, len(dyn) - 15, 16):
            tag, val = struct.unpack_from("<qQ", dyn, off)
            if tag == 1 and val < len(dynstr):
                end = dynstr.find(b"\x00", val)
                out.append((dynstr[val:] if end == -1 else dynstr[val:end]).decode("ascii", "ignore"))
    return tuple(out)


def _elf_needed(path: Path) -> tuple[str, ...]:
    """Return ELF64 DT_NEEDED library names for *path*, or ``()`` on malformed/non-ELF files."""
    try:
        with open(path, "rb") as fh:
            eh = fh.read(64)
            if len(eh) < 64 or eh[:4] != b"\x7fELF" or eh[4] != 2 or eh[5] != 1:
                return ()
            shoff, _, _, _, _, entsize, shnum = struct.unpack_from("<QIHHHHH", eh, 40)
            if not shoff or entsize < 64 or shnum > 4096:
                return ()
            fh.seek(shoff)
            sh_bytes = fh.read(shnum * entsize)
            return (_elf64_dynamic_needed(fh, [struct.unpack_from("<IIQQQQII", sh_bytes, i * entsize)
                    for i in range(shnum)]) if len(sh_bytes) >= shnum * entsize else ())
    except (OSError, struct.error, ValueError, OverflowError):
        return ()


def _links_libopenms(path: Path) -> bool:
    return any(n.startswith("libOpenMS") for n in _elf_needed(path))


def _openms_share_for_exe(exe_str: str, *, links_openms: bool, bound: list[str],
                          policy: _ExecPolicy) -> tuple[str | None, str | None] | None:
    bin_dir = os.path.realpath(os.path.dirname(exe_str))
    pfx = Path(os.path.dirname(bin_dir))
    pfx_real = str(pfx)
    if (os.path.basename(bin_dir) != "bin" or _too_wide(pfx_real)
            or (policy.home and _within(policy.home, pfx_real)) or (_system(pfx_real) and not links_openms)):
        return None
    cand, real = pfx / _OPENMS_SHARE_REL, os.path.realpath(pfx / _OPENMS_SHARE_REL)
    if (not os.path.lexists(cand) or not is_within(pfx, cand) or real == pfx_real or not os.path.isdir(real)
            or _hard_refuse_reason(real, policy, wide=True, scope=_DEV_SHM_SCOPE) is not None
            or not _allowlist_ok(real, policy)):
        return None
    return (None if (_system(real) or any(_within(real, p) for p in bound)) else real), real


def _openms_share(exe_src: str, bound: list[str], policy: _ExecPolicy) -> tuple[str | None, str | None]:
    exe_raw = _resolve_exe(exe_src)
    real_exe, exe_dir, _ = _resolve_exe_paths(exe_raw) if exe_raw else ("", "", "")
    if not real_exe or not os.path.exists(real_exe):
        return None, None
    links = _links_libopenms(Path(real_exe))
    cands = (real_exe,) if os.path.dirname(real_exe) == exe_dir else (
        real_exe, os.path.join(exe_dir, os.path.basename(exe_raw)))
    for exe in cands:
        if (res := _openms_share_for_exe(exe, links_openms=links, bound=bound, policy=policy)) is not None:
            return res
    return None, None


def _env_args(wine_prefix: str | None, bridged: bool, openms_data: str | None) -> list[str]:
    args = ["--clearenv", *(tok for n in _KEEP_ENV if (v := os.environ.get(n)) for tok in ("--setenv", n, v))]
    # No TMPDIR (/tmp is tmpfs; host wine-9.0 aborts at startup if TMPDIR is set).
    if wine_prefix:
        args += ["--setenv", "WINEPREFIX", wine_prefix]
    if openms_data:
        args += ["--setenv", OPENMS_DATA_ENV, openms_data]
    return args + (netproxy.sandbox_env_args() if bridged else [])


def display_launcher() -> str | None:
    """Find an Xvfb executable that can be exposed to this sandbox."""
    _, launcher = wine_display.environment({"PATH": os.environ.get("PATH", os.defpath)})
    real = os.path.realpath(launcher) if launcher else None
    if real and not _system(real):
        try:
            _check_program_with_policy(real, real, _build_exec_policy(None))
        except ProgramLocationRefused:
            return None
    return real


def _program_mounts(
    programs: tuple[str | None, ...], pack_root: str | Path | None, *,
    workspace_root: str | Path | None = None, output_root: str | Path | None = None,
) -> tuple[list[str], tuple[str | None, str | None], _ExecPolicy]:
    policy = _build_exec_policy(pack_root, workspace_root=workspace_root, output_root=output_root)
    ro_dirs, openms_info = [], (None, None)
    for prog_src in dict.fromkeys(p for p in programs if p):
        if (exe_raw := _resolve_exe(prog_src)) is None:
            continue
        prefixes, lib_dirs = _check_program_with_policy(exe_raw, prog_src, policy)
        _, exe_dir, target_dir = _resolve_exe_paths(exe_raw)
        cands = ([exe_dir] if not _system(exe_dir) else []) + (
            [target_dir] if not _system(target_dir) and not any(_within(target_dir, p) for p in prefixes) else []
        ) + prefixes + lib_dirs
        ro_dirs.extend(d for d in cands if d and d not in ro_dirs)
        openms_info = _openms_share(exe_raw, prefixes, policy) if openms_info[1] is None else openms_info
    return [tok for d in ro_dirs for tok in ("--ro-bind", d, d)], openms_info, policy


def verify_launch_mounts(argv: list[str], *, programs: tuple[str | None, ...] = (), pack_root: str | Path | None = None,
                         wine: bool = False,
                         mounts: tuple[tuple[str, ...], tuple[Path, ...], str | Path | None] = ((), (), None),
                         empty_dir: str | None = None) -> None:
    """Re-verify programs, inputs, output_root, extra mounts and wine prefix right before spawn."""
    if not (detached := seccomp.detach(argv)) or detached[0] != "bwrap":
        return
    extra_ro, inputs, ws_root = mounts
    ro_pairs, rw_pairs, out_dir, tail = _bwrap_mounts_and_tail(detached)
    _, _, policy = _program_mounts(
        (*programs, *_unwrap_tail(tail)), pack_root, workspace_root=ws_root, output_root=out_dir)
    _validate_extra_ro(extra_ro, policy)
    if out_dir:
        _validate_output_root(out_dir, policy)
    empty = empty_dir if empty_dir is not None else os.path.realpath(sandbox._empty_dir())
    ro_ex = {s for s, _ in _validate_readonly_extra(
        str(policy.own_ws_real or out_dir or "") or None, policy, empty_dir=empty)}
    wx = _wine_prefix(tail, declared=wine)
    allowed = {*([wx] if wx else ()), *_validated_jdk_conf(policy), *_validate_inputs(inputs, policy), *ro_ex}
    _verify_bwrap_mounts(ro_pairs, rw_pairs, policy, allowed, empty_dir=empty)


def build_argv(command: list[str], *, output_root: Path, workspace_root: str | Path | None = None,
               inputs: tuple[Path, ...] = (), extra_ro: tuple[str, ...] = (), binary: str | None = None,
               launcher: str | None = None, pack_root: str | Path | None = None,
               allow_network: bool | None = None, wine: bool = False, capture_status: bool = False) -> list[str]:
    """Wrap `command` so it can read only what it was given."""
    if not available():
        raise SandboxUnavailable(_sandbox_unavailable_msg())
    wants_net = network_allowed() if allow_network is None else allow_network
    proxy_sock = netproxy.proxy_socket() if wants_net else None
    if wants_net and proxy_sock is None:
        logger.warning("toolsandbox: %s names no live proxy socket — offline", netproxy.ENV_PROXY_SOCKET)
    bridged = proxy_sock is not None
    filter_path = seccomp.profile_path(seccomp.profile_for(network=bridged))
    prog_binds, (openms_mount, openms_data), policy = _program_mounts(
        (binary, launcher, command[0] if command else None), pack_root,
        workspace_root=workspace_root, output_root=output_root)
    if bridged and proxy_sock and (r := _hard_refuse_reason(
            os.path.realpath(proxy_sock), policy, wide=False, scope=_SOCK_SCOPE)):
        _refuse(r, "network proxy socket", proxy_sock)
    out = _validate_output_root(output_root, policy)
    empty = os.path.realpath(sandbox._empty_dir())
    ro_extra = _validate_readonly_extra(str(policy.own_ws_real or out), policy, empty_dir=empty)
    proc = ("--proc", "/proc") if sandbox.fresh_proc_mountable(
        shutil.which("bwrap") or "bwrap") else ("--ro-bind", "/proc", "/proc")
    wx = _wine_prefix(command, declared=wine)
    disp = display_launcher() if wine or (command and wine_display.is_wine(command[0])) else None
    ro_paths = list(dict.fromkeys(s for p in [
        *_SYSTEM_RO, *_validated_jdk_conf(policy), *_validate_extra_ro(extra_ro, policy), wx,
        openms_mount, disp if disp and not _system(disp) else None, *_validate_inputs(inputs, policy),
    ] if p and (s := str(p)) and Path(s).exists()))
    argv = [
        "bwrap", "--unshare-user", "--unshare-ipc", "--unshare-uts", "--die-with-parent", "--unshare-pid",
        "--unshare-net", *seccomp.bwrap_args(filter_path), "--dev", "/dev", *proc, "--tmpfs", "/tmp",
        *(netproxy.sandbox_mount_args(os.path.realpath(proxy_sock)) if bridged and proxy_sock else ()),
        *prog_binds, *(tok for p in ro_paths for tok in ("--ro-bind", p, p)), "--bind", out, out,
        *(tok for s, t in ro_extra for tok in ("--ro-bind", s, t)), "--chdir", out,
        *_env_args(wx, bridged, openms_data), "--",
        *(["/bin/sh", "-c", netproxy.bridge_prelude() + 'exec "$@"', "sh"] if bridged else ()),
    ]
    cmd = wine_display.with_display(command, disp) if disp else command
    if capture_status:
        py = next((p for d in ("/usr/local/bin", "/usr/bin", "/bin")
                   if (p := shutil.which("python3", path=d)) and _system(os.path.realpath(p))), None)
        if not py:
            raise SandboxUnavailable("a system Python 3 is needed to report the Wine process status")
        cmd = [py, "-c", wine_display.SANDBOX_WAIT, wine_display.SANDBOX_WAIT_FD, *cmd]
    built = seccomp.attach(argv + cmd, filter_path)
    verify_launch_mounts(built, programs=(binary, launcher), pack_root=pack_root, wine=wine,
                         mounts=(extra_ro, inputs, workspace_root), empty_dir=empty)
    return built


def should_sandbox(tool) -> tuple[bool, str]:
    """(sandbox?, why), decided by where the declaration came from.

    Takes a ToolSpec or a bare name. Prefer the spec: a pack loaded from a
    workspace is not in the global registry, so by name alone it reads as
    in-tree and would run unisolated — the one case that most needs isolation,
    decided by the one argument that cannot see it.
    """
    spec = tool if hasattr(tool, "origin") else None
    if spec is None:
        from .specs import TOOL_SPECS
        spec = TOOL_SPECS.get(tool)
    origin = getattr(spec, "origin", "builtin")
    if origin == "workspace":
        # Not subject to the deployment off-switch: this directory is writable
        # by the agent, so "isolation is inconvenient here" is never a reason.
        return True, "workspace toolpack — written at runtime"
    if disabled():
        return False, f"{ENV_DISABLE} is set"
    if origin == "builtin":
        # Declared under packs/. Its Python is ours and its acceptance is
        # the existing test suite; sandboxing it would change behaviour for every
        # tool that already runs.
        return False, "builtin tool"
    return True, "toolpack — not part of this deployment"


# ── shared pack-script sandbox policy (wrapper form + L4 check scripts) ─────

SCRIPT_INTERPRETERS: tuple[str, ...] = ("python", "python3", "sh", "bash")
SHELL_INTERPRETERS: frozenset[str] = frozenset({"sh", "bash"})
_BWRAP_PROBE_CACHE: dict[str, tuple[bool, str]] = {}


@dataclass(frozen=True, slots=True)
class ScriptSandboxRequest:
    """Parameters for wrapping a pack-hosted script inside the tool sandbox."""

    command: list[str]
    origin: str
    output_root: Path
    inputs: tuple[Path, ...] = ()
    extra_ro: tuple[str, ...] = ()
    pack_root: Path | None = None
    workspace_root: str | Path | None = None
    binary: str | None = None
    launcher: str | None = None
    kind: str = "script"
    use_picked_pack_scope: bool = False


@dataclass(frozen=True, slots=True)
class ScriptSandboxPlan:
    """Structured result of resolving sandbox execution for a pack script."""

    argv: list[str] | None
    sandboxed: bool
    error_code: str | None = None
    error_message: str | None = None


def is_wrapper_pack(spec: Any) -> bool:
    """Whether ``spec`` comes from a pack declaring ``run.form: wrapper``."""
    pack = getattr(spec, "pack", None)
    meta = getattr(pack, "meta", None)
    if not isinstance(meta, Mapping):
        return False
    run = meta.get("run")
    return isinstance(run, Mapping) and run.get("form") == "wrapper"


def resolve_wrapper_launcher(spec: Any, params: Mapping[str, Any]) -> str | None:
    """Resolve optional launcher path from runtime params or ToolSpec declaration."""
    raw = params.get("launcher_path") or getattr(spec, "launcher", None)
    text = str(raw).strip() if raw is not None else ""
    return text or None


def wrapper_mounted_resources(spec: Any) -> tuple[tuple[str, ...], dict[str, str]]:
    """Resolve existing ``run.mount_roots`` entries into ``(ro_mounts, mounted_roots)``."""
    return toolsandbox_mounts.resolve_mount_roots(spec, is_link_fn=is_link_or_junction)


def wrapper_resource_mounts(spec: Any) -> tuple[str, ...]:
    """Resolve existing ``run.mount_roots`` paths for read-only sandbox mounting."""
    return wrapper_mounted_resources(spec)[0]


def resolve_wrapper_sandbox_scope(
    spec: Any,
    workspace_root: str | Path | None = None,
    *,
    extra_ro: tuple[str, ...] = (),
) -> tuple[Path | None, tuple[str, ...], bool]:
    """Return ``(pack_root, extra_ro, use_picked_pack_scope)`` shared by formal launch and dry-run."""
    from . import trust

    res_mounts = wrapper_resource_mounts(spec)
    origin = str(getattr(spec, "origin", "builtin"))
    pack = getattr(spec, "pack", None)
    if origin == "builtin" and pack is not None:
        pack_root: Path | None = pack.suite_dir.resolve()
        use_picked = True
    else:
        pack_root = trust.pack_dir_for(spec, workspace_root)
        use_picked = False
    merged_ro = tuple(dict.fromkeys((
        *([str(pack_root)] if pack_root is not None else ()),
        *res_mounts,
        *extra_ro,
    )))
    return pack_root, merged_ro, use_picked


def resolve_script_interpreter(name: str | None) -> tuple[str | None, str | None]:
    """Resolve an allowlisted pack-script interpreter via ``toolpacks.resolve_bare_program``."""
    from . import toolpacks

    chosen = "python3" if name is None else str(name)
    if chosen not in SCRIPT_INTERPRETERS:
        return None, f"unsupported script interpreter {chosen!r}"
    resolved = toolpacks.resolve_bare_program(chosen)
    if resolved:
        return resolved, None
    return None, f"script interpreter {chosen!r} is not available on this host"


def check_shell_script_lf(path: Path, interpreter: str | None) -> str | None:
    """Reject CRLF line endings in shell scripts (``sh``/``bash``)."""
    chosen = "python3" if interpreter is None else str(interpreter)
    if chosen not in SHELL_INTERPRETERS:
        return None
    try:
        raw = path.read_bytes()
    except OSError as exc:
        return f"cannot read shell script {path.name!r}: {exc}"
    if b"\r\n" in raw:
        return f"shell script {path.name!r} contains CRLF line endings; convert to LF"
    return None


def bwrap_functional() -> tuple[bool, str]:
    """Probe whether ``bwrap`` can create user and network namespaces on this host."""
    bwrap_path = shutil.which("bwrap")
    if not bwrap_path:
        return False, "bubblewrap (bwrap) is not installed"
    cached = _BWRAP_PROBE_CACHE.get(bwrap_path)
    if cached is not None:
        return cached
    result = bwrap_probe.probe_bwrap(which=lambda _name: bwrap_path)
    # Cache only positive results so recovery (e.g. sysctl or transient timeout) takes effect immediately.
    if result[0]:
        _BWRAP_PROBE_CACHE[bwrap_path] = result
    return result


def script_sandbox_status() -> tuple[bool, str]:
    """Return ``(available, reason)`` for running a pack script inside the tool sandbox."""
    if platform_layer.IS_WINDOWS:
        return False, "Windows host has no bwrap tool sandbox"
    if sandbox.is_desktop():
        return False, "Linux desktop profile disables the tool sandbox"
    if disabled():
        return False, f"tool sandbox is disabled via {ENV_DISABLE}"
    if not available():
        return False, "bubblewrap (bwrap) is not installed"
    return bwrap_functional()


def script_sandbox_unavailable_message(kind: str = "script") -> str:
    """Shared fail-closed refusal message matching L4 check-script wording."""
    return f"tool sandbox is unavailable; refusing to execute {kind} for non-builtin pack"


def script_sandbox_refusal(origin: str, *, kind: str = "script") -> str | None:
    """Return a refusal message when a non-builtin pack script lacks a working tool sandbox."""
    if origin == "builtin":
        return None
    ok, _reason = script_sandbox_status()
    return None if ok else script_sandbox_unavailable_message(kind)


def prepare_script_sandbox(req: ScriptSandboxRequest) -> ScriptSandboxPlan:
    """Wrap a pack script command in bubblewrap or return a structured failure/direct plan."""
    ok, _reason = script_sandbox_status()
    if not ok:
        if req.origin != "builtin":
            return ScriptSandboxPlan(
                argv=None,
                sandboxed=False,
                error_code="SANDBOX_UNAVAILABLE",
                error_message=script_sandbox_unavailable_message(req.kind),
            )
        return ScriptSandboxPlan(argv=list(req.command), sandboxed=False)
    ro_mounts = tuple(dict.fromkeys((*( [str(req.pack_root)] if req.pack_root is not None else ()), *req.extra_ro)))
    scope = (
        picked_pack_scope(req.pack_root)
        if req.use_picked_pack_scope and req.pack_root is not None
        else nullcontext()
    )
    binary = req.binary or (req.command[0] if req.command else None)
    try:
        with scope:
            wrapped = build_argv(
                req.command,
                output_root=req.output_root,
                workspace_root=req.workspace_root,
                inputs=req.inputs,
                extra_ro=ro_mounts,
                binary=binary,
                launcher=req.launcher,
                pack_root=req.pack_root,
                allow_network=False,
            )
    except SandboxUnavailable:
        if req.origin != "builtin":
            return ScriptSandboxPlan(
                argv=None,
                sandboxed=False,
                error_code="SANDBOX_UNAVAILABLE",
                error_message=script_sandbox_unavailable_message(req.kind),
            )
        return ScriptSandboxPlan(argv=list(req.command), sandboxed=False)
    except ProgramLocationRefused as exc:
        return ScriptSandboxPlan(
            argv=None, sandboxed=False, error_code="TOOL_LOCATION_REFUSED", error_message=str(exc),
        )
    except sandbox.SandboxConfigError as exc:
        return ScriptSandboxPlan(
            argv=None, sandboxed=False, error_code="SANDBOX_CONFIG_ERROR", error_message=str(exc),
        )
    from .executors import script_support

    wrapped = _inject_bwrap_args(
        wrapped,
        (
            "--ro-bind", script_support.script_io_source(), script_support.SANDBOX_SCRIPT_IO,
            "--setenv", "PYTHONPATH", script_support.SANDBOX_SCRIPT_IO_DIR,
        ),
    )
    return ScriptSandboxPlan(argv=wrapped, sandboxed=True)


def _inject_bwrap_args(argv: list[str], extra_args: tuple[str, ...] | list[str]) -> list[str]:
    if not extra_args:
        return list(argv)
    detached = seccomp.detach(argv)
    prefix_len = len(argv) - len(detached)
    if not detached or detached[0] != "bwrap" or "--" not in detached:
        return list(argv)
    sep = detached.index("--")
    return [*argv[:prefix_len], *detached[:sep], *extra_args, *detached[sep:]]


def inject_bwrap_env(argv: list[str], extra_env: Mapping[str, str]) -> list[str]:
    """Insert ``--setenv`` entries before ``--`` when ``argv`` is wrapped in bubblewrap."""
    if not extra_env:
        return list(argv)
    pairs = [tok for key, val in sorted(extra_env.items()) for tok in ("--setenv", str(key), str(val))]
    return _inject_bwrap_args(argv, pairs)
