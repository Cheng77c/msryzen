"""Windows Git Bash: which bash, how one agent command is started, how that bash reads a path.

Which bash: the ``usr\bin\bash.exe`` of the PortableGit the package ships, named by
an absolute path from ``STUDIO_GIT_ROOT``. Never looked up on PATH, where
``bash`` is ``System32\bash.exe`` (the WSL launcher). Not ``bin\bash.exe``: that
wrapper prepends its own directories to the PATH this module fixes.

The command line is built here with every argument quoted and handed to
``winlaunch --command-line`` untouched: an MSYS program re-parses its command
line and would otherwise expand ``*``, ``{a,b}`` and ``@file`` itself, so bash
would run another string than the approval gate judged.

The environment is a whitelist (service secrets stay behind) with UTF-8 fixed.
"""
from __future__ import annotations

import ntpath
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from topdown_agent.common import atomic
from topdown_agent.platform_layer import IS_WINDOWS

GIT_ROOT_VAR = "STUDIO_GIT_ROOT"

#: The variables of PASSTHROUGH that hold a path: the approval side expands them as Git Bash will.
PATH_VARS: tuple[str, ...] = (
    "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "PROGRAMDATA",
)
#: Taken from the service's environment when present, never invented.
PASSTHROUGH: tuple[str, ...] = (*PATH_VARS, "USERNAME")
PATHEXT = ".COM;.EXE;.BAT;.CMD"
LANG = "C.UTF-8"

_DRIVE_ABS = re.compile(r"^[A-Za-z]:[\\/]")


class GitBashUnavailable(RuntimeError):
    """No usable Git Bash is configured; nothing is started."""


class ShellInWorkspace(GitBashUnavailable):
    """The configured Git Bash lies inside the workspace, where a command could replace it."""


def _plain_absolute(path: str) -> bool:
    """`X:\\…` only: not UNC, not `\\\\?\\`, not drive-relative, not rooted-without-drive."""
    return bool(_DRIVE_ABS.match(path)) and "\0" not in path


def git_root(environ: Mapping[str, str] | None = None) -> str:
    env = os.environ if environ is None else environ
    raw = (env.get(GIT_ROOT_VAR) or "").strip()
    if not raw:
        raise GitBashUnavailable(f"{GIT_ROOT_VAR} is not set: no Git Bash is configured")
    if not _plain_absolute(raw):
        raise GitBashUnavailable(
            f"{GIT_ROOT_VAR} must be an absolute drive path (X:\\...), got {raw!r}")
    return ntpath.normpath(raw)


def bash_exe(root: str) -> str:
    return ntpath.join(root, "usr", "bin", "bash.exe")


def shell_problem(environ: Mapping[str, str] | None = None) -> str | None:
    """Why the bash tool cannot run here, or None. Only Windows depends on a bundled bash."""
    if not IS_WINDOWS:
        return None
    try:
        exe = bash_exe(git_root(environ))
    except GitBashUnavailable as exc:
        return str(exc)
    return None if os.path.isfile(exe) else f"the bundled Git Bash is missing: {exe}"


_PYTHON3_SHIM = b'#!/bin/sh\nexec python "$@"\n'


def python3_shim_dir(parent: str) -> str | None:
    """A directory holding an extensionless ``python3`` that runs ``python``, or None.

    Windows Python has no ``python3``, while skills and scripts are written with
    it. The directory is the product's own, outside the workspace (unless the
    workspace holds the state dir). Checked before every command, not cached: a
    failed write is tried again and a changed forwarder is put back.
    """
    d = os.path.join(parent, "shims")
    path = os.path.join(d, "python3")
    try:
        with open(path, "rb") as fh:
            if fh.read() == _PYTHON3_SHIM:
                return d
    except OSError:
        pass
    try:
        atomic.write_bytes_atomic(path, _PYTHON3_SHIM, mode=0o755)
    except OSError:
        return None
    return d


def _under(path: str, root: str) -> bool:
    p = ntpath.normcase(ntpath.normpath(path))
    r = ntpath.normcase(ntpath.normpath(root))
    return p == r or p.startswith(r.rstrip("\\") + "\\")


def windows_env(*, cwd: str, path_dirs: Sequence[str], own_dirs: Sequence[str] = (),
                environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """The whole environment of one program the agent starts on Windows.

    *own_dirs* (after *path_dirs* on PATH) hold only files the product rewrites before each start,
    so they stay on PATH even inside the workspace.
    """
    src = os.environ if environ is None else environ
    upper = {k.upper(): v for k, v in src.items()}      # Windows names are case-insensitive
    env = {name: upper[name] for name in PASSTHROUGH if upper.get(name)}
    sysroot = env.setdefault("SYSTEMROOT", r"C:\Windows")
    env.setdefault("WINDIR", sysroot)
    system = [ntpath.join(sysroot, "System32"), sysroot, ntpath.join(sysroot, "System32", "Wbem")]
    # A directory inside the workspace on PATH would let the workspace shadow a tool.
    env["PATH"] = ";".join([*(d for d in path_dirs if not _under(d, cwd)), *own_dirs,
                            *(d for d in system if not _under(d, cwd))])
    env["PATHEXT"] = PATHEXT
    env["COMSPEC"] = ntpath.join(sysroot, "System32", "cmd.exe")
    if "USERPROFILE" in env:
        env["HOME"] = env["USERPROFILE"]
    env["LANG"] = LANG
    # Python reads files and writes pipes in UTF-8, not the ANSI code page.
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    # The runtime directory must stay as shipped (no __pycache__ written into it) and a
    # user-site package must not shadow the runtime's own.
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    return env


def quote_arg(arg: str) -> str:
    """One argument, always quoted, the way MSYS reads it back.

    Not the MSVCRT rules: inside double quotes MSYS turns a doubled backslash
    into one whatever follows, so every backslash and every quote is escaped.
    """
    return '"' + arg.replace("\\", "\\\\").replace('"', '\\"') + '"'


@dataclass(frozen=True)
class ShellSpawn:
    executable: str          # absolute bash.exe: CreateProcess's lpApplicationName
    argv: tuple[str, ...]    # for logs and tests
    command_line: str        # what CreateProcess gets: every argument quoted
    env: dict[str, str]
    cwd: str


def shell_spawn(command: str, *, cwd: str, path_dirs: Sequence[str] = (), own_dirs: Sequence[str] = (),
                environ: Mapping[str, str] | None = None) -> ShellSpawn:
    """How to start ``bash --norc --noprofile -c <command>`` in *cwd* on Windows.

    ``--norc --noprofile`` for the same reason as on Linux
    (sandbox.build_direct_argv): an rc file would put back what the environment
    whitelist took out. *path_dirs* follow Git's own directories on PATH, which is
    how a script's ``python`` and ``python3`` become the runtime's.
    """
    root = git_root(environ)
    exe = bash_exe(root)
    if _under(exe, cwd):
        raise ShellInWorkspace(f"the configured Git Bash ({exe}) is inside the workspace")
    argv = (exe, "--norc", "--noprofile", "-c", command)
    dirs = [ntpath.join(root, "usr", "bin"), ntpath.join(root, "mingw64", "bin")]
    dirs.extend(path_dirs)
    return ShellSpawn(
        executable=exe, argv=argv, command_line=" ".join(quote_arg(a) for a in argv),
        env=windows_env(cwd=cwd, path_dirs=dirs, own_dirs=own_dirs, environ=environ), cwd=cwd)


# ── how this bash reads a path (for the approval side) ──────────────────────

_RESERVED = frozenset(
    {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
    | {f"COM{i}" for i in range(1, 10)} | {f"LPT{i}" for i in range(1, 10)})
_SHORT_NAME = re.compile(r"~\d")
_MSYS_DRIVE = re.compile(r"^/([A-Za-z])(/|$)")
_DRIVE_RELATIVE = re.compile(r"^[A-Za-z]:(?![\\/])")


def special_form(raw: str) -> str | None:
    """Why *raw* is a Windows path form the gate does not reason about, or None.

    UNC and ``\\\\?\\`` / ``\\\\.\\`` device paths (also written ``//``),
    drive-relative ``C:foo``, alternate data streams (``f.txt:s``), reserved
    device names (``NUL``, ``COM1.txt``), 8.3 short names (``PROGRA~1``) and
    components ending in a dot or space (Windows drops those, so ``a.`` is
    ``a``). Each has a second spelling of the same file or no file at all.
    """
    s = raw.replace("\\", "/")
    if s.startswith("//"):
        return "UNC or device path"
    if _DRIVE_RELATIVE.match(raw):
        return "drive-relative path"
    rest = s[2:] if _DRIVE_ABS.match(raw) else s
    if ":" in rest:
        return "alternate data stream"
    for part in rest.split("/"):
        if not part or part in (".", ".."):
            continue
        if part[-1] in ". ":
            return "trailing dot or space"
        if part.split(".", 1)[0].upper().rstrip(" ") in _RESERVED:
            return "reserved device name"
        if _SHORT_NAME.search(part):
            return "8.3 short name"
    return None


def to_windows(raw: str, *, cwd: str, root: str | None,
               temp: str | None) -> str | None:
    """*raw* as this bash would open it, as an absolute Windows path — or None
    when that cannot be determined (special forms, unknown mounts).

    MSYS rules with Git for Windows' mounts: ``/c/x`` is ``C:\\x``, and so is
    ``/proc/cygdrive/c/x`` (the cygdrive prefix, ``/`` in Git for Windows); ``/tmp`` is
    the user's TEMP (``usertemp`` in /etc/fstab); ``/usr/bin`` is also ``/bin``;
    any other rooted path is under the Git root. The rest of ``/dev`` and ``/proc`` are
    not files. Relative paths are against *cwd*.
    """
    if not raw or special_form(raw) is not None:
        return None
    s = re.sub(r"^/proc/cygdrive(?=/|$)", "", raw.replace("\\", "/")) or "/"
    if _DRIVE_ABS.match(raw):
        p = s
    elif s.startswith("/"):
        m = _MSYS_DRIVE.match(s)
        head = s.split("/", 2)[1]
        if m:
            p = f"{m.group(1).upper()}:/{s[3:]}"
        elif head in ("dev", "proc"):
            return None
        elif head == "tmp":
            if not temp:
                return None
            p = temp.replace("\\", "/") + s[4:]
        elif root is None:
            return None
        else:
            if head in ("bin", "lib"):
                s = "/usr" + s
            p = root.replace("\\", "/") + s
    else:
        p = cwd.replace("\\", "/") + "/" + s
    return ntpath.normpath(p)


def inside(path: str, root: str) -> bool:
    """Is Windows path *path* equal to or under *root* (case-insensitive)?"""
    return _under(path, root)
