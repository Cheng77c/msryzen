"""Windows Git Bash configuration and path resolution helpers."""
from __future__ import annotations

import ntpath
import os
import re
from collections.abc import Mapping

GIT_ROOT_VAR = "STUDIO_GIT_ROOT"

_DRIVE_ABS = re.compile(r"^[A-Za-z]:[\\/]")


class GitBashUnavailable(RuntimeError):
    """No usable Git Bash is configured; nothing is started."""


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


def _under(path: str, root: str) -> bool:
    p = ntpath.normcase(ntpath.normpath(path))
    r = ntpath.normcase(ntpath.normpath(root))
    return p == r or p.startswith(r.rstrip("\\") + "\\")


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

    MSYS rules with Git for Windows' mounts: ``/c/x`` is ``C:\\x``; ``/tmp`` is
    the user's TEMP (``usertemp`` in /etc/fstab); ``/usr/bin`` is also ``/bin``;
    any other rooted path is under the Git root. ``/dev`` and ``/proc`` are
    not files. Relative paths are against *cwd*.
    """
    if not raw or special_form(raw) is not None:
        return None
    s = raw.replace("\\", "/")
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
