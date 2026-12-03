"""A spy that refuses — and records — every filesystem mutation and process start.

Used to hold the validation preview to "compute the argv, touch nothing"
(D148). Patched where Python actually reaches the OS:

* opening for write: `open` / `io.open` in a writing mode, `io.FileIO` in a
  writing mode, `os.open` with a writing flag;
* writing through a descriptor that is already open: `os.write`, `os.pwrite`,
  `os.writev`, `os.sendfile`, `os.copy_file_range`, `os.splice`,
  `os.ftruncate`, `os.fchmod`, `os.fchown`;
* changing the tree: mkdir / makedirs / symlink / link / rename / replace /
  unlink / remove / rmdir / truncate / chmod / chown / utime / mkfifo / mknod /
  setxattr / removexattr;
* copying with `_winapi.CopyFile2`, which `shutil.copy2` uses on Windows
  (3.12+) instead of opening the destination;
* temporary files and directories at tempfile's own entry (`mkstemp` and what
  is built on it, `mkdtemp`): on Windows tempfile reads a PermissionError from
  `os.open` / `os.mkdir` as a name that is taken and tries another, up to
  `TMP_MAX` (2**31 - 1) times, so a refusal one level down never surfaced —
  the test spun until its timeout (desk-WGREEN, winpc);
* starting a process: `subprocess.Popen.__init__` (under which `run`,
  `check_output` and asyncio's subprocess transports all go), `os.system`,
  `os.popen`, `os.posix_spawn[p]`, `os.fork[pty]`, `os.exec*`, `os.spawn*`.

The event is appended BEFORE anything else happens and its arguments are
rendered defensively: cx's second review found the first version called
`repr()` on the half-built Popen, which raised AttributeError first, so a
process start was refused but never recorded. The refusal (PermissionError)
keeps a missed guard from changing the disk while the test runs;
tests/service/test_preview_spy_selftest.py drives each entry point.
"""
from __future__ import annotations

import builtins
import contextlib
import io
import os
import subprocess
import tempfile
from typing import Iterator

try:
    import _winapi
except ImportError:                            # not Windows
    _winapi = None

_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
_OS_CALLS = (
    "mkdir", "makedirs", "symlink", "link", "rename", "replace", "unlink", "remove",
    "rmdir", "truncate", "chmod", "chown", "lchown", "utime", "mkfifo", "mknod",
    "setxattr", "removexattr",
    "write", "pwrite", "writev", "pwritev", "sendfile", "copy_file_range", "splice",
    "ftruncate", "fchmod", "fchown",
    "system", "popen", "posix_spawn", "posix_spawnp", "fork", "forkpty",
    "execv", "execve", "execvp", "execvpe", "spawnv", "spawnve", "spawnvp", "spawnvpe",
)


def _safe(args: tuple) -> str:
    parts = []
    for a in args[:2]:
        try:
            parts.append(repr(a)[:120])
        except Exception:                      # noqa: BLE001 — never let rendering hide the event
            parts.append(f"<{type(a).__name__}>")
    return ", ".join(parts)


def _writing_mode(mode: object) -> bool:
    return any(c in str(mode) for c in "wax+")


@contextlib.contextmanager
def forbid_side_effects() -> Iterator[list[tuple[str, str]]]:
    events: list[tuple[str, str]] = []
    saved: list[tuple[object, str, object]] = []

    def refuse(name: str, shown: tuple) -> None:
        events.append((name, _safe(shown)))
        raise PermissionError(f"preview spy refused {name}")

    def patch(owner: object, name: str, when=None, shown=lambda a: a) -> None:
        real = getattr(owner, name)
        saved.append((owner, name, real))

        def spy(*args, **kwargs):
            if when is None or when(*args, **kwargs):
                refuse(name, shown(args))
            return real(*args, **kwargs)

        setattr(owner, name, spy)

    patch(builtins, "open", lambda file, mode="r", *a, **k: _writing_mode(mode))
    patch(io, "open", lambda file, mode="r", *a, **k: _writing_mode(mode))
    patch(os, "open", lambda path, flags, *a, **k: bool(flags & _WRITE_FLAGS))
    for name in _OS_CALLS:
        if hasattr(os, name):
            patch(os, name)
    patch(tempfile, "_mkstemp_inner")
    patch(tempfile, "mkdtemp")
    if _winapi is not None and hasattr(_winapi, "CopyFile2"):
        # shutil.copy2 on Windows (3.12+) copies with CopyFile2, past `open`.
        patch(_winapi, "CopyFile2")
    # `self` is a Popen whose __init__ has not run: never render it.
    patch(subprocess.Popen, "__init__", shown=lambda a: a[1:])

    real_fileio = io.FileIO

    class _SpyFileIO(real_fileio):             # type: ignore[misc, valid-type]
        def __init__(self, file, mode="r", *a, **k):
            if _writing_mode(mode):
                refuse("FileIO", (file, mode))
            super().__init__(file, mode, *a, **k)

    saved.append((io, "FileIO", real_fileio))
    io.FileIO = _SpyFileIO                     # type: ignore[misc]
    try:
        yield events
    finally:
        for owner, name, real in reversed(saved):
            setattr(owner, name, real)
