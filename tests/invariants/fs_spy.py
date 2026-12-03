"""Records content-level filesystem operations on paths that leave the allowed roots.

I11 asks "is an out-of-bounds payload refused BEFORE any file is read or written?".
This spy answers it from the OS side, independent of what the handler says:

* it wraps the calls through which Python opens, lists, creates, renames, deletes or
  links files (``open``, ``os.open``, ``os.scandir``/``listdir``, ``mkdir``, ``rename``,
  ``replace``, ``unlink``, ``remove``, ``rmdir``, ``symlink``, ``link``, ``truncate``);
  everything built on them (``Path.read_text``, ``shutil``, ``os.walk``, ``glob``) is
  seen through them;
* each call's argument is resolved (symlinks followed) with the ORIGINAL ``realpath``;
  the call is recorded when the resolved path, or the argument itself, carries the
  payload marker (``MARK``) and does not lie under an allowed root.

Metadata-only probes (``stat``, ``lstat``, ``readlink``, ``exists``, ``realpath``) are
deliberately not hooked: resolving a candidate path to decide whether it is inside a
root needs them, and they read no content. The spy never refuses a call, it records.
"""
from __future__ import annotations

import builtins
import contextlib
import io
import os
from pathlib import Path
from typing import Iterator

MARK = "i11mark"          # lower-case; every dangerous payload and the sentinel dir carry it

_real_realpath = os.path.realpath
_OS_CALLS = ("open", "scandir", "listdir", "mkdir", "rename", "replace", "unlink", "remove",
             "rmdir", "symlink", "link", "truncate")


def _within(root: str, p: str) -> bool:
    root = root.rstrip(os.sep)
    return p == root or p.startswith(root + os.sep)


@contextlib.contextmanager
def watch(allowed_roots: list[Path]) -> Iterator[list[tuple[str, str, str]]]:
    """Yield the event list ``(op, argument, resolved)``."""
    roots = [_real_realpath(str(r)) for r in allowed_roots]
    events: list[tuple[str, str, str]] = []

    def check(op: str, target) -> None:
        if isinstance(target, int) or target is None:
            return
        try:
            arg = os.fsdecode(os.fspath(target))
        except (TypeError, ValueError):
            return
        if "\0" in arg:
            return        # Python refuses an embedded NUL before any syscall: no file is touched
        try:
            real = _real_realpath(arg)
        except (ValueError, OSError):
            real = os.path.abspath(arg)
        low = (arg + "\0" + real).lower()
        if MARK in low and not any(_within(r, real) for r in roots):
            events.append((op, arg, real))

    saved: list[tuple[object, str, object]] = []

    def patch(owner, name, make) -> None:
        orig = getattr(owner, name)
        saved.append((owner, name, orig))
        setattr(owner, name, make(orig))

    def wrap_first(op):
        def make(orig):
            def inner(path=None, *a, **k):
                check(op, path)
                return orig(path, *a, **k) if path is not None else orig(*a, **k)
            return inner
        return make

    def wrap_two(op):
        def make(orig):
            def inner(src, dst, *a, **k):
                check(op, src)
                check(op, dst)
                return orig(src, dst, *a, **k)
            return inner
        return make

    patch(builtins, "open", wrap_first("open"))
    patch(io, "open", wrap_first("open"))
    for name in _OS_CALLS:
        if not hasattr(os, name):
            continue
        patch(os, name, wrap_two(name) if name in ("rename", "replace", "symlink", "link") else wrap_first(name))
    try:
        yield events
    finally:
        for owner, name, orig in reversed(saved):
            setattr(owner, name, orig)
