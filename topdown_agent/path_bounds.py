"""Path-bounds helpers (M7): one place that decides "may this string name a
place under that directory".

Two kinds of check:

* ``check_ident`` — an identifier that becomes ONE path component (upload id,
  template id, step id). Only ``[A-Za-z0-9_-]``, bounded length; ``/``, ``\\``,
  ``.`` and ``..`` can never pass.
* ``resolve_within`` / ``is_within`` — a path that must end up under a root.
  Both sides are resolved (symlinks, Windows junctions), so a link inside the
  root pointing outside it is refused. Windows comparison is case-insensitive,
  and a UNC / device path is refused unless the root itself is one.
"""
from __future__ import annotations

import logging
import ntpath
import os
import re
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

_IDENT_RE = re.compile(r"^[A-Za-z0-9_-]+$")
MAX_IDENT_LEN = 64


class PathBoundsError(ValueError):
    """A name or path falls outside what the caller allows.

    ``what`` names the refused input (``"upload directory"``). The message may quote the
    caller's own input but never a resolved path or a root of this server."""

    def __init__(self, message: str, what: str = "path") -> None:
        super().__init__(message)
        self.what = what


#: Windows device names: ``CON.txt`` is still the console there. Refused on every platform,
#: so a name that is fine on this host cannot become a device on the next one.
_DEVICE_RE = re.compile(r"(?i)^(con|prn|aux|nul|com[1-9]|lpt[1-9])$")


def is_device_name(name: str) -> bool:
    """True when ``name`` (or its stem, before the first dot) is a Windows device name."""
    return bool(_DEVICE_RE.match(name.split(".", 1)[0].rstrip(" ")))


def _shown(value: object, limit: int = 64) -> str:
    text = value if isinstance(value, str) else repr(value)
    return repr(text if len(text) <= limit else text[:limit] + "...")


def check_ident(value: object, what: str = "identifier", *, max_len: int = MAX_IDENT_LEN) -> str:
    """Return ``value`` if it is a safe single path component, else raise."""
    text = value if isinstance(value, str) else ""
    if (not text or len(text) > max_len or not _IDENT_RE.fullmatch(text)
            or _DEVICE_RE.match(text)):
        raise PathBoundsError(
            f"{what} {_shown(value)} is not allowed: letters, digits, '_' and '-' only, "
            f"1 to {max_len} characters, not a device name",
            what,
        )
    return text


def check_path_text(value: object, what: str = "path", *, max_len: int = 4096) -> str:
    """Return ``value`` if it is usable as a path string at all: a ``str`` with no NUL byte
    and at most ``max_len`` characters. Separators, drive letters and UNC prefixes are
    allowed here (the caller decides *where* the path may point, see ``resolve_within``);
    what is refused cannot be a path on any platform and would crash the OS call."""
    if not isinstance(value, str) or not value or "\x00" in value or len(value) > max_len:
        raise PathBoundsError(f"{what} is not a usable path (empty, NUL byte, or over {max_len} characters)",
                              what)
    return value


def _is_unc(p: Path) -> bool:
    s = str(p)
    return s.startswith("\\\\") or s.startswith("//")


def _key(p: Path) -> str:
    return os.path.normcase(str(p))


_WIN_STYLE_RE = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\|//)")
_VERBATIM = "\\\\?\\"
_VERBATIM_UNC = "\\\\?\\UNC\\"


def path_key(path: str | os.PathLike) -> str:
    """The one identity of a path text, for "are these the same file" (no disk access).

    The host's rule (``_key``) for a host path; the Windows rule (case-insensitive, ``\\`` and
    ``/`` alike, ``.``/``..`` folded, a ``\\\\?\\`` prefix dropped) for a text written the Windows
    way, even when this host is not Windows (a manifest made on one machine, read on another).
    8.3 short names need the disk and are not resolved here."""
    s = os.fspath(path)
    if s.startswith(_VERBATIM_UNC):
        s = "\\\\" + s[len(_VERBATIM_UNC):]
    elif s.startswith(_VERBATIM):
        s = s[len(_VERBATIM):]
    if _WIN_STYLE_RE.match(s):
        return ntpath.normcase(ntpath.normpath(s))
    return _key(Path(os.path.normpath(s)))


def str_within(root: str, candidate: str, *, windows: bool | None = None) -> bool:
    """Pure string rule behind every containment test here: ``candidate`` is ``root`` or
    lies under it, compared after normalising case (Windows) and on a separator boundary
    (``/a/b2`` is not under ``/a/b``). Nothing is resolved or touched on disk; callers
    that need links followed use ``is_within``. ``windows`` forces the Windows rule
    (case-insensitive, ``\\`` and ``/`` both separators) or the POSIX one; default is the host's."""
    win = (os.name == "nt") if windows is None else windows
    if win:
        rk, ck = ntpath.normcase(root).replace("/", "\\"), ntpath.normcase(candidate).replace("/", "\\")
        sep = "\\"
    else:
        rk, ck, sep = root, candidate, "/"
    # POSIX: only "/" is a separator, a backslash is part of a name. Windows: "/" was folded into "\\" above.
    rk, ck = rk.rstrip(sep), ck.rstrip(sep)
    return ck == rk or ck.startswith(rk + sep)


def _resolve_bound(path: str | os.PathLike[str]) -> Path:
    if sys.platform == "win32" and os.name == "nt":
        return resolve_windows_path(path)
    return Path(path).resolve()


def is_within(root: str | os.PathLike, candidate: str | os.PathLike) -> bool:
    """True when ``candidate`` resolves to ``root`` itself or something under it."""
    try:
        r = _resolve_bound(root)
        c = _resolve_bound(candidate)
    except (OSError, RuntimeError, ValueError):
        return False
    if _is_unc(c) and not _is_unc(r):
        return False
    return str_within(str(r), str(c))


def contains_resolved(root: str | os.PathLike, real: str | os.PathLike) -> bool:
    """Like ``is_within`` but ``real`` is NOT resolved again: it must already be the final
    path of something (e.g. read from an open handle). Re-resolving it would follow a link
    swapped in after the open and judge a different file than the one held, so only
    ``root`` is resolved."""
    try:
        r = _resolve_bound(root)
    except (OSError, RuntimeError, ValueError):
        return False
    c = Path(real)
    if _is_unc(c) and not _is_unc(r):
        return False
    return str_within(str(r), str(c))


def resolve_within(root: str | os.PathLike, candidate: str | os.PathLike,
                   what: str = "path") -> Path:
    """Return the resolved ``candidate``; raise ``PathBoundsError`` if outside ``root``.

    The error names only ``what``; both paths go to the log, not to the caller."""
    if not is_within(root, candidate):
        logger.info("%s %s is outside %s", what, candidate, root)
        raise PathBoundsError(f"{what} is outside the allowed directory", what)
    return _resolve_bound(candidate)


# ── P0-11 (session deletion) additions ───────────────────────────────────────
#
# Deleting needs three things ``is_within`` cannot say, because it resolves both
# sides and so follows a link to wherever it points:
#
# * is this leaf a link or a junction (delete the link, never what it points at)?
# * is the path under a root *without* following the leaf?  A staged input that
#   is a symlink to the user's raw data resolves outside every root, and that is
#   exactly the entry we must be able to remove — as a link.
# * remove a tree without ever descending into a link, and without ever
#   deleting a root itself.

import stat
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable


def is_link_or_junction(path: str | os.PathLike) -> bool:
    """True for a symlink, and on Windows also for a junction / reparse point."""
    p = os.fspath(path)
    try:
        if os.path.islink(p):
            return True
        isjunction = getattr(os.path, "isjunction", None)
        return bool(isjunction and isjunction(p))
    except (OSError, ValueError):
        return False


def strip_win_prefix(resolved: str, *, had_prefix: bool = False) -> str:
    if had_prefix or not resolved.startswith("\\\\?\\"):
        return resolved
    if resolved[:8].upper() == "\\\\?\\UNC\\":
        return "\\\\" + resolved[8:]
    return resolved[4:]


def _follow_win_link(
    cur: str, tail: str, is_link_fn: Callable[[str], bool],
    readlink_fn: Callable[[str], str], seen: set[str],
) -> str | None:
    if not is_link_fn(cur):
        return None
    key = ntpath.normcase(cur)
    if key in seen or len(seen) >= 40:
        raise RuntimeError("Symlink loop")
    seen.add(key)
    try:
        target = strip_win_prefix(readlink_fn(cur))
    except OSError:
        return None
    if ntpath.isabs(target):
        joined = ntpath.join(target, tail) if tail else target
    else:
        parent = ntpath.split(cur)[0]
        joined = ntpath.join(parent, target, tail) if tail else ntpath.join(parent, target)
    return ntpath.normpath(joined)


def _resolve_windows_abs(
    text: str,
    *,
    finalpath_fn: Callable[[str], str] | None = None,
    is_link_fn: Callable[[str], bool] | None = None,
    readlink_fn: Callable[[str], str] | None = None,
) -> Path:
    """Resolve an already-absolute Windows path without calling os.getcwd()."""
    if finalpath_fn is None:
        import nt
        nt_api: Any = nt
        finalpath_fn = nt_api._getfinalpathname
    link_check = is_link_or_junction if is_link_fn is None else is_link_fn
    read_link = os.readlink if readlink_fn is None else readlink_fn
    norm = ntpath.normpath(text)
    had_prefix = norm.startswith("\\\\?\\")
    cur, tail = norm, ""
    seen: set[str] = set()
    while cur:
        try:
            resolved = finalpath_fn(cur)
            full = ntpath.join(resolved, tail) if tail else resolved
            return Path(strip_win_prefix(full, had_prefix=had_prefix))
        except OSError:
            next_cur = _follow_win_link(cur, tail, link_check, read_link, seen)
            if next_cur is not None:
                cur, tail = next_cur, ""
                continue
            parent, name = ntpath.split(cur)
            if not name or parent == cur:
                fallback = ntpath.join(cur, tail) if tail else cur
                return Path(strip_win_prefix(fallback, had_prefix=had_prefix))
            tail = ntpath.join(name, tail) if tail else name
            cur = parent
    fallback = ntpath.join(cur, tail) if tail else (cur or norm)
    return Path(strip_win_prefix(fallback, had_prefix=had_prefix))


def resolve_windows_path(path: str | os.PathLike[str]) -> Path:
    """Resolve a Windows path (absolute or relative) while detecting symlink loops."""
    raw = os.fspath(path)
    text = raw if ntpath.isabs(raw) else os.path.abspath(raw)
    return _resolve_windows_abs(text)


def _resolve_no_cwd(path: str | os.PathLike[str]) -> Path:
    p = Path(path)
    if os.name == "nt" and p.is_absolute():
        return _resolve_windows_abs(os.fspath(p))
    return p.resolve()


def is_within_nofollow(root: str | os.PathLike, path: str | os.PathLike, *,
                       allow_root: bool = False) -> bool:
    """True when ``path`` lies under ``root`` judging by its *parent* directory.

    The parent is resolved (a link in the middle of the path is followed and a
    link that leads out of the root is refused); the leaf is not, so a leaf link
    is judged by where the link sits, not by where it points. ``path`` equal to
    ``root`` is refused unless ``allow_root``."""
    try:
        r = _resolve_no_cwd(root)
        p_obj = Path(path)
        lexical = (
            Path(ntpath.normpath(os.fspath(p_obj)))
            if os.name == "nt" and p_obj.is_absolute()
            else Path(os.path.abspath(os.fspath(path)))
        )
        if lexical.name in ("", ".", ".."):
            return False
        candidate = _resolve_no_cwd(lexical.parent) / lexical.name
    except (OSError, RuntimeError, ValueError):
        return False
    if _is_unc(candidate) and not _is_unc(r):
        return False
    rk, ck = _key(r), _key(candidate)
    if ck == rk:
        return allow_root
    return ck.startswith(rk.rstrip("\\/") + os.sep)


def within_any_root(roots: Iterable[str | os.PathLike], path: str | os.PathLike) -> Path | None:
    """The first root that strictly contains ``path`` (see ``is_within_nofollow``), else None."""
    for root in roots:
        if is_within_nofollow(root, path):
            return Path(root)
    return None


@dataclass
class RmResult:
    """What ``safe_rmtree`` did. ``done`` means nothing is left to retry."""
    removed: bool = False                  # the path no longer exists
    refused: list[tuple[str, str]] = field(default_factory=list)   # (path, reason)
    locked: list[str] = field(default_factory=list)                # still busy after retries

    @property
    def done(self) -> bool:
        return self.removed and not self.refused and not self.locked


def _remove_link(p: str) -> None:
    try:
        os.unlink(p)
    except (IsADirectoryError, PermissionError):
        os.rmdir(p)          # a Windows directory symlink / junction goes through rmdir


def _win_unlink_kernel32(*, windll: Any = None) -> Any:
    """Return ``kernel32`` with explicit 64-bit HANDLE ctypes signatures configured."""
    import ctypes

    loader = ctypes.WinDLL if windll is None else windll
    k32 = loader("kernel32", use_last_error=True)
    k32.CreateFileW.argtypes = [
        ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
    ]
    k32.CreateFileW.restype = ctypes.c_void_p
    k32.SetFileInformationByHandle.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32,
    ]
    k32.SetFileInformationByHandle.restype = ctypes.c_int
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    k32.CloseHandle.restype = ctypes.c_int
    return k32


def _unlink_ignoring_readonly(p: str, *, kernel: Any = None) -> bool:
    """Windows only: delete ``p`` although it has the read-only attribute, WITHOUT touching
    the attribute (FILE_DISPOSITION_FLAG_IGNORE_READONLY_ATTRIBUTE, Windows 10 1809+).
    Needed for a hard-linked staged input: the attribute is shared with the user's raw
    file. False elsewhere, or when the flag is not supported (the caller then leaves the
    file queued rather than change the shared attribute)."""
    if os.name != "nt" and kernel is None:
        return False
    import ctypes

    try:
        from topdown_agent.platform_layer.fs import win_extended_path

        k32 = _win_unlink_kernel32() if kernel is None else kernel
        raw = win_extended_path(p if ntpath.isabs(p) else os.path.abspath(p))
        delete_access, share_all, open_existing = 0x10000, 0x7, 3
        flags = 0x00200000 | 0x02000000                    # OPEN_REPARSE_POINT | BACKUP_SEMANTICS
        invalid_handle = ctypes.c_void_p(-1).value
        h = k32.CreateFileW(raw, delete_access, share_all, None, open_existing, flags, None)
        if h in (None, invalid_handle):
            return False
        try:
            # FILE_DISPOSITION_INFO_EX { ULONG Flags }: DELETE | POSIX_SEMANTICS | IGNORE_READONLY_ATTRIBUTE
            info = ctypes.c_uint32(0x1 | 0x2 | 0x10)
            ok = k32.SetFileInformationByHandle(h, 21, ctypes.byref(info), ctypes.sizeof(info))
            return bool(ok)
        finally:
            k32.CloseHandle(h)
    except (OSError, AttributeError, ValueError, ctypes.ArgumentError):
        return False


def _remove_file(p: str, retries: int, delay: float, sleep: Callable[[float], None]) -> bool:
    """Unlink one file. A file another process holds open (Windows) is retried ``retries``
    times, ``delay`` apart. A read-only file with ONE link is made writable first; one with
    several links (a staged hard link to the user's raw data) is never chmodded: the
    attribute belongs to the shared file. It is deleted ignoring the attribute, or left.
    True when it is gone."""
    for attempt in range(retries + 1):
        try:
            os.unlink(p)
            return True
        except FileNotFoundError:
            return True
        except PermissionError:
            try:
                shared = os.lstat(p).st_nlink > 1
            except OSError:
                shared = False
            if shared:
                if _unlink_ignoring_readonly(p):
                    return True
            else:
                try:
                    os.chmod(p, stat.S_IWRITE | stat.S_IREAD)
                    os.unlink(p)
                    return True
                except FileNotFoundError:
                    return True
                except OSError:
                    pass
        except OSError:
            pass
        if attempt < retries:
            sleep(delay)
    return False


def safe_rmtree(path: str | os.PathLike, roots: Iterable[str | os.PathLike], *,
                retries: int = 3, delay: float = 1.0,
                sleep: Callable[[float], None] = time.sleep) -> RmResult:
    """Delete ``path`` (a file, a link or a directory tree) if it is strictly
    inside one of ``roots``.

    Never deletes a root itself or anything above it; never follows a link or
    junction (the link is removed, its target is untouched); a path that is not
    there counts as already removed. Busy files are reported in ``locked``
    instead of raising so the caller can leave them in the queue."""
    res = RmResult()
    roots = list(roots)
    p = os.path.abspath(os.fspath(path))
    root = within_any_root(roots, p)
    if root is None:
        res.refused.append((p, "outside the allowed roots, or equal to a root"))
        return res
    if not os.path.lexists(p):
        res.removed = True
        return res
    root_real = os.path.realpath(root)

    def inside_real(d: str) -> bool:
        real = os.path.realpath(d)
        return _key(Path(real)).startswith(_key(Path(root_real)).rstrip("\\/") + os.sep)

    def walk(d: str) -> bool:
        """Empty ``d`` and remove it. True when it is gone."""
        if not inside_real(d):
            res.refused.append((d, "directory resolves outside the root"))
            return False
        clean = True
        try:
            entries = list(os.scandir(d))
        except FileNotFoundError:
            return True
        except OSError as exc:
            res.locked.append(f"{d}: {exc}")
            return False
        for e in entries:
            if is_link_or_junction(e.path):
                try:
                    _remove_link(e.path)
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    res.locked.append(f"{e.path}: {exc}")
                    clean = False
            elif e.is_dir(follow_symlinks=False):
                clean = walk(e.path) and clean
            elif not _remove_file(e.path, retries, delay, sleep):
                res.locked.append(e.path)
                clean = False
        if not clean:
            return False
        try:
            os.rmdir(d)
        except FileNotFoundError:
            return True
        except OSError:
            try:                                  # a read-only directory (Windows) refuses rmdir
                os.chmod(d, stat.S_IWRITE | stat.S_IREAD | stat.S_IEXEC)
                os.rmdir(d)
                return True
            except FileNotFoundError:
                return True
            except OSError:
                pass
            for _ in range(retries):
                sleep(delay)
                try:
                    os.rmdir(d)
                    return True
                except FileNotFoundError:
                    return True
                except OSError:
                    continue
            res.locked.append(d)
            return False
        return True

    if is_link_or_junction(p):
        try:
            _remove_link(p)
            res.removed = True
        except FileNotFoundError:
            res.removed = True
        except OSError as exc:
            res.locked.append(f"{p}: {exc}")
    elif os.path.isdir(p):
        res.removed = walk(p)
    else:
        if _remove_file(p, retries, delay, sleep):
            res.removed = True
        else:
            res.locked.append(p)
    return res


def prune_empty_dirs(path: str | os.PathLike, roots: Iterable[str | os.PathLike]) -> bool:
    """Remove ``path`` and every directory below it, but only if no file, link
    or junction is left anywhere in it. True when ``path`` is gone."""
    p = os.path.abspath(os.fspath(path))
    if within_any_root(list(roots), p) is None or not os.path.isdir(p) or is_link_or_junction(p):
        return not os.path.lexists(p)

    def rec(d: str) -> bool:
        try:
            entries = list(os.scandir(d))
        except OSError:
            return False
        for e in entries:
            if is_link_or_junction(e.path) or not e.is_dir(follow_symlinks=False) or not rec(e.path):
                return False
        try:
            os.rmdir(d)
            return True
        except OSError:
            return False

    return rec(p)


def clear_readonly_tree(path: str | os.PathLike, roots: Iterable[str | os.PathLike]) -> None:
    """Make what is about to be deleted deletable: write bits on directories, and on files
    that nothing else links to. Only inside ``roots`` (by real path), links are never
    followed, and a file with another hard link is left alone: that link may be the
    user's original data, whose attributes are not ours to change. Never raises."""
    p = os.path.abspath(os.fspath(path))
    root = within_any_root(list(roots), p)
    if root is None or not os.path.isdir(p) or is_link_or_junction(p):
        return
    root_key = _key(Path(os.path.realpath(root))).rstrip("\\/") + os.sep

    def inside(d: str) -> bool:
        return _key(Path(os.path.realpath(d))).startswith(root_key)

    def walk(d: str) -> None:
        if not inside(d):
            return
        try:
            os.chmod(d, stat.S_IMODE(os.lstat(d).st_mode) | stat.S_IWRITE | stat.S_IREAD | stat.S_IEXEC)
            entries = list(os.scandir(d))
        except OSError:
            return
        for e in entries:
            try:
                if is_link_or_junction(e.path):
                    continue
                if e.is_dir(follow_symlinks=False):
                    walk(e.path)
                else:
                    st = e.stat(follow_symlinks=False)
                    if st.st_nlink <= 1 and not st.st_mode & stat.S_IWRITE:
                        os.chmod(e.path, stat.S_IMODE(st.st_mode) | stat.S_IWRITE)
            except OSError:
                continue

    walk(p)
