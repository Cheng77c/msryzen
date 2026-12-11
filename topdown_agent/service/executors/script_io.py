"""Standalone stdlib-only beneath-root, no-follow, exclusive-create I/O helpers for wrapper scripts.

Mounted read-only into wrapper sandboxes so pack wrappers do not re-implement
symlink/junction confinement or import ``topdown_agent`` internals.
"""
from __future__ import annotations

import errno
import hashlib
import json
import ntpath
import os
import re
import shutil
import stat
import uuid
from collections.abc import Callable, Collection
from contextlib import suppress
from pathlib import Path
from typing import BinaryIO

_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
_O_BINARY = getattr(os, "O_BINARY", 0)
_REPARSE_ATTR = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
_ELOOP_ERRNOS = frozenset({errno.ELOOP, getattr(errno, "EMLINK", -1)})
_DEVICE_RE = re.compile(r"(?i)^(con|prn|aux|nul|com[1-9]|lpt[1-9])$")
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_RUNS_PARTS = (".msryzen", "runs")
_OS_REPLACE = os.replace
_COPY_CHUNK = 1024 * 1024
_HASH_CHUNK = 64 * 1024


class BeneathIOError(OSError):
    """Raised when a path escapes its root, traverses a symlink/junction, or targets a directory."""


def _use_dir_fd() -> bool:
    return os.name != "nt" and os.open in os.supports_dir_fd and bool(_NOFOLLOW)


def _is_windows() -> bool:
    return os.name == "nt"


def _win_io_path(path: str | os.PathLike[str], *, windows: bool | None = None) -> str:
    raw = os.fspath(path)
    if not (_is_windows() if windows is None else windows):
        return raw
    if raw.startswith(("\\\\?\\", "\\\\.\\")):
        return raw
    norm = ntpath.normpath(raw)
    if norm.startswith(("\\\\?\\", "\\\\.\\")) or len(norm) < 240:
        return norm if norm.startswith(("\\\\?\\", "\\\\.\\")) else raw
    if norm.startswith("\\\\"):
        return "\\\\?\\UNC\\" + norm[2:]
    if len(norm) >= 3 and norm[0].isascii() and norm[0].isalpha() and norm[1:3] == ":\\":
        return "\\\\?\\" + norm
    return raw


def _is_link_or_reparse(path: str | os.PathLike[str]) -> bool:
    raw = os.fspath(path)
    try:
        if os.path.islink(raw):
            return True
        isjunction = getattr(os.path, "isjunction", None)
        if isjunction is not None and isjunction(raw):
            return True
        st = os.lstat(raw)
        return stat.S_ISLNK(st.st_mode) or bool(getattr(st, "st_file_attributes", 0) & _REPARSE_ATTR)
    except OSError:
        return False


def _check_single_name(name: str) -> str:
    has_drive = len(name) >= 2 and name[1] == ":" and name[0].isalpha()
    stem = name.split(".", 1)[0].rstrip(" ")
    if (
        not name
        or "\x00" in name
        or "/" in name
        or "\\" in name
        or name.rstrip(" .") in ("", ".", "..")
        or has_drive
        or bool(_DEVICE_RE.match(stem))
    ):
        raise BeneathIOError(f"path refused: unsafe segment {name!r}")
    return name


def _split_rel(rel: str | os.PathLike[str], *, allow_root: bool = False) -> tuple[str, ...]:
    raw = os.fspath(rel)
    if not raw or "\x00" in raw:
        raise BeneathIOError("path refused: empty or NUL byte")
    if raw in (".", "./"):
        if allow_root:
            return ()
        raise BeneathIOError("path refused: relative path must name a child entry")
    if raw.startswith(("/", "\\")) or (len(raw) >= 2 and raw[1] == ":" and raw[0].isalpha()):
        raise BeneathIOError(f"path refused: absolute or drive path {raw!r}")
    parts = [seg for seg in re.split(r"[\\/]", raw) if seg and seg != "."]
    if not parts:
        if allow_root:
            return ()
        raise BeneathIOError("path refused: relative path must name a child entry")
    return tuple(_check_single_name(seg) for seg in parts)


def _parts_within(root_real: str, cand_real: str) -> bool:
    if _is_windows():
        r_parts = Path(ntpath.normcase(root_real)).parts
        c_parts = Path(ntpath.normcase(cand_real)).parts
    else:
        r_parts = Path(root_real).parts
        c_parts = Path(cand_real).parts
    return len(c_parts) >= len(r_parts) and c_parts[: len(r_parts)] == r_parts


def _open_root_posix(root: Path, *, create: bool, mode: int) -> int:
    raw = Path(os.path.abspath(os.fspath(root)))
    if _is_link_or_reparse(raw):
        raise BeneathIOError(f"root refused: symlink or junction ({root})")
    if create and not os.path.lexists(raw):
        missing: list[str] = []
        cur = raw
        while not os.path.lexists(cur) and cur.parent != cur:
            missing.append(cur.name)
            cur = cur.parent
        if _is_link_or_reparse(cur):
            raise BeneathIOError(f"root refused: symlink ancestor ({cur})")
        base_fd = os.open(cur, os.O_RDONLY | _O_DIRECTORY | _NOFOLLOW)
        try:
            return _walk_dir_posix(base_fd, tuple(reversed(missing)), mkdir_parents=True, mode=mode)
        finally:
            os.close(base_fd)
    try:
        return os.open(raw, os.O_RDONLY | _O_DIRECTORY | _NOFOLLOW)
    except OSError as exc:
        if exc.errno in _ELOOP_ERRNOS or exc.errno == errno.ENOTDIR:
            raise BeneathIOError(f"root refused: symlink or non-directory ({root})") from exc
        raise


def _open_or_mkdir_posix(parent_fd: int, seg: str, *, mkdir_parents: bool, mode: int) -> int:
    flags = os.O_RDONLY | _O_DIRECTORY | _NOFOLLOW
    try:
        return os.open(seg, flags, dir_fd=parent_fd)
    except FileNotFoundError:
        if not mkdir_parents:
            raise
        with suppress(FileExistsError):
            os.mkdir(seg, mode, dir_fd=parent_fd)
        return os.open(seg, flags, dir_fd=parent_fd)
    except OSError as exc:
        if exc.errno in _ELOOP_ERRNOS or exc.errno == errno.ENOTDIR:
            raise BeneathIOError(f"path refused: symlink or non-directory component {seg!r}") from exc
        raise


def _walk_dir_posix(root_fd: int, parts: tuple[str, ...], *, mkdir_parents: bool, mode: int) -> int:
    cur = os.dup(root_fd)
    try:
        for seg in parts:
            nxt = _open_or_mkdir_posix(cur, seg, mkdir_parents=mkdir_parents, mode=mode)
            os.close(cur)
            cur = nxt
        return cur
    except BaseException:
        os.close(cur)
        raise


def _check_leaf_posix(parent_fd: int, leaf: str, *, replace_symlink: bool) -> None:
    try:
        st = os.stat(leaf, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        return
    if stat.S_ISDIR(st.st_mode):
        raise BeneathIOError(f"target refused: destination is a directory ({leaf})")
    if stat.S_ISLNK(st.st_mode) and not replace_symlink:
        raise BeneathIOError(f"refusing to write through symlink: {leaf}")


def _atomic_write_posix(
    root: Path,
    parts: tuple[str, ...],
    write_fn: Callable[[BinaryIO], None],
    *,
    mode: int,
    mkdir_parents: bool,
    replace_symlink: bool,
) -> Path:
    root_fd = _open_root_posix(root, create=mkdir_parents, mode=0o755)
    try:
        parent_fd = _walk_dir_posix(root_fd, parts[:-1], mkdir_parents=mkdir_parents, mode=0o755)
    finally:
        os.close(root_fd)
    leaf = parts[-1]
    tmp_name = f".{leaf}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    created = False
    try:
        _check_leaf_posix(parent_fd, leaf, replace_symlink=replace_symlink)
        fd = os.open(tmp_name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _NOFOLLOW, mode, dir_fd=parent_fd)
        created = True
        with os.fdopen(fd, "wb") as fh:
            write_fn(fh)
        _check_leaf_posix(parent_fd, leaf, replace_symlink=replace_symlink)
        _OS_REPLACE(tmp_name, leaf, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
        created = False
        return root.joinpath(*parts)
    finally:
        if created:
            with suppress(OSError):
                os.unlink(tmp_name, dir_fd=parent_fd)
        os.close(parent_fd)


def _ensure_root_win(root: Path, *, create: bool, mode: int) -> Path:
    raw = Path(os.path.abspath(os.fspath(root)))
    io_raw = _win_io_path(raw)
    if _is_link_or_reparse(io_raw):
        raise BeneathIOError(f"root refused: symlink or junction ({root})")
    if create and not os.path.lexists(io_raw):
        missing: list[str] = []
        cur = raw
        while not os.path.lexists(_win_io_path(cur)) and cur.parent != cur:
            missing.append(cur.name)
            cur = cur.parent
        if _is_link_or_reparse(_win_io_path(cur)):
            raise BeneathIOError(f"root refused: symlink or junction ancestor ({cur})")
        for seg in reversed(missing):
            cur = cur / seg
            io_cur = _win_io_path(cur)
            with suppress(FileExistsError):
                os.mkdir(io_cur, mode)
            if _is_link_or_reparse(io_cur):
                raise BeneathIOError(f"root refused: symlink or junction ({cur})")
    if not os.path.isdir(io_raw) or _is_link_or_reparse(io_raw):
        raise BeneathIOError(f"root refused: symlink or non-directory ({root})")
    return Path(os.path.realpath(io_raw))


def _walk_dir_win(root_real: Path, parts: tuple[str, ...], *, mkdir_parents: bool, mode: int) -> Path:
    cur = root_real
    for seg in parts:
        _check_single_name(seg)
        cur = cur / seg
        io_cur = _win_io_path(cur)
        if _is_link_or_reparse(io_cur):
            raise BeneathIOError(f"path refused: symlink or junction component {seg!r}")
        if not os.path.lexists(io_cur):
            if not mkdir_parents:
                raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(cur))
            with suppress(FileExistsError):
                os.mkdir(io_cur, mode)
        if _is_link_or_reparse(io_cur) or not os.path.isdir(io_cur):
            raise BeneathIOError(f"path refused: symlink or non-directory component {seg!r}")
        if not _parts_within(str(root_real), os.path.realpath(io_cur)):
            raise BeneathIOError(f"path refused: directory escapes root ({seg!r})")
    return cur


def _check_leaf_win(io_dst: str, leaf: str, *, replace_symlink: bool) -> bool:
    if _is_link_or_reparse(io_dst):
        if replace_symlink:
            return True
        raise BeneathIOError(f"refusing to write through symlink or junction: {leaf}")
    try:
        st = os.stat(io_dst, follow_symlinks=False)
    except FileNotFoundError:
        return False
    if stat.S_ISDIR(st.st_mode):
        raise BeneathIOError(f"target refused: destination is a directory ({leaf})")
    return False


def _replace_win_file(io_tmp: str, io_dst: str, leaf: str) -> None:
    try:
        _OS_REPLACE(io_tmp, io_dst)
        return
    except PermissionError as exc:
        if not _is_windows():
            raise
        _check_leaf_win(io_dst, leaf, replace_symlink=False)
        try:
            st = os.stat(io_dst, follow_symlinks=False)
        except OSError:
            raise exc from None
        if not (stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and not (st.st_mode & stat.S_IWRITE)):
            raise
    os.chmod(io_dst, st.st_mode | stat.S_IWRITE)
    try:
        _OS_REPLACE(io_tmp, io_dst)
    except BaseException:
        with suppress(OSError):
            os.chmod(io_dst, st.st_mode)
        raise


def _atomic_write_win(
    root: Path,
    parts: tuple[str, ...],
    write_fn: Callable[[BinaryIO], None],
    *,
    mode: int,
    mkdir_parents: bool,
    replace_symlink: bool,
) -> Path:
    root_real = _ensure_root_win(root, create=mkdir_parents, mode=0o755)
    parent_dir = _walk_dir_win(root_real, parts[:-1], mkdir_parents=mkdir_parents, mode=0o755)
    leaf = parts[-1]
    io_dst = _win_io_path(parent_dir / leaf)
    io_tmp = _win_io_path(parent_dir / f".{leaf}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    created = False
    try:
        _check_leaf_win(io_dst, leaf, replace_symlink=replace_symlink)
        fd = os.open(io_tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_BINARY, mode)
        created = True
        with os.fdopen(fd, "wb") as fh:
            write_fn(fh)
        is_link = _check_leaf_win(io_dst, leaf, replace_symlink=replace_symlink)
        if is_link:
            os.unlink(io_dst)
        _replace_win_file(io_tmp, io_dst, leaf)
        created = False
        return root.joinpath(*parts)
    finally:
        if created:
            with suppress(OSError):
                os.unlink(io_tmp)


def ensure_dir_beneath(
    root: str | os.PathLike[str],
    rel: str | os.PathLike[str] = ".",
    *,
    mode: int = 0o755,
) -> Path:
    """Create/verify directory ``rel`` beneath ``root`` without following symlinks or junctions."""
    root_p = Path(root)
    parts = _split_rel(rel, allow_root=True)
    if _use_dir_fd():
        root_fd = _open_root_posix(root_p, create=True, mode=mode)
        try:
            if parts:
                os.close(_walk_dir_posix(root_fd, parts, mkdir_parents=True, mode=mode))
        finally:
            os.close(root_fd)
    else:
        root_real = _ensure_root_win(root_p, create=True, mode=mode)
        if parts:
            _walk_dir_win(root_real, parts, mkdir_parents=True, mode=mode)
    return root_p.joinpath(*parts) if parts else root_p


def atomic_write_beneath(
    root: str | os.PathLike[str],
    rel: str | os.PathLike[str],
    write_fn: Callable[[BinaryIO], None],
    *,
    mode: int = 0o644,
    mkdir_parents: bool = True,
    replace_symlink: bool = False,
) -> Path:
    """Write ``rel`` beneath ``root`` via an exclusive temp file and atomic replace."""
    root_p = Path(root)
    parts = _split_rel(rel)
    if _use_dir_fd():
        return _atomic_write_posix(
            root_p, parts, write_fn, mode=mode, mkdir_parents=mkdir_parents, replace_symlink=replace_symlink,
        )
    return _atomic_write_win(
        root_p, parts, write_fn, mode=mode, mkdir_parents=mkdir_parents, replace_symlink=replace_symlink,
    )


def write_bytes_beneath(
    root: str | os.PathLike[str],
    rel: str | os.PathLike[str],
    data: bytes,
    *,
    mode: int = 0o644,
    mkdir_parents: bool = True,
    replace_symlink: bool = False,
) -> Path:
    """Atomically write ``data`` to ``rel`` beneath ``root`` without following symlinks or junctions."""
    return atomic_write_beneath(
        root, rel, lambda fh: fh.write(data), mode=mode, mkdir_parents=mkdir_parents, replace_symlink=replace_symlink,
    )


def write_text_beneath(
    root: str | os.PathLike[str],
    rel: str | os.PathLike[str],
    text: str,
    *,
    encoding: str = "utf-8",
    errors: str = "strict",
    replace_symlink: bool = False,
) -> Path:
    """Atomically write encoded ``text`` to ``rel`` beneath ``root`` without following symlinks or junctions."""
    return write_bytes_beneath(root, rel, text.encode(encoding, errors=errors), replace_symlink=replace_symlink)


def copy_file_beneath(
    src: str | os.PathLike[str],
    root: str | os.PathLike[str],
    rel: str | os.PathLike[str],
    *,
    follow_src: bool = True,
    preserve_stat: bool = False,
    replace_symlink: bool = False,
) -> Path:
    """Stream regular file ``src`` into ``rel`` beneath ``root`` via exclusive temp + atomic replace."""
    src_io = _win_io_path(src)
    if not follow_src and _is_link_or_reparse(src_io):
        raise BeneathIOError(f"source refused: symlink or junction ({src})")
    flags = os.O_RDONLY | _O_BINARY | (0 if follow_src else _NOFOLLOW)
    try:
        src_fd = os.open(src_io, flags)
    except OSError as exc:
        if not follow_src and exc.errno in _ELOOP_ERRNOS:
            raise BeneathIOError(f"source refused: symlink ({src})") from exc
        raise
    try:
        src_st = os.fstat(src_fd)
        if not stat.S_ISREG(src_st.st_mode):
            raise BeneathIOError(f"source refused: not a regular file ({src})")

        def _stream(dst_fh: BinaryIO) -> None:
            with os.fdopen(src_fd, "rb", closefd=False) as fin:
                shutil.copyfileobj(fin, dst_fh, _COPY_CHUNK)
            dst_fh.flush()
            if preserve_stat and os.utime in os.supports_fd:
                with suppress(OSError):
                    os.utime(dst_fh.fileno(), ns=(src_st.st_atime_ns, src_st.st_mtime_ns))

        return atomic_write_beneath(root, rel, _stream, replace_symlink=replace_symlink)
    finally:
        os.close(src_fd)


def _link_posix(src: str | os.PathLike[str], root: Path, parts: tuple[str, ...]) -> Path | None:
    if os.symlink not in os.supports_dir_fd:
        return None
    root_fd = _open_root_posix(root, create=True, mode=0o755)
    try:
        parent_fd = _walk_dir_posix(root_fd, parts[:-1], mkdir_parents=True, mode=0o755)
    finally:
        os.close(root_fd)
    try:
        os.symlink(os.fspath(src), parts[-1], dir_fd=parent_fd)
        return root.joinpath(*parts)
    finally:
        os.close(parent_fd)


def _link_beneath_direct(
    src: str | os.PathLike[str],
    root: Path,
    parts: tuple[str, ...],
    *,
    prefer_hardlink: bool,
) -> Path | None:
    if _use_dir_fd() and not prefer_hardlink:
        return _link_posix(src, root, parts)
    parent_rel = "/".join(parts[:-1]) if len(parts) > 1 else "."
    dst = ensure_dir_beneath(root, parent_rel) / parts[-1]
    if prefer_hardlink or _is_windows():
        os.link(src, dst)
    else:
        os.symlink(src, dst)
    return dst


def link_or_copy(
    src: str | os.PathLike[str],
    root: str | os.PathLike[str],
    rel: str | os.PathLike[str],
    *,
    prefer_hardlink: bool = False,
    follow_src: bool = True,
    copy_on_error: bool = True,
) -> Path:
    """Link (or copy-fallback) ``src`` to ``rel`` beneath ``root`` without following symlinks."""
    root_p = Path(root)
    parts = _split_rel(rel)
    try:
        linked = _link_beneath_direct(src, root_p, parts, prefer_hardlink=prefer_hardlink)
        if linked is not None:
            return linked
    except OSError:
        if not copy_on_error:
            raise
    return copy_file_beneath(src, root_p, rel, follow_src=follow_src, preserve_stat=True)


def _open_regular_nofollow(
    path: str | os.PathLike[str],
    *,
    allowed_paths: Collection[str | os.PathLike[str]] | None = None,
) -> int:
    if allowed_paths is not None:
        allowed = {os.path.normpath(os.fspath(item)) for item in allowed_paths}
        if os.path.normpath(os.fspath(path)) not in allowed:
            raise BeneathIOError(f"read refused: path not in validated inputs ({path})")
    src_io = _win_io_path(path)
    if _is_link_or_reparse(src_io):
        raise BeneathIOError(f"read refused: symlink or junction ({path})")
    flags = os.O_RDONLY | _O_NONBLOCK | _O_BINARY | _NOFOLLOW
    try:
        fd = os.open(src_io, flags)
    except OSError as exc:
        if exc.errno in _ELOOP_ERRNOS:
            raise BeneathIOError(f"read refused: symlink ({path})") from exc
        raise
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise BeneathIOError(f"read refused: not a regular file ({path})")
    except BaseException:
        os.close(fd)
        raise
    return fd


def read_regular_bytes_nofollow(
    path: str | os.PathLike[str],
    *,
    max_bytes: int | None = None,
    allowed_paths: Collection[str | os.PathLike[str]] | None = None,
) -> bytes:
    """Read a regular file non-blocking with ``O_NOFOLLOW``, optionally confined to validated paths."""
    fd = _open_regular_nofollow(path, allowed_paths=allowed_paths)
    with os.fdopen(fd, "rb") as fh:
        if max_bytes is None:
            return fh.read()
        data = fh.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise BeneathIOError(f"read refused: file exceeds {max_bytes} bytes ({path})")
        return data


def file_sha256_nofollow(
    path: str | os.PathLike[str],
    *,
    allowed_paths: Collection[str | os.PathLike[str]] | None = None,
) -> str:
    """Compute SHA-256 of a regular file without following symlinks or blocking on FIFOs."""
    fd = _open_regular_nofollow(path, allowed_paths=allowed_paths)
    digest = hashlib.sha256()
    with os.fdopen(fd, "rb") as fh:
        while chunk := fh.read(_HASH_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def split_runs_root(path: str | os.PathLike[str]) -> tuple[Path, Path] | None:
    """Return ``(workspace_root, product_runs_dir)`` for the rightmost ``.msryzen/runs`` in *path*."""
    parts = Path(path).parts
    n = len(_RUNS_PARTS)
    for i in range(len(parts) - n, 0, -1):
        if parts[i : i + n] == _RUNS_PARTS:
            return Path(*parts[:i]), Path(*parts[: i + n])
    return None


def runs_rel_path(path: str | os.PathLike[str]) -> str | None:
    """Return the POSIX relative path beneath the rightmost ``.msryzen/runs`` segment, if any."""
    parts = Path(path).parts
    n = len(_RUNS_PARTS)
    for i in range(len(parts) - n, -1, -1):
        if parts[i : i + n] == _RUNS_PARTS:
            tail = parts[i + n :]
            return "/".join(tail) if tail else None
    return None


def build_source_marker(
    src_path: str | os.PathLike[str],
    *,
    hash_fallback: str | os.PathLike[str] | None = None,
) -> str:
    """Serialize a source-provenance marker ``{"rel", "abs", "sha256"}`` for an upstream file."""
    real = os.path.realpath(src_path)
    rel = runs_rel_path(real)
    hash_path = Path(real) if os.path.isfile(real) else Path(hash_fallback if hash_fallback is not None else real)
    digest = file_sha256_nofollow(hash_path)
    return json.dumps({"rel": rel, "abs": real, "sha256": digest})


def resolve_source_marker_rel(runs_dir: str | os.PathLike[str], rel: str) -> Path | None:
    """Join a source-marker ``rel`` path under ``runs_dir``, refusing traversal or rooted paths."""
    if not isinstance(rel, str):
        return None
    try:
        parts = _split_rel(rel)
    except BeneathIOError:
        return None
    return Path(runs_dir).joinpath(*parts)


def _parse_marker_json(data: object) -> tuple[str | None, str | None, str | None, bool] | None:
    if not isinstance(data, dict):
        return None
    sha = data.get("sha256")
    sha_val: str | None = None
    if sha is not None:
        if not isinstance(sha, str) or not _SHA256_RE.match(sha.strip()):
            return None
        sha_val = sha.strip().lower()
    rel = data.get("rel")
    if rel is not None:
        if not isinstance(rel, str):
            return None
        _split_rel(rel)
    raw_abs = data.get("abs")
    if raw_abs is not None and (not isinstance(raw_abs, str) or "\x00" in raw_abs):
        return None
    abs_val = raw_abs.strip() or None if isinstance(raw_abs, str) else None
    if rel is None and abs_val is None:
        return None
    return rel, abs_val, sha_val, False


def parse_source_marker(
    marker: str | os.PathLike[str],
    *,
    max_bytes: int = 64 * 1024,
    allowed_paths: Collection[str | os.PathLike[str]] | None = None,
) -> tuple[str | None, str | None, str | None, bool] | None:
    """Read and validate a source-provenance marker, returning ``(rel, abs_, sha256, is_legacy)``."""
    text = read_regular_bytes_nofollow(marker, max_bytes=max_bytes, allowed_paths=allowed_paths).decode("utf-8").strip()
    if not text:
        return None
    if not text.startswith("{"):
        return None if ("\n" in text or "\r" in text or "\x00" in text) else (None, text, None, True)
    return _parse_marker_json(json.loads(text))
