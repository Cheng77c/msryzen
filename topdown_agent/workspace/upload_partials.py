"""Ownership records and locking shared by upload and session cleanup."""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

from topdown_agent.path_bounds import PathBoundsError, check_ident, is_within, resolve_within

DEMO_PARTIAL_TTL = 60 * 60
_demo_mutex = threading.RLock()


@contextmanager
def capacity_lock(root: Path) -> Iterator[None]:
    """Serialize capacity accounting for threads and server processes."""
    root.mkdir(parents=True, exist_ok=True)
    lock_path = resolve_within(root, root / ".capacity-lock", "capacity lock")
    with _demo_mutex, lock_path.open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            if not lock.read(1):
                lock.write(b"0")
                lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == "nt":
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def partial_matches(handle: BinaryIO, path: Path, identity: tuple[int, int], size: int, links: int = 1) -> bool:
    """Check both the open file and its directory entry before using a partial."""
    try:
        opened, named = os.fstat(handle.fileno()), os.stat(path, follow_symlinks=False)
        return (stat.S_ISREG(opened.st_mode) and stat.S_ISREG(named.st_mode)
                and (opened.st_dev, opened.st_ino) == identity == (named.st_dev, named.st_ino)
                and opened.st_nlink == named.st_nlink == links and opened.st_size == size)
    except OSError:
        return False


class _OwnershipUnavailable(OSError):
    pass


def _ownership_directory() -> Path:
    # Keep the registration outside conversation workspaces so that their
    # files and metadata do not themselves establish ownership.
    user = str(os.getuid()) if hasattr(os, "getuid") else "user"
    directory = Path(tempfile.gettempdir()) / f"topdown-upload-owners-{user}"
    directory.mkdir(mode=0o700, exist_ok=True)
    info = directory.lstat()
    if (not stat.S_ISDIR(info.st_mode) or
            (hasattr(os, "getuid") and (info.st_uid != os.getuid() or info.st_mode & 0o077))):
        raise _OwnershipUnavailable("Upload ownership directory is unavailable")
    return directory


def _ownership_record(root: Path, upload_id: str) -> Path:
    user = str(os.getuid()) if hasattr(os, "getuid") else "user"
    directory = Path(tempfile.gettempdir()) / f"topdown-upload-owners-{user}"
    if is_within(root.parent, directory):
        raise _OwnershipUnavailable("Upload ownership directory must be outside the workspace")
    directory = _ownership_directory()
    key = hashlib.sha256(os.fsencode(str(root.resolve())) + b"\0" + upload_id.encode("utf-8")).hexdigest()
    return directory / key


def register_partial(root: Path, upload_id: str, identity: tuple[int, int]) -> None:
    """Record the device and inode that own a chunk or partial upload."""
    path = _ownership_record(root, upload_id)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    descriptor = os.open(path, flags, 0o600)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as record:
            json.dump({"root": str(root.resolve()), "upload_id": upload_id, "identity": identity}, record)
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def _read_ownership_record(path: Path):
    try:
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
        with os.fdopen(os.open(path, flags), "r", encoding="utf-8") as record:
            info = os.fstat(record.fileno())
            if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                    or (hasattr(os, "getuid") and (info.st_uid != os.getuid() or info.st_mode & 0o077))):
                return None
            return json.load(record)
    except (OSError, ValueError, TypeError):
        return None


def registered_partial(root: Path, upload_id: str, identity: tuple[int, int]) -> bool:
    """Check if the partial is registered to the supplied device and inode."""
    try:
        path = _ownership_record(root, upload_id)
        data = _read_ownership_record(path)
        if isinstance(data, list):
            return data == list(identity)  # registrations written by earlier versions
        return (isinstance(data, dict) and data.get("identity") == list(identity)
                and data.get("root") == str(root.resolve()) and data.get("upload_id") == upload_id)
    except (OSError, ValueError, TypeError):
        return False


def forget_partial(root: Path, upload_id: str) -> None:
    """Remove the ownership record for a partial upload."""
    try:
        _ownership_record(root, upload_id).unlink(missing_ok=True)
    except _OwnershipUnavailable:
        pass


def _owned_records() -> Iterator[tuple[Path, Path, str]]:
    """Yield validated registrations whose format includes their original root."""
    try:
        directory = _ownership_directory()
    except _OwnershipUnavailable:
        return
    for path in directory.iterdir():
        data = _read_ownership_record(path)
        if not isinstance(data, dict):
            continue
        root, upload_id, identity = data.get("root"), data.get("upload_id"), data.get("identity")
        if (not isinstance(root, str) or not os.path.isabs(root) or not isinstance(upload_id, str)
                or not isinstance(identity, list) or len(identity) != 2):
            continue
        try:
            check_ident(upload_id.split(":", 1)[0], "uploadId")
            if ":" in upload_id and not re.fullmatch(r"[^:]+:-?\d+", upload_id):
                continue
            if _ownership_record(Path(root), upload_id) == path:
                yield path, Path(root), upload_id
        except (OSError, ValueError, PathBoundsError):
            continue


def _receiving(root: Path) -> bool:
    chunks = root / ".chunks"
    try:
        now = time.time()
        if any(p.name.startswith(".receiving-") and not p.is_symlink()
               and now - p.stat().st_mtime <= DEMO_PARTIAL_TTL for p in chunks.iterdir()):
            return True
    except OSError:
        pass
    if os.name == "nt":
        return False
    try:
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
        with os.fdopen(os.open(root / ".capacity-lock", flags), "rb") as lock:
            import fcntl

            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    except FileNotFoundError:
        pass
    except OSError:
        return True
    return False


def cleanup_orphan_registrations() -> None:
    """Forget records whose files are gone and not being received."""
    for record, root, upload_id in _owned_records():
        normal = re.fullmatch(r"([^:]+):(-?\d+)", upload_id)
        if normal:
            part = root / ".chunks" / normal.group(1) / f"chunk-{normal.group(2)}"
        else:
            part = root / ".chunks" / upload_id / "file.part"
        if not os.path.lexists(part) and not _receiving(root):
            record.unlink(missing_ok=True)


def cleanup_normal_chunks(root: Path, upload_id: str) -> None:
    """Remove the registered chunks of one ordinary upload."""
    try:
        partial = resolve_within(root, root / ".chunks" / upload_id, "chunk directory")
    except PathBoundsError:
        return
    try:
        entries = list(partial.iterdir()) if partial.is_dir() and not partial.is_symlink() else []
    except OSError:
        entries = []
    for part in entries:
        match = re.fullmatch(r"chunk-(-?\d+)", part.name)
        if not match:
            continue
        key = f"{upload_id}:{match.group(1)}"
        _unlink_registered_chunk(root, part, key)
        forget_partial(root, key)
    for record, registered_root, key in _owned_records():
        if registered_root == root.resolve() and key.startswith(f"{upload_id}:"):
            record.unlink(missing_ok=True)
    try:
        partial.rmdir()
    except OSError:
        pass


def _unlink_registered_chunk(root: Path, part: Path, key: str) -> None:
    try:
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
        with os.fdopen(os.open(part, flags), "rb") as handle:
            info = os.fstat(handle.fileno())
            identity = (info.st_dev, info.st_ino)
            if registered_partial(root, key, identity) and partial_matches(handle, part, identity, info.st_size):
                part.unlink(missing_ok=True)
    except OSError:
        pass


def forget_workspace_partials(workspace: Path, legacy: list[tuple[Path, str]] = ()) -> None:
    """Forget registrations for a removed workspace, including older records."""
    workspace = Path(workspace).resolve()
    for record, root, _ in _owned_records():
        if is_within(workspace, root):
            record.unlink(missing_ok=True)
    for root, upload_id in legacy:
        forget_partial(root, upload_id)


def legacy_workspace_partials(workspace: Path) -> list[tuple[Path, str]]:
    """Collect partial names before their workspace is removed."""
    root = Path(workspace) / "uploads"
    chunks = root / ".chunks"
    try:
        result = []
        for entry in chunks.iterdir():
            if entry.is_dir() and not entry.is_symlink():
                result.append((root, entry.name))
                result.extend((root, f"{entry.name}:{match.group(1)}") for part in entry.iterdir()
                              if (match := re.fullmatch(r"chunk-(-?\d+)", part.name)))
        return result
    except OSError:
        return []
