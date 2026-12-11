"""Inspect and remove old versions of the state database directory."""
from __future__ import annotations

import logging
import re
import shutil
import sqlite3
import stat
import tempfile
import threading
from collections.abc import Iterator
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from pathlib import Path

from topdown_agent.db import bootstrap

logger = logging.getLogger(__name__)
_VERSION_DIR = re.compile(r"db-v([0-9]+)")
_DELETING = ".deleting-"
_DELETE_LOCK = threading.Lock()


@dataclass(frozen=True)
class LegacyDataDir:
    path: str
    version: int | None
    bytes: int


def _old_name(name: str) -> bool:
    match = _VERSION_DIR.fullmatch(name)
    return match is not None and int(match[1]) != bootstrap.SCHEMA_VERSION


def _version_dirs(state: Path, prefix: str) -> list[Path]:
    try:
        entries = list(state.resolve().iterdir())
    except FileNotFoundError:
        return []
    return sorted(path for path in entries if path.name.startswith(prefix)
                  and _old_name(path.name.removeprefix(prefix))
                  and not path.is_symlink() and path.is_dir() and not path.is_mount())


def old_data_paths(state: Path) -> list[Path]:
    """List the real prior-version directories directly beneath the state root."""
    return _version_dirs(state, "")


@contextmanager
def read_legacy_database(path: Path) -> Iterator[sqlite3.Connection]:
    """Open an offline state database without changing its files or WAL sidecars."""
    wal = path.with_name(f"{path.name}-wal")
    with ExitStack() as stack:
        options = "mode=ro&immutable=1"
        # A normal WAL reader can update shared memory. An immutable reader
        # ignores pending WAL frames, so give those databases private sidecars.
        if wal.is_file() and not wal.is_symlink() and wal.stat().st_size:
            temporary = stack.enter_context(tempfile.TemporaryDirectory(prefix="msryzen-db-"))
            copy = Path(temporary) / path.name
            try:
                shutil.copyfile(path, copy)
                shutil.copyfile(wal, copy.with_name(wal.name))
            except OSError:
                logger.warning("could not copy SQLite database and WAL in %s", path.parent.name, exc_info=True)
                raise
            path = copy
            options = "mode=ro"
        conn = stack.enter_context(
            closing(sqlite3.connect(f"{bootstrap.sqlite_uri_path(path).as_uri()}?{options}", uri=True)),
        )
        yield conn


def _user_version(path: Path) -> int | None:
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(mode):
        return None
    with read_legacy_database(path) as conn:
        return conn.execute("PRAGMA user_version").fetchone()[0]


def _directory_bytes(path: Path) -> int:
    size = 0
    for entry in path.rglob("*"):
        info = entry.lstat()
        if stat.S_ISREG(info.st_mode):
            size += info.st_size
    return size


def list_legacy_data_dirs(state: Path) -> list[LegacyDataDir]:
    """Report the path, jobs schema version and file bytes of each old directory."""
    directories = []
    with _DELETE_LOCK:
        for path in old_data_paths(state):
            try:
                version = _user_version(path / "jobs.db")
            except (OSError, sqlite3.Error) as exc:
                logger.warning("could not read SQLite version in %s: %s", path.name, type(exc).__name__)
                version = None
            directories.append(LegacyDataDir(str(path), version, _directory_bytes(path)))
    return directories


def delete_old_data_dir(state: Path, path: Path) -> None:
    """Remove one confirmed old directory, or raise ValueError for an invalid path."""
    root = state.resolve()
    if (not _old_name(path.name) or path.parent.resolve() != root or path.is_symlink()
            or not path.is_dir() or path.is_mount()):
        raise ValueError("expected a prior-version database directory directly under the state root")
    staged = root / f"{_DELETING}{path.name}"
    if staged.exists() or staged.is_symlink():
        raise FileExistsError(staged)
    path.rename(staged)
    shutil.rmtree(staged)
    logger.info("deleted data directory %s", path.name)


def _resume_deletions(state: Path) -> None:
    for path in _version_dirs(state, _DELETING):
        try:
            shutil.rmtree(path)
        except OSError:
            logger.warning("could not resume deleting %s", path.name, exc_info=True)
        else:
            logger.info("deleted data directory %s", path.name.removeprefix(_DELETING))


def prepare_legacy_data(state: Path) -> list[LegacyDataDir]:
    """Resume confirmed removals and inspect the remaining old data at startup."""
    try:
        with _DELETE_LOCK:
            _resume_deletions(state)
        return list_legacy_data_dirs(state)
    except OSError:
        logger.warning("could not prepare old state database directories", exc_info=True)
        return []


def delete_legacy_data_dirs(state: Path) -> None:
    """Remove all prior versions after confirmation, serializing concurrent requests."""
    with _DELETE_LOCK:
        _resume_deletions(state)
        for path in old_data_paths(state):
            delete_old_data_dir(state, path)
