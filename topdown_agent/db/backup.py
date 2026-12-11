"""Create and retain verified release snapshots of application state."""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

from topdown_agent.common.atomic import write_json_atomic
from topdown_agent.common.timeutil import utcnow
from topdown_agent.config.settings import CheckpointBackend
from topdown_agent.db.bootstrap import SCHEMA_VERSION, data_dir_of, sqlite_uri_path
from topdown_agent.db.connection import BUSY_TIMEOUT_MS
from topdown_agent.platform_layer import file_lock

_RETAIN = 2
_BACKUP_NAME = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}Z-v\d+")


def _copy_database(source: Path, target: Path) -> dict[str, int | str]:
    source_uri = f"{sqlite_uri_path(source).as_uri()}?mode=ro"
    with (
        closing(sqlite3.connect(source_uri, uri=True, timeout=BUSY_TIMEOUT_MS / 1000)) as reader,
        closing(sqlite3.connect(target)) as writer,
    ):
        reader.backup(writer, pages=-1)
        if writer.execute("PRAGMA journal_mode=DELETE").fetchone() != ("delete",):
            raise sqlite3.DatabaseError(f"{source.name}: backup did not switch to DELETE journal mode")
        if writer.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
            raise sqlite3.DatabaseError(f"{source.name}: backup failed integrity_check")
        user_version = writer.execute("PRAGMA user_version").fetchone()[0]
        application_id = writer.execute("PRAGMA application_id").fetchone()[0]
    with target.open("rb") as file:
        os.fsync(file.fileno())
        sha256 = hashlib.file_digest(file, "sha256").hexdigest()
        size_bytes = os.fstat(file.fileno()).st_size
    return {
        "size_bytes": size_bytes, "sha256": sha256, "integrity_check": "ok",
        "user_version": user_version, "application_id": application_id,
    }


def _rotate(out: Path) -> None:
    snapshots = sorted(
        path for path in out.iterdir()
        if _BACKUP_NAME.fullmatch(path.name) and not path.is_symlink() and (path / "manifest.json").is_file()
    )
    for path in snapshots[:-_RETAIN]:
        shutil.rmtree(path)


def backup_state(
    state_dir: Path, out: Path, *, app_version: str, checkpoint_backend: CheckpointBackend = "sqlite",
) -> Path:
    """Snapshot the current version's databases and return the published directory.

    The output root is created if needed. Each database is copied from its own
    online read snapshot. SQLite and filesystem errors propagate to the caller.
    Rotation runs after the new snapshot is verified and durable.
    """
    source = data_dir_of(state_dir)
    names = ("jobs.db", "checkpoints.db") if checkpoint_backend == "sqlite" else ("jobs.db",)
    out.mkdir(parents=True, exist_ok=True)
    with file_lock.locked_directory(out) as lock_fd:
        created_at = utcnow()
        target = out / f"{created_at}-v{SCHEMA_VERSION}"
        with tempfile.TemporaryDirectory(dir=out, prefix=".backup-") as scratch:
            staging = Path(scratch)
            files = {name: _copy_database(source / name, staging / name) for name in names}
            write_json_atomic(staging / "manifest.json", {
                "created_at": created_at, "app_version": app_version, "schema_version": SCHEMA_VERSION, "files": files,
            })
            os.rename(staging, target)
        if lock_fd is not None:
            os.fsync(lock_fd)
        _rotate(out)
        if lock_fd is not None:
            os.fsync(lock_fd)
    return target
