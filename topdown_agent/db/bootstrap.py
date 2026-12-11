"""Database bootstrap: SQLite floor check, schema initialization, and mismatch refusal."""
from __future__ import annotations

import asyncio
import logging
import os
import sqlite3
from pathlib import Path
from typing import Any

from topdown_agent.db.connection import Database, _LoopLock, log_database_size
from topdown_agent.path_bounds import str_within

logger = logging.getLogger(__name__)
SCHEMA_VERSION = 2
APP_ID = 0x4D535259
MIN_SQLITE_VERSION = (3, 37)
SCHEMA_PATH = Path(__file__).with_name("schema.sql")
#: Read to refuse a data directory on a network file system (WAL needs shared memory).
MOUNTINFO = Path("/proc/self/mountinfo")
_NETWORK_FS_PREFIXES = ("nfs", "smb")
_NETWORK_FS = frozenset({"cifs", "fuse.sshfs"})
# Opening is rare and must not run twice for one Database (two first callers would both
# find an empty file and both try to create the tables).
_OPEN_LOCK = _LoopLock()


class StateBootstrapError(RuntimeError):
    """Raised when opening a state directory fails version, identity, or drift checks."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"[{code}] {message}")


def _has_sql_content(stmt: str) -> bool:
    return any(
        line.strip() and not line.lstrip().startswith("--")
        for line in stmt.splitlines()
    )


def split_statements(sql: str) -> list[str]:
    """Split ``sql`` into executable statements using ``sqlite3.complete_statement``."""
    statements: list[str] = []
    buf = ""
    for line in sql.splitlines(keepends=True):
        buf += line
        if sqlite3.complete_statement(buf):
            stmt = buf.strip()
            if stmt and _has_sql_content(stmt):
                statements.append(stmt)
            buf = ""
    tail = buf.strip()
    if tail and _has_sql_content(tail):
        statements.append(tail)
    return statements


def _normalize_sql(sql: str | None) -> str:
    return " ".join((sql or "").split())


def schema_fingerprint_sync(conn: sqlite3.Connection) -> tuple[Any, ...]:
    """Compute a structural fingerprint of tables, indexes, triggers, and STRICT flags."""
    master_rows = conn.execute(
        "SELECT type, name, tbl_name, sql FROM sqlite_master "
        "WHERE type IN ('table', 'index', 'trigger') "
        "ORDER BY type, name, tbl_name"
    ).fetchall()
    master = tuple((t, n, tbl, _normalize_sql(s)) for t, n, tbl, s in master_rows)
    table_rows = conn.execute(
        "SELECT name, type, ncol, wr, strict FROM pragma_table_list "
        "WHERE schema = 'main' AND name NOT LIKE 'sqlite_%' "
        "ORDER BY name"
    ).fetchall()
    return (master, tuple(tuple(r) for r in table_rows))


def expected_fingerprint(schema_sql: str) -> tuple[Any, ...]:
    """Build ``schema_sql`` in an in-memory SQLite database and return its fingerprint."""
    conn = sqlite3.connect(":memory:")
    try:
        for stmt in split_statements(schema_sql):
            conn.execute(stmt)
        return schema_fingerprint_sync(conn)
    finally:
        conn.close()


def _verify_existing_metadata(
    conn: sqlite3.Connection,
    data_dir: Path,
    schema_sql: str,
    app_id: int,
    user_version: int,
) -> None:
    if app_id != APP_ID:
        raise StateBootstrapError(
            "STATE_NOT_MSRYZEN",
            f"Refusing to open state directory {data_dir}: expected application_id "
            f"{APP_ID:#x}, found {app_id:#x}; no data was modified.",
        )
    if user_version != SCHEMA_VERSION:
        raise StateBootstrapError(
            "STATE_SCHEMA_VERSION",
            f"Refusing to open state directory {data_dir}: expected schema version "
            f"{SCHEMA_VERSION}, found {user_version}; no data was modified.",
        )
    if schema_fingerprint_sync(conn) != expected_fingerprint(schema_sql):
        raise StateBootstrapError(
            "STATE_SCHEMA_DRIFT",
            f"Refusing to open state directory {data_dir}: schema fingerprint does not match "
            f"schema.sql for version {SCHEMA_VERSION}; no data was modified.",
        )


def sqlite_uri_path(path: Path) -> Path:
    """Return a Path without Windows extended-length prefixes so ``.as_uri()`` builds a valid URI."""
    resolved = str(path.resolve())
    if resolved.startswith("\\\\?\\UNC\\"):
        resolved = "\\\\" + resolved[8:]
    elif resolved.startswith("\\\\?\\"):
        resolved = resolved[4:]
    return Path(resolved)


def _inspect_existing(db_path: Path, schema_sql: str) -> str:
    if not db_path.exists():
        return "init"
    data_dir = db_path.parent
    ro_uri = f"{sqlite_uri_path(db_path).as_uri()}?mode=ro"
    try:
        conn = sqlite3.connect(ro_uri, uri=True)
    except sqlite3.DatabaseError as exc:
        raise StateBootstrapError(
            "STATE_NOT_MSRYZEN",
            f"Refusing to open state directory {data_dir}: unreadable database "
            f"({type(exc).__name__}); no data was modified.",
        ) from exc
    try:
        try:
            master_count = conn.execute("SELECT count(*) FROM sqlite_master").fetchone()[0]
            user_version = conn.execute("PRAGMA user_version").fetchone()[0]
            app_id = conn.execute("PRAGMA application_id").fetchone()[0]
        except sqlite3.DatabaseError as exc:
            raise StateBootstrapError(
                "STATE_NOT_MSRYZEN",
                f"Refusing to open state directory {data_dir}: not a valid SQLite database "
                f"({type(exc).__name__}); no data was modified.",
            ) from exc
        if master_count == 0 and user_version == 0 and app_id == 0:
            return "init"
        _verify_existing_metadata(conn, data_dir, schema_sql, app_id, user_version)
        return "ok"
    finally:
        conn.close()


async def _initialize_schema(db: Database, schema_sql: str) -> None:
    async with db.write() as tx:
        for stmt in split_statements(schema_sql):
            await tx.execute(stmt)
        await tx.execute(f"PRAGMA application_id = {APP_ID}")
        await tx.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")


def data_dir_of(state_dir: Path) -> Path:
    """The directory of this schema version's databases: ``<state_dir>/db-v{SCHEMA_VERSION}``."""
    return Path(state_dir) / f"db-v{SCHEMA_VERSION}"


def state_database(state_dir: Path) -> Database:
    """The not yet opened ``Database`` of ``state_dir``; ``ensure_open`` opens it."""
    return Database(data_dir_of(state_dir) / "jobs.db")


def _decode_mount_field(text: str) -> str:
    # mountinfo escapes space, tab, newline and backslash as \ooo
    out, i = [], 0
    while i < len(text):
        if text[i] == "\\" and text[i + 1:i + 4].isdigit():
            out.append(chr(int(text[i + 1:i + 4], 8)))
            i += 4
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def _filesystem_type(path: Path) -> str | None:
    """The type of the file system ``path`` is on, from the deepest mount point above it."""
    target = os.path.realpath(path)
    best, fstype = "", None
    for line in MOUNTINFO.read_text(encoding="utf-8").splitlines():
        head, sep, tail = line.partition(" - ")
        fields = head.split()
        if not sep or len(fields) < 5 or not tail.split():
            continue
        mount = _decode_mount_field(fields[4])
        if str_within(mount, target, windows=False) and len(mount) >= len(best):
            best, fstype = mount, tail.split()[0]
    return fstype


def _refuse_network_fs(data_dir: Path) -> None:
    if not MOUNTINFO.exists():
        return
    fstype = _filesystem_type(data_dir)
    if fstype and (fstype in _NETWORK_FS or fstype.startswith(_NETWORK_FS_PREFIXES)):
        raise StateBootstrapError(
            "STATE_DIR_ON_NETWORK_FS",
            f"Refusing to open state directory {data_dir}: it is on a {fstype} file system, "
            "where SQLite's WAL mode is unsafe; choose a local directory. No data was modified.",
        )


async def ensure_open(db: Database) -> None:
    """Open ``db`` (made by ``state_database``) if it is not open, checking it first.

    Validates SQLite version (>= 3.37 for STRICT tables), takes the state directory's
    one-backend lock, refuses a network file system, then opens the database. An absent
    or empty database is initialized atomically in a single ``BEGIN IMMEDIATE``
    transaction. Any existing database with a mismatched ``application_id``,
    ``user_version``, or schema fingerprint is refused read-only without modifying the file.

    Raises:
        StateBootstrapError: On unsupported SQLite version, a network file system, or
            metadata/schema mismatch.
        DataDirBusy: When another process holds the state directory.
    """
    # Imported here: the runtime package imports the stores, which import this module.
    from topdown_agent.db import legacy_data
    from topdown_agent.runtime.backend_lock import hold_data_dir

    if db.is_open:
        return
    async with _OPEN_LOCK:
        if db.is_open:
            return
        data_dir = db.data_dir
        state_dir = data_dir.parent
        if sqlite3.sqlite_version_info < MIN_SQLITE_VERSION:
            raise StateBootstrapError(
                "STATE_SQLITE_VERSION",
                f"SQLite >= 3.37 is required for STRICT tables (found {sqlite3.sqlite_version}); "
                f"state directory {state_dir} was not opened and no data was modified.",
            )
        await asyncio.to_thread(hold_data_dir, state_dir)
        await asyncio.to_thread(_refuse_network_fs, data_dir)
        schema_sql = await asyncio.to_thread(Path(SCHEMA_PATH).read_text, encoding="utf-8")
        mode = await asyncio.to_thread(_inspect_existing, db.db_path, schema_sql)
        await db.open()
        if mode == "init":
            try:
                await _initialize_schema(db, schema_sql)
            except BaseException:
                await db.close()
                raise
        async with db.read() as conn:
            await log_database_size(conn, db.db_path)
        old_dirs = await asyncio.to_thread(legacy_data.prepare_legacy_data, state_dir)
        if old_dirs:
            logger.info("found %d data directories from other versions", len(old_dirs))


async def open_state(state_dir: Path) -> Database:
    """Open or initialize ``<state_dir>/db-v{SCHEMA_VERSION}/jobs.db`` (see ``ensure_open``).

    Returns:
        An open :class:`Database` handle ready for ``write()`` and ``read()``.
    """
    db = state_database(state_dir)
    await ensure_open(db)
    return db
