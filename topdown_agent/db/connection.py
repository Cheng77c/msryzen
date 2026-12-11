"""Single-writer SQLite connection, transaction boundaries, and re-entrancy guards."""
from __future__ import annotations

import asyncio
import contextlib
import contextvars
import logging
import os
import sqlite3
import sys
import threading
from collections.abc import AsyncIterator, Iterable
from pathlib import Path
from typing import Any, cast

import aiosqlite

logger = logging.getLogger(__name__)
JOURNAL_SIZE_LIMIT_BYTES = 64 * 1024 * 1024
BUSY_TIMEOUT_MS = 10000
# Upper bound for each close step; a dead aiosqlite worker never answers, so close must not wait for it.
CLOSE_TIMEOUT_S = 5.0

_WRITE_TX_TOKEN = object()
_READ_CONN_TOKEN = object()

_HELD: contextvars.ContextVar[tuple[tuple[int, Any, str], ...]] = contextvars.ContextVar(
    "database_held_locks",
    default=(),
)


class DatabaseReadWriteError(RuntimeError):
    """Raised when a Database.read() block leaves an open transaction (performed a write)."""


class DatabaseReentrancyError(RuntimeError):
    """Raised when a task holding the Database lock tries to re-enter write() or read()."""


class _WakeSafeLock(asyncio.Lock):
    """asyncio.Lock whose waiter wake-up is safe when the waiter lives on another event loop."""

    def _wake_up_first(self) -> None:
        # The stock version calls fut.set_result() directly; from another loop's thread that
        # leaves the waiter's loop asleep in select(). Hand the wake-up to the waiter's own loop,
        # deciding at call time so a waiter cancelled meanwhile is simply skipped.
        waiters = self._waiters
        while waiters:
            fut = next(iter(waiters))
            if fut.done():
                return  # its owner is unwinding and wakes the next waiter itself
            loop = fut.get_loop()
            try:
                running = asyncio.get_running_loop()
            except RuntimeError:
                running = None
            if loop is running:
                fut.set_result(True)
                return
            try:
                loop.call_soon_threadsafe(_resolve_if_pending, fut)
                return
            except RuntimeError:  # the waiter's loop is closed: drop it and wake the next one
                with contextlib.suppress(ValueError):
                    waiters.remove(fut)


def _resolve_if_pending(fut: asyncio.Future[Any]) -> None:
    if not fut.done():
        fut.set_result(True)


class _LoopLock:
    """Asyncio lock that drops loop binding when idle so consecutive loops work cleanly."""

    def __init__(self) -> None:
        self._lock = _WakeSafeLock()

    async def _acquire(self) -> None:
        lock = self._lock
        if (
            not getattr(lock, "_waiters", None)
            and getattr(lock, "_loop", None) is not asyncio.get_running_loop()
        ):
            cast(Any, lock)._loop = None
        await lock.acquire()

    async def __aenter__(self) -> None:
        await self._acquire()

    async def __aexit__(self, *exc: object) -> None:
        self._release()

    def _release(self) -> None:
        self._lock.release()
        if not getattr(self._lock, "_waiters", None):
            cast(Any, self._lock)._loop = None


class _GuardedLock(_LoopLock):
    """Reject task re-entry and overlapping use across threads."""

    def __init__(self) -> None:
        super().__init__()
        self._tokens: list[contextvars.Token[tuple[tuple[int, Any, str], ...]]] = []
        self._thread_guard = threading.Lock()
        self._thread_id: int | None = None
        self._thread_users = 0

    async def __aenter__(self) -> None:
        name = sys._getframe(1).f_code.co_name
        task = asyncio.current_task()
        held = _HELD.get()
        for sid, owner, outer in held:
            if sid == id(self) and owner is task:
                raise DatabaseReentrancyError(
                    f"Database.{name}() called while task already holds lock in Database.{outer}(); "
                    "reuse the open transaction/read handle instead of nesting."
                )
        thread_id = threading.get_ident()
        with self._thread_guard:
            if self._thread_users and self._thread_id != thread_id:
                raise RuntimeError("Database operations cannot overlap across threads")
            self._thread_id = thread_id
            # A queued task still binds the asyncio lock to this thread.
            self._thread_users += 1
        try:
            await self._acquire()
        except BaseException:
            with self._thread_guard:
                self._thread_users -= 1
            raise
        self._tokens.append(_HELD.set((*held, (id(self), task, name))))

    async def __aexit__(self, *exc: object) -> None:
        try:
            _HELD.reset(self._tokens.pop())
        finally:
            with self._thread_guard:
                self._release()
                self._thread_users -= 1


class WriteTx:
    """Write-transaction handle constructed exclusively by Database.write()."""

    def __init__(self, conn: aiosqlite.Connection, *, _token: object | None = None) -> None:
        if _token is not _WRITE_TX_TOKEN:
            raise RuntimeError("WriteTx can only be constructed by Database.write()")
        self._conn = conn

    def execute(self, sql: str, parameters: Iterable[Any] = ()) -> Any:
        """Execute a SQL statement inside the active BEGIN IMMEDIATE transaction."""
        return self._conn.execute(sql, parameters)

    def executemany(self, sql: str, parameters: Iterable[Iterable[Any]]) -> Any:
        """Execute a parameterized SQL statement for each row in ``parameters``."""
        return self._conn.executemany(sql, parameters)


class ReadConn:
    """Read-only handle yielded by Database.read() without commit/rollback methods."""

    def __init__(self, conn: aiosqlite.Connection, *, _token: object | None = None) -> None:
        if _token is not _READ_CONN_TOKEN:
            raise RuntimeError("ReadConn can only be constructed by Database.read()")
        self._conn = conn

    def execute(self, sql: str, parameters: Iterable[Any] = ()) -> Any:
        """Execute a read-only SQL query under the database lock."""
        return self._conn.execute(sql, parameters)


async def apply_pragmas(conn: aiosqlite.Connection) -> None:
    """Apply L8 runtime SQLite PRAGMAs on an open connection."""
    await conn.execute("PRAGMA journal_mode=WAL")
    await conn.execute("PRAGMA synchronous=FULL")
    await conn.execute("PRAGMA foreign_keys=ON")
    await conn.execute(f"PRAGMA busy_timeout={BUSY_TIMEOUT_MS}")
    await conn.execute("PRAGMA secure_delete=ON")
    await conn.execute(f"PRAGMA journal_size_limit={JOURNAL_SIZE_LIMIT_BYTES}")


async def log_database_size(conn: ReadConn | aiosqlite.Connection, path: Path) -> None:
    """Log the main file size and the database's current page inventory."""
    async with conn.execute("SELECT * FROM pragma_page_count(), pragma_freelist_count()") as cursor:
        pages, free_pages = await cursor.fetchone()
    stat = await asyncio.to_thread(path.stat)
    logger.info("%s size_bytes=%d page_count=%d freelist_count=%d", path.name, stat.st_size, pages, free_pages)


async def truncate_wal(conn: aiosqlite.Connection, database_name: str) -> None:
    """Try to truncate SQLite's WAL while holding the connection owner's lock."""
    timeout = (await conn.execute_fetchall("PRAGMA busy_timeout"))[0][0]
    try:
        # A long-lived reader must not hold up a completed deletion or shutdown.
        await conn.execute_fetchall("PRAGMA busy_timeout=0")
        (busy, _, _), = await conn.execute_fetchall("PRAGMA wal_checkpoint(TRUNCATE)")
    except sqlite3.Error as exc:
        logger.warning("%s WAL checkpoint failed: %s", database_name, exc)
    else:
        if busy:
            logger.warning("%s WAL checkpoint busy; retry on the next deletion or shutdown", database_name)
    finally:
        await conn.execute_fetchall(f"PRAGMA busy_timeout={timeout}")


async def _commit_or_rollback(conn: aiosqlite.Connection) -> None:
    try:
        await conn.commit()
    except BaseException:
        await conn.rollback()
        raise


async def _join_worker(conn: aiosqlite.Connection) -> None:
    """Wait for aiosqlite's worker thread to exit after close() resolves its stop future."""
    thread = getattr(conn, "_thread", None)
    if thread is not None and thread.is_alive():
        await asyncio.to_thread(thread.join, CLOSE_TIMEOUT_S)


class Database:
    """Single-connection async SQLite wrapper owning transaction boundaries and locking."""

    def __init__(self, db_path: str | Path) -> None:
        raw = Path(db_path).expanduser()
        self.db_path = Path(os.path.normpath(os.fspath(raw))) if raw.is_absolute() else raw.resolve(strict=False)
        self._known_paths: set[Path] = {self.db_path}
        self.data_dir = self.db_path.parent
        self._conn: aiosqlite.Connection | None = None
        self._lock = _GuardedLock()

    def remember_path(self, path: Path) -> None:
        """Record an equivalent normalized or resolved path alias for this database."""
        self._known_paths.add(path)

    def matches_path(self, path: Path) -> bool:
        """Return whether *path* matches a known configured or resolved spelling."""
        return path == self.db_path or path in self._known_paths

    @property
    def is_open(self) -> bool:
        """Return whether the underlying SQLite connection is currently open."""
        return self._conn is not None

    async def __aenter__(self) -> Database:
        if self._conn is None:
            await self.open()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    async def open(self) -> None:
        """Open the SQLite connection and configure required PRAGMAs."""
        async with self._lock:
            if self._conn is not None:
                return
            resolved = await asyncio.to_thread(self.db_path.resolve, False)
            self._known_paths.add(resolved)
            self.db_path = resolved
            self.data_dir = resolved.parent
            await asyncio.to_thread(self.data_dir.mkdir, parents=True, exist_ok=True)
            conn = await aiosqlite.connect(str(self.db_path))
            if conn.row_factory is not aiosqlite.Row:
                conn.row_factory = aiosqlite.Row
            try:
                await apply_pragmas(conn)
            except BaseException:
                await conn.close()
                raise
            self._conn = conn

    async def close(self) -> None:
        """Close the SQLite connection if open."""
        async with self._lock:
            if self._conn is None:
                return
            conn = self._conn
            self._conn = None
            try:
                await asyncio.wait_for(truncate_wal(conn, self.db_path.name), CLOSE_TIMEOUT_S)
            except TimeoutError:
                logger.warning(
                    "%s WAL checkpoint timed out after %.1fs on close (path=%s); skipping",
                    self.db_path.name, CLOSE_TIMEOUT_S, self.db_path,
                )
            finally:
                try:
                    await asyncio.wait_for(conn.close(), CLOSE_TIMEOUT_S)
                    await _join_worker(conn)
                except TimeoutError:
                    logger.warning(
                        "%s connection close timed out after %.1fs (path=%s, conn=%r); abandoning it",
                        self.db_path.name, CLOSE_TIMEOUT_S, self.db_path, conn,
                    )

    async def checkpoint_wal(self) -> None:
        """Truncate the WAL after the caller's write transaction has committed."""
        async with self._lock:
            await truncate_wal(self._require_conn(), self.db_path.name)

    def _require_conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("Database is not open; call open() or open_state() first")
        return self._conn

    @contextlib.asynccontextmanager
    async def write(self) -> AsyncIterator[WriteTx]:
        """Acquire the process lock, open a BEGIN IMMEDIATE transaction, and yield WriteTx."""
        async with self._lock:
            conn = self._require_conn()
            try:
                # BEGIN IMMEDIATE sits inside try so a task cancelled while waiting still runs
                # the shielded rollback on the worker thread if BEGIN took effect.
                await conn.execute("BEGIN IMMEDIATE")
                yield WriteTx(conn, _token=_WRITE_TX_TOKEN)
            except BaseException:
                await asyncio.shield(conn.rollback())
                raise
            else:
                await asyncio.shield(_commit_or_rollback(conn))

    @contextlib.asynccontextmanager
    async def read(self) -> AsyncIterator[ReadConn]:
        """Acquire the process lock without starting a transaction and yield ReadConn."""
        async with self._lock:
            conn = self._require_conn()
            try:
                yield ReadConn(conn, _token=_READ_CONN_TOKEN)
            except BaseException:
                if conn.in_transaction:
                    await asyncio.shield(conn.rollback())
                raise
            if conn.in_transaction:
                await asyncio.shield(conn.rollback())
                raise DatabaseReadWriteError(
                    "Database.read() block wrote to the database; write was rolled back. "
                    "Use Database.write() for mutations."
                )
