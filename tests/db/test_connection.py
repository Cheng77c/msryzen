"""Tests for Database connection management, locking, and WriteTx boundaries."""
from __future__ import annotations

import asyncio
import contextlib
from concurrent.futures import CancelledError, Future
from pathlib import Path
from typing import Any, cast

import pytest

from topdown_agent.db.bootstrap import open_state
from topdown_agent.db.connection import (
    Database,
    DatabaseReadWriteError,
    DatabaseReentrancyError,
    ReadConn,
    WriteTx,
)


def test_tx_and_read_handles_cannot_be_instantiated_directly() -> None:
    with pytest.raises(RuntimeError):
        WriteTx(cast(Any, object()))
    with pytest.raises(RuntimeError):
        ReadConn(cast(Any, object()))


async def test_database_context_manager_and_executemany(tmp_path: Path) -> None:
    db_file = tmp_path / "cm.db"
    async with Database(db_file) as db:
        assert db.is_open
        assert db.data_dir == tmp_path.resolve()
        async with db.write() as tx:
            await tx.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, label TEXT) STRICT")
            await tx.executemany(
                "INSERT INTO items (id, label) VALUES (?, ?)",
                [(1, "a"), (2, "b")],
            )
        async with db.read() as conn:
            cur = await conn.execute("SELECT count(*) FROM items")
            assert (await cur.fetchone())[0] == 2
    assert not db.is_open


async def test_write_commits_and_rolls_back_on_error(tmp_path: Path) -> None:
    db = await open_state(tmp_path)
    try:
        async with db.write() as tx:
            await tx.execute(
                "INSERT INTO roots (root_id, kind, abs_path, created_at) VALUES (?, ?, ?, ?)",
                ("w_ok", "workspace", "/tmp/ws-ok", "2026-11-18T00:00:00.000000Z"),
            )

        with pytest.raises(RuntimeError, match="abort"):
            async with db.write() as tx:
                await tx.execute(
                    "INSERT INTO roots (root_id, kind, abs_path, created_at) VALUES (?, ?, ?, ?)",
                    ("w_fail", "workspace", "/tmp/ws-fail", "2026-11-18T00:00:00.000000Z"),
                )
                raise RuntimeError("abort")

        async with db.read() as conn:
            cur = await conn.execute("SELECT root_id FROM roots ORDER BY root_id")
            rows = [r["root_id"] for r in await cur.fetchall()]
            assert rows == ["w_ok"]
    finally:
        await db.close()


async def test_read_rejects_write_and_rolls_back(tmp_path: Path) -> None:
    db = await open_state(tmp_path)
    try:
        with pytest.raises(DatabaseReadWriteError):
            async with db.read() as conn:
                await conn.execute(
                    "INSERT INTO roots (root_id, kind, abs_path, created_at) VALUES (?, ?, ?, ?)",
                    ("w_bad", "workspace", "/tmp/ws-bad", "2026-11-18T00:00:00.000000Z"),
                )

        async with db.read() as conn:
            cur = await conn.execute("SELECT count(*) FROM roots")
            assert (await cur.fetchone())[0] == 0
    finally:
        await db.close()


async def _assert_reentrant_write_fails(db: Database) -> None:
    with pytest.raises(DatabaseReentrancyError):
        async with db.write():
            pass


async def _assert_reentrant_read_fails(db: Database) -> None:
    with pytest.raises(DatabaseReentrancyError):
        async with db.read():
            pass


async def test_reentrancy_raises_instead_of_hanging(tmp_path: Path) -> None:
    async with await open_state(tmp_path) as db:
        async with db.write():
            await _assert_reentrant_write_fails(db)
            await _assert_reentrant_read_fails(db)
        async with db.read():
            await _assert_reentrant_write_fails(db)


def test_loop_lock_works_across_event_loops(tmp_path: Path) -> None:
    db = Database(tmp_path / "loop.db")

    async def contend() -> None:
        await db.open()
        async with db.write() as tx:
            await tx.execute("CREATE TABLE IF NOT EXISTS t (id INTEGER PRIMARY KEY) STRICT")

        async def hold() -> None:
            async with db.write() as tx:
                await tx.execute("INSERT INTO t (id) VALUES (?)", (1,))
                await asyncio.sleep(0.02)

        async def wait() -> None:
            await asyncio.sleep(0.005)
            async with db.read() as conn:
                cur = await conn.execute("SELECT count(*) FROM t")
                assert (await cur.fetchone())[0] == 1

        await asyncio.gather(hold(), wait())
        await db.close()

    asyncio.run(contend())

    async def second_loop() -> None:
        await db.open()
        async with db.read() as conn:
            cur = await conn.execute("SELECT count(*) FROM t")
            assert (await cur.fetchone())[0] == 1
        await db.close()

    asyncio.run(second_loop())


async def test_database_rejects_overlapping_use_from_another_thread(tmp_path: Path) -> None:
    async def read(db: Database) -> int:
        async with db.read() as conn, conn.execute("SELECT 1") as cursor:
            return (await cursor.fetchone())[0]

    async def bounded_read(db: Database) -> int:
        return await asyncio.wait_for(read(db), timeout=0.5)

    async with await open_state(tmp_path) as db:
        async with db.write():
            with pytest.raises(RuntimeError, match="overlap across threads"):
                await asyncio.to_thread(asyncio.run, bounded_read(db))
        assert await asyncio.to_thread(asyncio.run, bounded_read(db)) == 1


async def test_cancelled_waiter_allows_thread_handoff(tmp_path: Path) -> None:
    waiting = asyncio.Event()

    async def wait_for_read(db: Database) -> None:
        waiting.set()
        async with db.read():
            pass

    async def read_on_worker(db: Database) -> None:
        async with db.read() as conn, conn.execute("SELECT 1") as cursor:
            assert (await cursor.fetchone())[0] == 1

    async with await open_state(tmp_path) as db:
        async with db.read():
            waiter = asyncio.create_task(wait_for_read(db))
            await waiting.wait()
            waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter
        await asyncio.to_thread(asyncio.run, asyncio.wait_for(read_on_worker(db), timeout=5))


async def test_main_thread_rejected_while_worker_holds_lock(tmp_path: Path) -> None:
    main_loop = asyncio.get_running_loop()
    acquired = asyncio.Event()
    release = Future[None]()

    async def hold_read_lock(db: Database) -> None:
        async with db.read():
            main_loop.call_soon_threadsafe(acquired.set)
            await asyncio.wrap_future(release)

    async with await open_state(tmp_path) as db:
        holder = asyncio.create_task(asyncio.to_thread(asyncio.run, hold_read_lock(db)))
        try:
            await asyncio.wait_for(acquired.wait(), timeout=5)
            with pytest.raises(RuntimeError, match="overlap across threads"):
                await asyncio.wait_for(db.close(), timeout=0.5)
        finally:
            release.set_result(None)
            await holder


async def test_operations_before_open_raise(tmp_path: Path) -> None:
    db = Database(tmp_path / "unopened.db")
    assert not db.is_open
    with pytest.raises(RuntimeError, match="not open"):
        async with db.write():
            pass
    with pytest.raises(RuntimeError, match="not open"):
        async with db.read():
            pass


# --- L8-F3: hang root causes (cross-loop lock release, close on a dead connection) ---


def test_loop_lock_release_wakes_a_waiter_on_another_loop() -> None:
    """Releasing from loop A must wake a waiter parked on loop B promptly (not leave B asleep)."""
    import threading

    from topdown_agent.db.connection import _LoopLock

    lock = _LoopLock()
    holder_has_lock = threading.Event()
    do_release = threading.Event()
    waiter_started = threading.Event()
    waiter_got_lock = threading.Event()
    waiter_loop: list[asyncio.AbstractEventLoop] = []

    async def holder() -> None:
        async with lock:
            holder_has_lock.set()
            while not do_release.is_set():
                await asyncio.sleep(0.01)

    async def waiter() -> None:
        waiter_loop.append(asyncio.get_running_loop())
        waiter_started.set()
        async with lock:
            waiter_got_lock.set()

    th = threading.Thread(target=lambda: asyncio.run(holder()), daemon=True)
    tw = threading.Thread(target=lambda: asyncio.run(waiter()), daemon=True)
    th.start()
    assert holder_has_lock.wait(5)
    tw.start()
    assert waiter_started.wait(5)
    # Let the waiter park on the lock and its loop go idle in select().
    threading.Event().wait(0.3)
    do_release.set()
    woke = waiter_got_lock.wait(3)
    if not woke:  # unblock the stuck loop so the daemon thread can finish
        waiter_loop[0].call_soon_threadsafe(lambda: None)
        waiter_got_lock.wait(2)
    th.join(5)
    tw.join(5)
    assert woke, "waiter on another loop was not woken by the release"


async def test_close_returns_when_the_connection_is_dead(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """close() must not hang when truncate_wal/conn.close never complete (dead aiosqlite worker)."""
    from topdown_agent.db import connection as connection_mod

    monkeypatch.setattr(connection_mod, "CLOSE_TIMEOUT_S", 0.2, raising=False)
    db = await open_state(tmp_path)
    real_conn = db._conn
    assert real_conn is not None

    async def never(*_a: Any, **_k: Any) -> None:
        await asyncio.Future()

    monkeypatch.setattr(connection_mod, "truncate_wal", never)
    monkeypatch.setattr(real_conn, "close", never)
    try:
        await asyncio.wait_for(db.close(), timeout=3)
        assert db._conn is None
    finally:
        monkeypatch.undo()
        await real_conn.close()


class _LoopThread:
    """A loop running in a daemon thread, for driving _LoopLock from several loops."""

    def __init__(self) -> None:
        import threading

        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()

    def submit(self, coro: Any) -> Any:
        return asyncio.run_coroutine_threadsafe(coro, self.loop)

    def stop(self) -> None:
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(5)
        if not self.thread.is_alive():
            self.loop.close()


def _wait_for_waiters(lock: Any, count: int) -> None:
    import time

    deadline = time.monotonic() + 5
    while len(getattr(lock._lock, "_waiters", None) or ()) < count:
        assert time.monotonic() < deadline, "waiters never parked"
        time.sleep(0.01)


def test_loop_lock_release_survives_the_targeted_waiter_being_cancelled() -> None:
    """The waiter picked by a release is cancelled before the queued callback runs.

    A waiter from another loop parks in the meantime; the stale callback must not
    resolve that waiter's future from the wrong thread.
    """
    import threading

    from topdown_agent.db.connection import _LoopLock

    lock = _LoopLock()
    a, b, c = _LoopThread(), _LoopThread(), _LoopThread()
    try:
        holding = threading.Event()
        let_go = threading.Event()
        w1_task: list[asyncio.Task[Any]] = []

        async def hold() -> None:
            async with lock:
                holding.set()
                while not let_go.is_set():
                    await asyncio.sleep(0.01)

        async def take() -> str:
            async with lock:
                return "got"

        async def take_first() -> str:
            w1_task.append(cast(Any, asyncio.current_task()))
            return await take()

        a.submit(hold())
        assert holding.wait(5)
        w1 = b.submit(take_first())
        _wait_for_waiters(lock, 1)
        # Hold back every callback the release sends to loop B.
        real_call = b.loop.call_soon_threadsafe
        held: list[Any] = []
        cast(Any, b.loop).call_soon_threadsafe = lambda cb, *args, **kw: held.append((cb, args))
        let_go.set()
        import time

        deadline = time.monotonic() + 5
        while not held:
            assert time.monotonic() < deadline, "release did not hand off to the waiter loop"
            time.sleep(0.01)
        # W1 is cancelled and leaves the queue; a waiter from loop C parks on the still-locked lock.
        real_call(w1_task[0].cancel)
        with pytest.raises(CancelledError):
            w1.result(timeout=5)
        w2 = c.submit(take())
        threading.Event().wait(0.3)
        for cb, args in held:
            real_call(cb, *args)
        assert w2.result(timeout=5) == "got"
    finally:
        for t in (a, b, c):
            with contextlib.suppress(AttributeError):
                del cast(Any, t.loop).call_soon_threadsafe
            t.stop()


def test_loop_lock_release_skips_a_waiter_whose_loop_is_closed() -> None:
    import collections
    import threading

    from topdown_agent.db.connection import _LoopLock

    lock = _LoopLock()
    a, c = _LoopThread(), _LoopThread()
    try:
        holding = threading.Event()
        let_go = threading.Event()

        async def hold() -> None:
            async with lock:
                holding.set()
                while not let_go.is_set():
                    await asyncio.sleep(0.01)

        async def take() -> str:
            async with lock:
                return "got"

        a.submit(hold())
        assert holding.wait(5)
        dead = asyncio.new_event_loop()
        stale = dead.create_future()
        dead.close()
        if lock._lock._waiters is None:
            lock._lock._waiters = collections.deque()
        lock._lock._waiters.append(stale)
        w2 = c.submit(take())
        _wait_for_waiters(lock, 2)
        let_go.set()
        assert w2.result(timeout=5) == "got"
    finally:
        for t in (a, c):
            t.stop()
