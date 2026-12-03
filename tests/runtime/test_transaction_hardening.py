"""JobStore.transaction() must never leave a transaction open on the shared
connection when the task is cancelled while waiting for BEGIN; in WAL mode a
reader on another connection does not block a write. Also: concurrent
ArtifactStore.add_version calls must not collide on (artifact_id, version)."""
import asyncio
import hashlib
import sqlite3
from pathlib import Path

import pytest_asyncio

from tests.helpers.state import make_job_store, seed_thread, state_db_file
from topdown_agent.runtime.artifact_store import ArtifactStore
from topdown_agent.runtime.store import JobStore


@pytest_asyncio.fixture
async def store(tmp_path: Path):
    s = await make_job_store(tmp_path)
    await s.initialize()
    await s.database._conn.execute("PRAGMA busy_timeout=300")
    yield s
    await s.close()


async def _write(store: JobStore, n: int) -> None:
    async with store.transaction() as db:
        await db.execute(
            "INSERT OR REPLACE INTO recent_user_ops(thread_id, op, node_id, detail_json, at)"
            " VALUES (?, 'x', NULL, '{}', ?)", (f"th{n}", "t"),
        )


async def test_cancel_while_waiting_for_begin_leaves_no_open_transaction(
    store: JobStore, tmp_path: Path
) -> None:
    other = sqlite3.connect(state_db_file(tmp_path), isolation_level=None)
    other.execute("BEGIN IMMEDIATE")  # holds the write lock; our BEGIN waits
    task = asyncio.create_task(_write(store, 1))
    await asyncio.sleep(0.1)
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    other.execute("ROLLBACK")  # the orphaned BEGIN can now take effect
    other.close()
    await asyncio.sleep(0.6)
    assert not store.database._conn.in_transaction
    await _write(store, 2)


async def test_a_reader_on_another_connection_does_not_block_a_write(
    store: JobStore, tmp_path: Path
) -> None:
    reader = sqlite3.connect(state_db_file(tmp_path), isolation_level=None)
    reader.execute("BEGIN")
    reader.execute("SELECT count(*) FROM nodes").fetchone()   # WAL: the read snapshot holds no lock
    await _write(store, 1)
    assert not store.database._conn.in_transaction
    reader.execute("COMMIT")
    # other connections are not locked out either
    other = sqlite3.connect(state_db_file(tmp_path), timeout=0.3)
    other.execute("SELECT count(*) FROM nodes").fetchone()
    other.close()
    await _write(store, 2)
    reader.close()


async def test_concurrent_add_version_gets_distinct_versions(
    store: JobStore, tmp_path: Path
) -> None:
    arts = ArtifactStore(store)
    await seed_thread(store, "th", tmp_path)
    p = tmp_path / "a.txt"
    p.write_text("0")
    first = await arts.register(
        thread_id="th", title="a", kind="text", mime="text/plain", path=p,
        sha256=hashlib.sha256(b"0").hexdigest(), bytes=1,
    )

    async def add(i: int):
        q = tmp_path / f"v{i}.txt"
        q.write_text(str(i))
        return await arts.add_version(
            first.artifact_id, path=q, sha256=hashlib.sha256(str(i).encode()).hexdigest(), bytes=1,
        )

    res = await asyncio.gather(*(add(i) for i in range(1, 11)), return_exceptions=True)
    assert [r for r in res if isinstance(r, BaseException)] == []
    assert sorted(r.version for r in res) == list(range(2, 12))
