"""P0-12b: external read paths take the JobStore lock, and the lock is not re-entered.

1. Read/write interleave: while one coroutine sits inside ``transaction()`` with an
   uncommitted write, readers in artifact_store /
   experimentalist.store must not see it (they share the connection, so an
   unlocked read sees the uncommitted row). They have to wait for the lock; after
   the writer rolls back they see nothing.
2. Re-entry: entering ``transaction()`` / ``read()`` / a locking method while the
   same task already holds the database lock raises a clear error instead of hanging.
"""
import asyncio
from pathlib import Path

import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.runtime.artifact_store import ArtifactStore
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore
from topdown_agent.runtime.store import JobStore


@pytest_asyncio.fixture
async def store(tmp_path: Path):  # type: ignore[misc]
    s = await make_job_store(tmp_path)
    yield s
    await s.close()


async def _insert_artifact(db) -> None:
    await db.execute(
        "INSERT INTO artifacts (artifact_id, version, thread_id, title, kind, mime,"
        " snapshot_rel, sha256, bytes, created_at) VALUES ('a1', 1, 't', 'x', 'text',"
        " 'text/plain', 'p', 'h', 1, '2026-01-01T00:00:00Z')"
    )


async def _insert_sweep_run(db) -> None:
    await db.execute(
        "INSERT INTO sweep_runs (run_id, thread_id, config_json, state, created_at)"
        " VALUES ('r1', 't', '{}', 'CREATED', '2026-01-01T00:00:00Z')"
    )


CASES = {
    "artifact_get": (_insert_artifact, lambda s: ArtifactStore(s).get("a1")),
    "experimentalist_get_run": (
        _insert_sweep_run, lambda s: ExperimentalistStore(s).get_run("r1")
    ),
    "experimentalist_list_runs": (
        _insert_sweep_run, lambda s: ExperimentalistStore(s).list_runs()
    ),
}


class _HookedResult:
    """Stand-in for aiosqlite's execute() result that runs ``pre`` first."""

    def __init__(self, pre, orig, args, kwargs) -> None:
        self._run = lambda: self._go(pre, orig, args, kwargs)
        self._cur = None

    async def _go(self, pre, orig, args, kwargs):
        await pre()
        return await orig(*args, **kwargs)

    def __await__(self):
        return self._run().__await__()

    async def __aenter__(self):
        self._cur = await self._run()
        return self._cur

    async def __aexit__(self, *exc) -> None:
        await self._cur.close()


@pytest.mark.parametrize("case", sorted(CASES))
async def test_read_not_interleaved_with_transaction(
    store: JobStore, case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reader's first statement is held at the door while a writer tries to open
    a transaction and write. A reader that holds the store lock keeps the writer
    out, so it sees nothing. An unlocked reader lets the writer in and then reads
    the writer's uncommitted row on the shared connection."""
    write, read = CASES[case]
    in_txn = asyncio.Event()
    release = asyncio.Event()
    armed = [True]
    tasks: list[asyncio.Task] = []

    async def writer() -> None:
        try:
            async with store.transaction() as db:
                await write(db)
                in_txn.set()
                await release.wait()
                raise RuntimeError("force rollback")
        except RuntimeError:
            pass

    async def pre() -> None:
        tasks.append(asyncio.create_task(writer()))
        try:
            await asyncio.wait_for(in_txn.wait(), 0.5)
        except asyncio.TimeoutError:
            pass  # writer is blocked behind the reader's lock: the good case

    db = store.database._conn
    orig = db.execute

    def hooked(*args, **kwargs):
        if armed[0]:
            armed[0] = False
            return _HookedResult(pre, orig, args, kwargs)
        return orig(*args, **kwargs)

    monkeypatch.setattr(db, "execute", hooked)
    result = await asyncio.wait_for(read(store), 5)
    release.set()
    for t in tasks:
        await asyncio.wait_for(t, 5)
    assert armed[0] is False, "hook never fired"
    assert not result, f"read saw an uncommitted write: {result!r}"


async def _expect_reentry_error(coro, *names: str) -> None:
    try:
        await asyncio.wait_for(coro, 1.0)
    except BaseException as exc:  # noqa: BLE001 - hang shows up as TimeoutError
        assert type(exc).__name__ == "DatabaseReentrancyError", repr(exc)
        for n in names:
            assert n in str(exc), str(exc)
    else:
        raise AssertionError("re-entry did not raise")


async def test_transaction_in_transaction_raises(store: JobStore) -> None:
    async def go() -> None:
        async with store.transaction():
            async with store.transaction():
                pass

    await _expect_reentry_error(go(), "write")


async def test_read_in_transaction_raises(store: JobStore) -> None:
    async def go() -> None:
        async with store.transaction():
            async with store.read():
                pass

    await _expect_reentry_error(go(), "read", "write")


async def test_transaction_in_read_raises(store: JobStore) -> None:
    async def go() -> None:
        async with store.read():
            async with store.transaction():
                pass

    await _expect_reentry_error(go(), "write", "read")


async def test_locking_method_in_transaction_raises(store: JobStore) -> None:
    async def go() -> None:
        async with store.transaction():
            await store.update_agent_note("nope", "x")

    await _expect_reentry_error(go(), "write")


async def test_lock_usable_after_reentry_error(store: JobStore) -> None:
    async def go() -> None:
        async with store.transaction():
            async with store.read():
                pass

    with pytest.raises(BaseException):
        await asyncio.wait_for(go(), 1.0)
    await asyncio.wait_for(store.update_agent_note("nope", "x"), 2.0)


async def test_other_task_waits_not_raises(store: JobStore) -> None:
    """Another task (even a child spawned inside the block) just waits."""
    got = []

    async def other() -> None:
        async with store.read():
            got.append(1)

    async with store.transaction():
        t = asyncio.create_task(other())
        await asyncio.sleep(0.1)
        assert got == []
    await asyncio.wait_for(t, 2.0)
    assert got == [1]


async def test_two_stores_are_independent(store: JobStore, tmp_path: Path) -> None:
    other = await make_job_store(tmp_path / "other")
    try:
        async with store.transaction():
            async with other.read():
                pass
    finally:
        await other.close()


async def test_read_block_holds_lock_across_statements(
    store: JobStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hook before the SECOND statement of a two-SELECT read block
    (get_hypotheses_for_run). A writer that gets in between would add an
    uncommitted 'reflect' row that only the second SELECT can see; a reader that
    holds the lock for the whole block never sees it."""
    import json

    es = ExperimentalistStore(store)
    await seed_thread(store, "t")
    await es.insert_run("r1", "{}", thread_id="t")
    await es.insert_cycle("r1", 1)
    await es.insert_stage_output(
        run_id="r1", cycle_id=1, stage_order=1, stage_name="hypothesize",
        summary=None, metadata={"hypotheses": [{"_id": "h1", "knob": "k"}]},
    )
    meta = json.dumps({"hypothesis_id": "h1", "verdict": "SEEN_UNCOMMITTED"})
    in_txn = asyncio.Event()
    release = asyncio.Event()
    calls = [0]
    tasks: list[asyncio.Task] = []

    async def writer() -> None:
        try:
            async with store.transaction() as db:
                await db.execute(
                    "INSERT INTO cycle_stage_outputs (run_id, cycle_id, stage_order,"
                    " stage_name, summary, metadata_json, fallback_used, emitted_at)"
                    " VALUES ('r1', 1, 2, 'reflect', NULL, ?, 0, '2026-01-01T00:00:00Z')",
                    (meta,),
                )
                in_txn.set()
                await release.wait()
                raise RuntimeError("force rollback")
        except RuntimeError:
            pass

    async def pre() -> None:
        tasks.append(asyncio.create_task(writer()))
        try:
            await asyncio.wait_for(in_txn.wait(), 0.5)
        except asyncio.TimeoutError:
            pass

    db = store.database._conn
    orig = db.execute

    def hooked(*args, **kwargs):
        calls[0] += 1
        if calls[0] == 2:
            return _HookedResult(pre, orig, args, kwargs)
        return orig(*args, **kwargs)

    monkeypatch.setattr(db, "execute", hooked)
    result = await asyncio.wait_for(es.get_hypotheses_for_run("r1"), 5)
    release.set()
    for t in tasks:
        await asyncio.wait_for(t, 5)
    assert calls[0] >= 2 and tasks, "hook never fired on the second statement"
    assert "SEEN_UNCOMMITTED" not in json.dumps(result), result


async def test_write_inside_read_is_rolled_back_and_reported(store: JobStore) -> None:
    async def go() -> None:
        async with store.read() as db:
            await _insert_sweep_run(db)

    with pytest.raises(BaseException) as ei:
        await asyncio.wait_for(go(), 2.0)
    assert type(ei.value).__name__ == "DatabaseReadWriteError", repr(ei.value)
    # the stray write is gone and the next transaction() still works
    assert await ExperimentalistStore(store).get_run("r1") is None
    async with asyncio.timeout(2):
        async with store.transaction() as db:
            await _insert_sweep_run(db)
    assert await ExperimentalistStore(store).get_run("r1") is not None


async def test_write_inside_failing_read_is_rolled_back(store: JobStore) -> None:
    async def go() -> None:
        async with store.read() as db:
            await _insert_sweep_run(db)
            raise ValueError("boom")

    with pytest.raises(ValueError):
        await asyncio.wait_for(go(), 2.0)
    async with store.transaction() as db:
        await _insert_sweep_run(db)
