"""ThreadStore: per-thread workspace and data directory persistence."""
from __future__ import annotations

from pathlib import Path

import pytest
import pytest_asyncio

from tests._links import symlink_or_skip
from tests.helpers.state import make_job_store, make_thread_store, seed_thread
from topdown_agent.runtime.thread_store import (
    ThreadRecord,
    ThreadStore,
)


@pytest_asyncio.fixture
async def store(tmp_path: Path) -> ThreadStore:  # type: ignore[misc]
    s = await make_thread_store(tmp_path)
    yield s
    await s.close()


# ── Workspace ──────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_set_and_get_workspace(store: ThreadStore, tmp_path: Path) -> None:
    ws = tmp_path / "project-a"
    ws.mkdir()
    rec = await store.set_workspace("t1", str(ws))
    assert rec.thread_id == "t1"
    assert rec.workspace_root == str(ws.resolve())
    assert rec.created_at

    fetched = await store.get_thread("t1")
    assert fetched == rec


@pytest.mark.asyncio
async def test_get_thread_returns_none_for_unknown(store: ThreadStore) -> None:
    assert await store.get_thread("nope") is None


@pytest.mark.asyncio
async def test_set_workspace_twice_updates_value(
    store: ThreadStore, tmp_path: Path,
) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    await store.set_workspace("t1", str(first))
    rec = await store.set_workspace("t1", str(second))
    assert rec.workspace_root == str(second.resolve())
    again = await store.get_thread("t1")
    assert again is not None
    assert again.workspace_root == str(second.resolve())


@pytest.mark.asyncio
async def test_set_workspace_resolves_realpath(
    store: ThreadStore, tmp_path: Path,
) -> None:
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    symlink_or_skip(link, real)

    rec = await store.set_workspace("t1", str(link))
    assert rec.workspace_root == str(real.resolve())


# ── Data directories (L9 §3.2) ──────────────────────────────────────────────

@pytest.mark.asyncio
async def test_add_and_list_data_roots(store: ThreadStore, tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    await store.set_workspace("t1", str(ws))
    d1, d2 = str(tmp_path / "outside-b"), str(tmp_path / "outside-a")

    assert await store.add_data_roots("t1", [d1, d2]) == sorted([d1, d2])
    assert await store.data_roots("t1") == sorted([d1, d2])


@pytest.mark.asyncio
async def test_add_data_root_idempotent(store: ThreadStore, tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    await store.set_workspace("t1", str(ws))
    d = str(tmp_path / "data")
    await store.add_data_roots("t1", [d])
    await store.add_data_roots("t1", [d])  # no-op, not an error
    assert await store.data_roots("t1") == [d]


@pytest.mark.asyncio
async def test_add_data_root_requires_workspace(
    store: ThreadStore, tmp_path: Path,
) -> None:
    from topdown_agent.workspace import WorkspaceNotSelectedError

    with pytest.raises(WorkspaceNotSelectedError):
        await store.add_data_roots("no-such-thread", [str(tmp_path)])


@pytest.mark.asyncio
async def test_data_roots_belong_to_the_workspace(
    store: ThreadStore, tmp_path: Path,
) -> None:
    """Data directories are registered per workspace: threads of one project share them."""
    wsa = tmp_path / "a"
    wsb = tmp_path / "b"
    wsa.mkdir()
    wsb.mkdir()
    await store.set_workspace("t-a", str(wsa))
    await store.set_workspace("t-a2", str(wsa))
    await store.set_workspace("t-b", str(wsb))

    d = str(tmp_path / "shared")
    await store.add_data_roots("t-a", [d])

    assert await store.data_roots("t-a") == [d]
    assert await store.data_roots("t-a2") == [d]
    assert await store.data_roots("t-b") == []


@pytest.mark.asyncio
async def test_data_roots_empty_for_unknown_thread(
    store: ThreadStore,
) -> None:
    assert await store.data_roots("nobody") == []


# ── Schema idempotency ──────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_initialize_idempotent(tmp_path: Path) -> None:
    s1 = await make_thread_store(tmp_path)
    await s1.close()

    s2 = await make_thread_store(tmp_path)
    await s2.close()  # should not raise


# ── D142: one shared connection, concurrent callers ────────────────────────

@pytest.mark.asyncio
async def test_thread_and_job_writes_share_one_connection_and_interleave(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The thread store and the job store write through one Database (L8 §9.2): a
    set_workspace() issued while a get_thread() read and a job write are in flight waits
    for its turn instead of failing on a second connection's lock."""
    import asyncio

    import aiosqlite.cursor

    orig_fetchone = aiosqlite.cursor.Cursor.fetchone

    async def yielding_fetchone(self):  # what a busy event loop does anyway
        await asyncio.sleep(0.05)
        return await orig_fetchone(self)

    monkeypatch.setattr(aiosqlite.cursor.Cursor, "fetchone", yielding_fetchone)

    js = await make_job_store(tmp_path)
    ts = await make_thread_store(tmp_path)
    try:
        assert js.database is ts.database
        await seed_thread(ts, "seed", tmp_path)
        reader = asyncio.create_task(ts.get_thread("seed"))
        lineage = asyncio.create_task(
            js.ensure_lineage_root("r1", str(tmp_path / "x.raw"), thread_id="seed"))
        await asyncio.sleep(0)
        writer = asyncio.create_task(ts.set_workspace("t-new", str(tmp_path)))
        assert (await reader) is not None
        await asyncio.wait_for(asyncio.gather(lineage, writer), timeout=5)
        assert await ts.get_thread("t-new") is not None
        assert await js.get_root_input_path("r1") == str(tmp_path / "x.raw")
    finally:
        await js.close()
        await ts.close()


@pytest.mark.asyncio
async def test_failed_write_is_rolled_back(tmp_path: Path) -> None:
    """A write that fails must not keep its transaction — and the shared write lock —
    after the call returns: the next write, through the other store, goes through at once."""
    import time

    from topdown_agent.workspace import WorkspaceNotSelectedError

    js = await make_job_store(tmp_path)
    ts = await make_thread_store(tmp_path)
    try:
        with pytest.raises(WorkspaceNotSelectedError):
            await ts.set_panel_type("no-row", "bottom-up")
        await seed_thread(ts, "t1", tmp_path)
        t0 = time.monotonic()
        await js.ensure_lineage_root("r1", str(tmp_path / "x.raw"), thread_id="t1")
        assert time.monotonic() - t0 < 0.5
        sql = "SELECT COUNT(*) FROM threads WHERE thread_id = 'no-row'"
        async with js.read() as db, db.execute(sql) as cur:
            assert (await cur.fetchone())[0] == 0
    finally:
        await js.close()
        await ts.close()


@pytest.mark.asyncio
async def test_register_demo_workspace_sets_thread_and_demo_in_one_tx(
    store: ThreadStore, tmp_path: Path,
) -> None:
    ws = tmp_path / "demo-ws"
    ws.mkdir()
    rec = await store.register_demo_workspace("t-demo", str(ws))
    assert rec.thread_id == "t-demo"
    assert rec.workspace_root == str(ws.resolve())
    assert await store.get_thread("t-demo") == rec
    assert await store.is_demo("t-demo") is True


@pytest.mark.asyncio
async def test_register_demo_workspace_rolls_back_thread_on_demo_failure(
    store: ThreadStore, tmp_path: Path,
) -> None:
    ws = tmp_path / "demo-fail"
    ws.mkdir()
    await store.initialize()
    async with store.database.write() as tx:
        await tx.execute(
            "CREATE TRIGGER fail_demo_insert BEFORE INSERT ON demo_sessions "
            "BEGIN SELECT RAISE(ABORT, 'synthetic demo failure'); END;"
        )
    with pytest.raises(Exception, match="synthetic demo failure"):
        await store.register_demo_workspace("t-demo-fail", str(ws))
    assert await store.get_thread("t-demo-fail") is None
    assert await store.is_demo("t-demo-fail") is False


@pytest.mark.asyncio
async def test_concurrent_claim_demo_workspace_serializes_same_thread_and_cleans_lock(
    store: ThreadStore, tmp_path: Path,
) -> None:
    import asyncio

    dest = tmp_path / "demo-concurrent"
    active_validates = 0
    cleanups = 0

    async def validate(existing, _workspaces, _projects) -> bool:
        nonlocal active_validates
        active_validates += 1
        assert active_validates == 1
        try:
            await asyncio.sleep(0)
            if existing is None:
                dest.mkdir()
                return True
            return dest.is_dir()
        finally:
            active_validates -= 1

    async def cleanup() -> None:
        nonlocal cleanups
        cleanups += 1

    r1, r2 = await asyncio.gather(
        store.claim_demo_workspace("t-conc", str(dest), validate, mark_demo=True, cleanup=cleanup),
        store.claim_demo_workspace("t-conc", str(dest), validate, mark_demo=True, cleanup=cleanup),
    )
    assert r1 is not None and r2 is not None
    assert (r1.thread_id, r1.workspace_root, r1.panel_type) == (
        r2.thread_id, r2.workspace_root, r2.panel_type,
    )
    assert cleanups == 0
    assert store._claim_locks == {}


@pytest.mark.asyncio
async def test_claim_demo_workspace_cancellation_while_waiting_releases_guard(
    store: ThreadStore, tmp_path: Path,
) -> None:
    import asyncio

    entered = asyncio.Event()
    release = asyncio.Event()
    dest = tmp_path / "demo-cancel"

    async def first_validate(_existing, _workspaces, _projects) -> bool:
        entered.set()
        await release.wait()
        dest.mkdir()
        return True

    async def second_validate(_existing, _workspaces, _projects) -> bool:
        return True

    t1 = asyncio.create_task(store.claim_demo_workspace("t-can", str(dest), first_validate, mark_demo=True))
    await entered.wait()
    t2 = asyncio.create_task(store.claim_demo_workspace("t-can", str(dest), second_validate, mark_demo=True))
    await asyncio.sleep(0)
    t2.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t2
    release.set()
    rec = await t1
    assert rec is not None and rec.thread_id == "t-can"
    assert store._claim_locks == {}
