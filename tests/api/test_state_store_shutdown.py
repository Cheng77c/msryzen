"""Shutdown waits for real run bookkeeping before releasing its database."""
import asyncio

import pytest

from tests.helpers.state import seed_thread, state_env
from topdown_agent.api.app import app
from topdown_agent.runtime import state_db


@pytest.mark.parametrize("cancel_before_start", [False, True])
async def test_lifespan_drains_run_bookkeeping(tmp_path, monkeypatch, cancel_before_start):
    from tests.api.conftest import _FakeService
    from topdown_agent.agent import run_wake
    from topdown_agent.agent.adapter import AgentAdapter
    from topdown_agent.runtime import task_lifecycle
    from topdown_agent.runtime.graph_doc import empty_doc
    from topdown_agent.runtime.job_manager import JobManager
    from topdown_agent.runtime.lineage import LineageStore

    state_env(monkeypatch, tmp_path)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    monkeypatch.setenv("TOPDOWN_TOOL_DETECT", "0")
    monkeypatch.setattr(run_wake, "available", lambda: False)
    monkeypatch.setattr(task_lifecycle, "GRACE_SECONDS", 60.0)
    await state_db.aclose_stores()
    entered, release, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()
    tasks = []
    orig_drain = task_lifecycle.drain

    async def release_once_draining():
        # Release the paused bookkeeping write only once lifespan shutdown enters drain().
        asyncio.get_running_loop().call_soon(release.set)
        return await orig_drain()

    monkeypatch.setattr(task_lifecycle, "drain", release_once_draining)
    try:
        async with app.router.lifespan_context(app):
            store = state_db.get_job_store()
            await store.initialize()
            await seed_thread(store, "neutral-thread", tmp_path)
            connection = store.database._conn
            jm = JobManager(service=_FakeService(), workspace_root=tmp_path, store=store, lineage_store=LineageStore())
            adapter = AgentAdapter(jm, _FakeService(), tmp_path)
            raw = tmp_path / "input.raw"
            raw.write_bytes(b"raw")
            original = store.list_nodes_by_job_group if cancel_before_start else store.finish_run

            async def delayed(*args, **kwargs):
                entered.set()
                await release.wait()
                assert connection._connection is not None, "Database closed during run bookkeeping"
                result = await original(*args, **kwargs)
                finished.set()
                return result

            monkeypatch.setattr(store, "list_nodes_by_job_group" if cancel_before_start else "finish_run", delayed)
            # Include a tab so normal completion performs the real closing write.
            tab_id = "neutral-tab"
            await store.save_graph_doc("neutral-thread", {**empty_doc(), "tabs": [{
                "tab_id": tab_id, "panel": "bottom-up", "origin": "user", "title": "Neutral",
                "steps": [{"step_id": "convert", "tool": "msconvert"}], "edges": []}]})
            _, task = await adapter.submit_dag_oneshot(
                [{"step_id": "convert", "tool": "msconvert"}], [], [str(raw)], None, {},
                "neutral-key", thread_id="neutral-thread", tab_id=tab_id)
            tasks.append(task)
            if cancel_before_start:
                task.cancel()
            # Ensure bookkeeping is already in flight before shutdown begins so drain() genuinely waits on it.
            await asyncio.wait_for(entered.wait(), 30)
        assert finished.is_set(), "Lifespan returned before database bookkeeping finished"
        assert all(task.done() for task in tasks)
        assert connection._connection is None and not connection._thread.is_alive()
    finally:
        release.set()
        await asyncio.gather(*tasks, return_exceptions=True)
        await state_db.aclose_stores()


async def test_shutdown_limit_does_not_close_a_store_still_in_use(tmp_path, monkeypatch):
    from topdown_agent.agent import run_wake
    from topdown_agent.runtime import task_lifecycle

    state_env(monkeypatch, tmp_path)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    monkeypatch.setenv("TOPDOWN_TOOL_DETECT", "0")
    monkeypatch.setattr(run_wake, "available", lambda: False)
    monkeypatch.setattr(task_lifecycle, "GRACE_SECONDS", 0.0)
    monkeypatch.setattr(task_lifecycle, "CANCEL_SECONDS", 0.0)
    await state_db.aclose_stores()
    started, release, cancelled = asyncio.Event(), asyncio.Event(), asyncio.Event()
    task = None
    try:
        async with app.router.lifespan_context(app):
            store = state_db.get_job_store()
            await store.initialize()
            await seed_thread(store, "neutral-thread", tmp_path)
            connection = store.database._conn

            async def finishing():
                started.set()
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    cancelled.set()
                    await release.wait()
                assert connection._connection is not None, "Store closed while a database user remained active"
                await store.list_nodes_by_job_group("neutral")

            task = task_lifecycle.track(asyncio.create_task(finishing()))
            await asyncio.wait_for(started.wait(), 10)
        assert cancelled.is_set(), "Shutdown did not bound the wait for database users"
        assert not task.done() and connection._connection is not None
    finally:
        release.set()
        if task is not None:
            await task
        await state_db.aclose_stores()


async def test_restarted_lifespan_reopens_cached_api_stores(tmp_path, monkeypatch):
    from topdown_agent.agent import run_wake
    from topdown_agent.api.deps import clear_sweep_manager, get_sweep_manager, get_user_ops_log

    state_env(monkeypatch, tmp_path)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    monkeypatch.setenv("TOPDOWN_TOOL_DETECT", "0")
    monkeypatch.setattr(run_wake, "available", lambda: False)
    await state_db.aclose_stores()
    clear_sweep_manager(); get_user_ops_log.cache_clear()
    try:
        async with app.router.lifespan_context(app):
            manager = await get_sweep_manager()
            await get_user_ops_log().record("neutral", "first", None)
        async with app.router.lifespan_context(app):
            reopened = await get_sweep_manager()
            await seed_thread(reopened._store._js, "neutral", tmp_path)
            await reopened._store.insert_run("neutral-restart", "{}", thread_id="neutral")
            await get_user_ops_log().record("neutral", "second", None)
            connection = reopened._store._js.database._conn
        assert connection._connection is None and not connection._thread.is_alive()
    finally:
        await manager._store._js.close()
        clear_sweep_manager(); get_user_ops_log.cache_clear()
        await state_db.aclose_stores()
