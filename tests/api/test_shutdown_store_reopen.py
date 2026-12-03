"""A completed task's callback must be accounted for before closing its store."""

import asyncio
import pytest
from topdown_agent.api.app import app
from topdown_agent.runtime import state_db
from tests.helpers.state import state_env


@pytest.mark.parametrize("cancel_on_timeout", [False, True])
async def test_callback_does_not_reopen_an_unregistered_store(
    tmp_path, monkeypatch, cancel_on_timeout
):
    from topdown_agent.agent import run_wake
    from topdown_agent.runtime import resource_monitor

    try:
        from topdown_agent.runtime import task_lifecycle
    except ImportError:
        from types import SimpleNamespace

        task_lifecycle = SimpleNamespace(track=lambda task: task)
    state_env(monkeypatch, tmp_path)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    monkeypatch.setenv("TOPDOWN_TOOL_DETECT", "0")
    monkeypatch.setattr(run_wake, "available", lambda: False)
    await state_db.aclose_stores()
    release = asyncio.Event()
    finished = asyncio.Event()
    tasks = []
    observed = []
    original_shutdown = resource_monitor.shutdown

    async def release_last_task():
        await original_shutdown()
        if not cancel_on_timeout:
            release.set()

    monkeypatch.setattr(resource_monitor, "shutdown", release_last_task)
    try:
        async with app.router.lifespan_context(app):
            store = state_db.get_job_store()
            await store.initialize()
            connection = store.database._conn

            async def running():
                await release.wait()

            async def final_write():
                await asyncio.sleep(0.02)
                observed.append(connection._connection is not None)
                await store.list_nodes_by_job_group("neutral-callback")
                finished.set()

            def finish_callback(_):
                tasks.append(task_lifecycle.track(asyncio.create_task(final_write())))

            parent = task_lifecycle.track(asyncio.create_task(running()))
            tasks.append(parent)
            parent.add_done_callback(finish_callback)
            await asyncio.sleep(0)
        ended_after_final_write = finished.is_set()
        await asyncio.sleep(0.05)
        await asyncio.gather(*tasks, return_exceptions=True)
        print(
            "BOUNDARY",
            {
                "lifespan_waited": ended_after_final_write,
                "connection_open_at_write": observed,
                "connection_closed": connection._connection is None,
            },
        )
        assert observed == [True], {
            "lifespan_waited": ended_after_final_write,
            "connection_open_at_write": observed,
            "store_reopened": store.database._conn is not connection,
            "unregistered_connection_alive": store.database._conn is not None
            and store.database._conn._thread.is_alive(),
        }
    finally:
        release.set()
        await asyncio.sleep(0.05)
        await asyncio.gather(*tasks, return_exceptions=True)
        await state_db.aclose_stores()
        await store.close()
