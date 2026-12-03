"""_close_stores must return when a store's aiosqlite worker thread already died.

The worker dies when it finishes a query and cannot hand the result to a loop that is already closed
(a request's background watcher still running when the TestClient portal stops). aiosqlite's
close() then waits forever for a stop request nobody answers; the fixture teardown used to hang
there until pytest-timeout (tests/api/test_runs.py::test_batch_run, G2 full run 2).
"""
from __future__ import annotations

import asyncio
import threading

import pytest

from tests.api.conftest import _close_stores
from tests.helpers.state import state_env


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_close_stores_returns_when_the_worker_thread_is_already_dead(tmp_path, monkeypatch):
    state_env(monkeypatch, tmp_path)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    from topdown_agent.runtime import state_db

    state_db.get_job_store.cache_clear()
    state_db.get_thread_store.cache_clear()
    state_db.get_artifact_store.cache_clear()

    async def open_store():
        store = state_db.get_job_store()
        await store.initialize()
        return store, asyncio.get_running_loop().create_future()

    store, orphan = asyncio.run(open_store())   # the loop is closed when run() returns
    conn = store.database._conn
    conn._tx.put_nowait((orphan, lambda: 1))    # the worker cannot deliver this result and dies
    conn._thread.join(10)
    assert not conn._thread.is_alive(), "setup: the worker thread should have died"

    done = threading.Event()
    threading.Thread(target=lambda: (asyncio.run(_close_stores()), done.set()), daemon=True).start()
    try:
        assert done.wait(30), "_close_stores hung on a store whose worker thread was dead"
    finally:
        state_db.get_job_store.cache_clear()
        state_db.get_thread_store.cache_clear()
        state_db.get_artifact_store.cache_clear()
