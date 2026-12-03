"""A wake delivery logs with its thread's id, not with the run that armed it (L6 §5)."""
from __future__ import annotations

import asyncio
import importlib
import logging
from pathlib import Path

import pytest
import pytest_asyncio

from tests.agent.test_run_wake import _Client, _until
from topdown_agent.agent import run_wake


@pytest.fixture()
def lg():
    root_level = logging.getLogger().level
    module = importlib.import_module("langgraph_api.logging")
    logging.getLogger().setLevel(root_level)
    token = module.worker_config.set(None)
    yield module
    module.worker_config.reset(token)


@pytest_asyncio.fixture(autouse=True)
async def _isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    from tests.helpers.state import state_env
    from topdown_agent.agent import wake_delivery
    from topdown_agent.runtime import state_db

    state_env(monkeypatch, tmp_path)
    monkeypatch.setattr(wake_delivery, "MAX_POLL_SECONDS", 0.02)
    yield
    await run_wake.shutdown()
    await state_db.aclose_stores()
    state_db.get_job_store.cache_clear()


@pytest.mark.asyncio
async def test_the_delivery_logs_under_its_thread_only_not_the_arming_runs_context(lg) -> None:
    store = run_wake.get_job_store()
    await store.create_run(
        run_id="grp-1", thread_id="t1", panel="bottom-up", tab_id="tab-1", job_group_id="grp-1", plan={},
    )
    client = _Client()
    seen: list[dict | None] = []
    listed = client.runs.list

    async def _list(thread_id: str, limit: int = 10) -> list[dict]:
        seen.append(lg.worker_config.get())
        return await listed(thread_id, limit)

    client.runs.list = _list
    # arm() runs inside the worker's run, whose context the delivery task inherits.
    lg.set_logging_context({"run_id": "r-armer", "run_attempt": 2, "thread_id": "t-armer",
                            "assistant_id": "a", "graph_id": "topdown_agent", "request_id": "req-armer"})

    assert await run_wake.arm(asyncio.ensure_future(asyncio.sleep(0)), job_id="grp-1", thread_id="t1",
                              config=None, report=None, client=client, get_store=run_wake.get_job_store)
    await store.finish_run("grp-1", aggregate_status="COMPLETED")
    await _until(lambda: client.created)
    # Nothing of the finished run, and no run_id key: a null one would mask the id that the
    # server logs for the run this delivery creates.
    assert seen[0] == {"thread_id": "t1"}
