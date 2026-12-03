from __future__ import annotations

import asyncio

import pytest

from tests.agent.test_run_workflow import TID, _run, _tab
from tests.agent.test_run_workflow import adapter as adapter
from tests.helpers.state import seed_thread
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.runtime import dag_runner, run_table, task_lifecycle


@pytest.mark.asyncio
async def test_wait_reports_backend_shutdown_as_interrupted(
    adapter: AgentAdapter, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = adapter._jm._store
    workspace = await seed_thread(store, TID)
    raw = workspace / "input.raw"
    raw.write_text("test input", encoding="utf-8")
    tab_id = await _tab(adapter)
    started = asyncio.get_running_loop().create_future()

    async def hold_workflow(*args, job_group_id: str, **kwargs) -> None:
        started.set_result(job_group_id)
        await asyncio.Future()

    async def stop_backend() -> str:
        job_group_id = await started
        task_lifecycle.begin_shutdown()
        await adapter._jm.interrupt_owned(run_table.BACKEND_SHUTDOWN)
        assert await task_lifecycle.drain()
        return job_group_id

    monkeypatch.setattr(dag_runner, "submit_workflow", hold_workflow)
    monkeypatch.setattr(task_lifecycle, "GRACE_SECONDS", 0)
    receipt, job_group_id = await asyncio.wait_for(asyncio.gather(
        _run(adapter, action="start", tab_id=tab_id, datasets=[str(raw)], wait=True),
        stop_backend(),
    ), timeout=10)

    run = await store.get_run(job_group_id=job_group_id)
    assert (run["state"], run["error_code"]) == ("INTERRUPTED", "BACKEND_SHUTDOWN"), run
    assert (receipt["kind"], receipt["status"], receipt["ok"]) == ("run_result", "INTERRUPTED", False), receipt
    assert receipt["data"]["status"] == "INTERRUPTED", receipt
    message = receipt["message"].lower()
    assert "backend shutdown" in message and "restart" in message, receipt
    assert "resubmit" in message and "run_workflow" in message, receipt
