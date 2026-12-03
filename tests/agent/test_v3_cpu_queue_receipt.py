"""A run that waits for CPU says so: in the receipt and in the 30-minute progress notice."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio

from topdown_agent.agent import run_wake
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import build_agent_tools
from topdown_agent.runtime import resource_gate
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from tests.helpers.state import make_job_store

CFG = {"configurable": {"thread_id": "t-q"}}


class _FakeService:
    def list_tools(self) -> list[str]:
        return []

    def locate(self, spec: Any) -> tuple[str, str | None]:
        return "/bin/true", None


@pytest_asyncio.fixture
async def adapter(tmp_path: Path) -> AgentAdapter:  # type: ignore[misc]
    store = await make_job_store(tmp_path)
    jm = JobManager(service=_FakeService(), workspace_root=tmp_path,
                    store=store, lineage_store=LineageStore())
    yield AgentAdapter(jm, _FakeService(), tmp_path)
    await store.close()


async def _call(adapter: AgentAdapter, name: str, **args: Any) -> dict:
    tool = next(t for t in build_agent_tools(adapter) if t.name == name)
    return json.loads(await tool.ainvoke(args, CFG))


async def _queued_gate(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any]:
    """A gate held by another job group, with a step of ``grp-1`` waiting behind it."""
    gate = resource_gate.ResourceGate(cpus=8, poll_seconds=0.002)
    monkeypatch.setattr(resource_gate, "GATE", gate)
    held = await gate.acquire(8, label="grp-other/search")
    waiter = asyncio.create_task(gate.acquire(1, label="grp-1/rescore"))
    # one share is left now, so make the waiter actually wait: fill it
    await asyncio.sleep(0.02)
    if waiter.done():
        waiter.result()
        waiter = asyncio.create_task(gate.acquire(1, label="grp-1/rescore"))
        await asyncio.sleep(0.02)
    return held, waiter


async def _start(adapter: AgentAdapter, monkeypatch: pytest.MonkeyPatch) -> dict:
    env = await _call(adapter, "edit_workflow", ops=[
        {"op": "add_step", "step_id": "convert", "tool": "msconvert"},
        {"op": "add_step", "step_id": "deconv", "tool": "topfd"},
        {"op": "connect", "from": "convert", "to": "deconv"},
    ])
    assert env["ok"] is True, env
    never = asyncio.Event()

    async def _submit(**kwargs: Any):
        from tests.helpers.state import seed_thread
        store = adapter._jm._store
        await seed_thread(store, kwargs["thread_id"], adapter._workspace_root)
        await store.create_run(
            run_id="r-v3-q", thread_id=kwargs["thread_id"], panel=kwargs.get("panel") or "top-down",
            tab_id=kwargs.get("tab_id"), job_group_id="grp-1", plan={},
        )
        await store.transition_run(run_id="r-v3-q", to="RUNNING")
        return ({"job_group_id": "grp-1", "node_id": "nd-1", "root_id": "rt-1"},
                asyncio.create_task(never.wait()))

    monkeypatch.setattr(adapter, "submit_dag_oneshot", _submit)
    monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "0.05")
    out = await _call(adapter, "run_workflow", action="start", tab_id=env["data"]["tab_id"],
                      datasets=["/data/a.raw", "/data/db.fasta"])
    never.set()
    return out


@pytest.mark.asyncio
async def test_the_receipt_says_the_run_waits_for_cpu_and_who_holds_it(
    adapter: AgentAdapter, monkeypatch: pytest.MonkeyPatch,
) -> None:
    held, waiter = await _queued_gate(monkeypatch)
    env = await _start(adapter, monkeypatch)
    waiter.cancel()
    assert env["ok"] is True and env["status"] == "background", env
    msg = env["message"]
    assert "Queued for CPU" in msg and "job group grp-other (step search)" in msg, msg
    assert "waited " in msg and "not a failure" in msg
    assert "t-q" not in msg                      # the conversation's id is never named


@pytest.mark.asyncio
async def test_the_receipt_is_silent_when_nothing_waits(
    adapter: AgentAdapter, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(resource_gate, "GATE", resource_gate.ResourceGate(cpus=8))
    env = await _start(adapter, monkeypatch)
    assert "Queued for CPU" not in env["message"], env["message"]


@pytest.mark.asyncio
async def test_the_progress_notice_carries_the_queue_note(
    adapter: AgentAdapter, monkeypatch: pytest.MonkeyPatch,
) -> None:
    held, waiter = await _queued_gate(monkeypatch)
    seen: dict[str, Any] = {}

    async def _arm(task, **kw):
        seen.update(kw)
        return True

    monkeypatch.setattr(run_wake, "available", lambda: True)
    monkeypatch.setattr(run_wake, "arm", _arm)
    monkeypatch.setattr(run_wake, "progress_snapshot",
                        lambda nodes, waited, now=None: {"steps_total": 2, "elapsed_minutes": 30})
    await _start(adapter, monkeypatch)
    snap = await seen["progress"](1800.0)
    waiter.cancel()
    assert snap["steps_total"] == 2
    assert "Queued for CPU" in snap["queued_for_cpu"] and "grp-other" in snap["queued_for_cpu"]
