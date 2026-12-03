"""run_wake with no stop involved. (Behaviour after a user stop: tests/agent/test_stop_wake_continues.py.)"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
import pytest_asyncio
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver

from topdown_agent.agent import hooks, run_wake
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.graph import build_agent_graph
from topdown_agent.agent.tools.file_ops import build_file_tools
from topdown_agent.agent.tools.knowledge import build_knowledge_tools
from topdown_agent.agent.tools.plan import build_plan_tools
from tests.helpers.state import state_env
from tests.helpers.request_scope import compile_test_graph


TID = "11111111-1111-1111-1111-111111111111"
CFG = {"configurable": {"thread_id": TID, "ui_lang": "en"}}



class _Client:
    def __init__(self) -> None:
        self.runs_on_thread: list[dict] = []
        self.metadata: dict = {}
        self.messages: list[dict] = []
        self.card = False
        self.created: list[dict] = []
        self.state_updates: list[dict] = []
        client = self

        class _Runs:
            async def list(self, thread_id: str, limit: int = 10) -> list[dict]:
                return list(client.runs_on_thread)

            async def create(self, thread_id: str, assistant_id: str, **kw: Any) -> dict:
                run = {"run_id": f"r{len(client.created)}", "status": "success",
                       "kwargs": {"input": kw["input"], "config": kw["config"]}}
                client.created.append({"thread_id": thread_id, "assistant_id": assistant_id, **kw})
                client.runs_on_thread.append(run)
                return run

        class _Threads:
            async def get(self, thread_id: str) -> dict:
                return {"metadata": client.metadata}

            async def get_state(self, thread_id: str) -> dict:
                return {"values": {"messages": client.messages}, "tasks": []}

            async def update_state(self, thread_id: str, values: dict) -> None:
                client.state_updates.append(values)
                client.messages.extend(values["messages"])

        self.runs, self.threads = _Runs(), _Threads()


class _FakeGraphModel:
    def __init__(self) -> None:
        self.seen_messages: list[list[Any]] = []

    def bind_tools(self, *args, **kwargs):
        return self

    def bind(self, **kwargs):
        return self

    async def ainvoke(self, messages, config=None, **kwargs):
        if any("Ordinary task completion review" in str(m.content) for m in messages):
            return AIMessage(content=json.dumps({
                "status": "complete", "remaining": [], "next_step": "",
                "blocker": "", "deliverables": [], "attempted": [],
                "candidate_consistent": True, "latest_only": False,
                "claimed_completed": [], "missing_from_evidence": [],
            }))
        self.seen_messages.append(messages)
        return AIMessage(content="Received held notices and user question.")


async def _until(cond, timeout: float = 2.0) -> None:
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while not cond() and loop.time() < end:
        await asyncio.sleep(0.01)


def _make_graph(tmp_path: Path):
    adapter = AgentAdapter(Mock(), Mock(), tmp_path)
    for name in (
        "build_tree_context_cached", "build_recent_user_ops_block",
        "build_canvas_summary", "build_unresolved_failures_block", "build_active_sweeps_block",
    ):
        setattr(adapter, name, AsyncMock(return_value=""))
    adapter.get_workspace_for_thread = AsyncMock(return_value=None)
    model = _FakeGraphModel()
    tools = build_file_tools(adapter) + build_plan_tools(adapter) + build_knowledge_tools(adapter)
    graph = compile_test_graph(build_agent_graph(model, tools, adapter), checkpointer=MemorySaver())
    return graph, model


@pytest_asyncio.fixture(autouse=True)
async def _isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    from topdown_agent.agent import wake_delivery
    from topdown_agent.runtime import state_db

    state_env(monkeypatch, tmp_path)
    monkeypatch.setattr(wake_delivery, "MAX_POLL_SECONDS", 0.02)
    monkeypatch.setattr(hooks, "dispatch_turn_end", lambda *a, **k: None)
    monkeypatch.setattr(hooks, "dispatch_title", lambda *a, **k: None)
    yield tmp_path
    await run_wake.shutdown()
    await state_db.aclose_stores()


@pytest.mark.asyncio
async def test_not_stopped_run_wake_behavior_is_unchanged(_isolated: Path) -> None:
    from tests.helpers.state import seed_thread
    from topdown_agent.db.bootstrap import ensure_open
    from topdown_agent.runtime import state_db

    store = state_db.get_job_store()
    await ensure_open(store.database)
    await seed_thread(store, TID)
    await store.create_run(
        run_id="grp-ok-1", thread_id=TID, panel="bottom-up", tab_id="tab-ok-1", job_group_id="grp-ok-1", plan={},
    )
    client = _Client()
    gate = asyncio.Event()
    cfg = {"configurable": {"thread_id": TID, "assistant_id": "as-1", "ui_lang": "en"}}
    assert await run_wake.arm(
        asyncio.ensure_future(gate.wait()),
        job_id="grp-ok-1", thread_id=TID, config=cfg, report=None,
        data={"output_dir": "/w/ok"}, submitted="Submitted", client=client, get_store=state_db.get_job_store,
    )
    await store.finish_run("grp-ok-1", aggregate_status="COMPLETED")
    gate.set()
    await _until(lambda: not run_wake.pending_for(TID))
    assert len(client.created) == 1
    assert client.created[0]["input"]["messages"][0]["id"] == "do-not-render-run-wake-grp-ok-1-a1-final"
