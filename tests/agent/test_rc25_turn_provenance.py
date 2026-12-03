"""Approval continuation uses the user turn saved in the checkpoint."""
import json
import os

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from tests.agent.test_permission_gating import _build_graph, _tool_call_response
from tests.helpers.request_scope import compile_test_graph
from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.agent.tools import artifact_ops
from topdown_agent.runtime.artifact_store import ArtifactStore
from topdown_agent.runtime.thread_store import ThreadStore
from topdown_agent.workspace import WorkspaceResolver


@pytest.mark.asyncio
async def test_approval_resume_in_new_worker_keeps_turn_and_new_turn_replaces_it(tmp_path, monkeypatch):
    root = tmp_path / "ws"
    root.mkdir()
    (root / "victim.txt").write_text("temporary")
    report = root / "report.html"
    report.write_text("<p>Computed report</p>")
    started = 1_800_000_000_000
    os.utime(report, ns=((started + 100) * 1_000_000,) * 2)
    store = await make_job_store(tmp_path)
    await seed_thread(store, "rc25-turn", root)
    monkeypatch.setattr(artifact_ops, "get_artifact_store", lambda: ArtifactStore(store))
    monkeypatch.setattr(artifact_ops, "_TURN_START_MS", {})
    register = _tool_call_response("create_artifact", {"path": "report.html", "title": "Computed report"})
    register.tool_calls[0]["id"] = "register"
    resolver = WorkspaceResolver(ThreadStore(store.database))
    graph = _build_graph(tmp_path, [
        _tool_call_response("file_delete", {"file_path": "victim.txt"}),
        register, AIMessage(content="done"),
    ], resolver=resolver).builder
    cfg = {"configurable": {"thread_id": "rc25-turn", "__request_start_time_ms__": started}}
    db = str(tmp_path / "checkpoints.db")
    try:
        async with AsyncSqliteSaver.from_conn_string(db) as saver:
            app = compile_test_graph(graph, checkpointer=saver)
            await app.ainvoke({"messages": [HumanMessage(content="prepare report")],
                               "approval_mode": "interactive"}, cfg)
            state = await app.aget_state(cfg)
            assert state.next == ("await_approval",)
            approval_id = state.values["pending_approval"]["approval_id"]
        # The next worker opens the same durable checkpoint with no module history.
        monkeypatch.setattr(artifact_ops, "_TURN_START_MS", {})
        resumed = {"configurable": {**cfg["configurable"], "__request_start_time_ms__": started + 200}}
        async with AsyncSqliteSaver.from_conn_string(db) as saver:
            app = compile_test_graph(graph, checkpointer=saver)
            await app.ainvoke(Command(resume={"approved": True, "approval_id": approval_id,
                                              "confirmed_params": {}}), resumed)
            state = await app.aget_state(resumed)
            result = next(json.loads(m.content) for m in state.values["messages"]
                          if isinstance(m, ToolMessage) and m.tool_call_id == "register")
            assert result["ok"], result

        # A fresh turn cannot reuse the earlier turn's time as proof for another file.
        other = root / "earlier.html"
        other.write_text("<p>Earlier turn</p>")
        os.utime(other, ns=((started + 100) * 1_000_000,) * 2)
        fresh = _build_graph(tmp_path, [
            _tool_call_response("create_artifact", {"path": "earlier.html", "title": "Earlier"}),
            AIMessage(content="done"),
        ], resolver=resolver).builder
        cfg["configurable"]["__request_start_time_ms__"] = started + 500
        async with AsyncSqliteSaver.from_conn_string(db) as saver:
            app = compile_test_graph(fresh, checkpointer=saver)
            await app.ainvoke({"messages": [HumanMessage(content="publish another report")],
                               "approval_mode": "auto"}, cfg)
            state = await app.aget_state(cfg)
            result = next(json.loads(m.content) for m in reversed(state.values["messages"])
                          if isinstance(m, ToolMessage) and m.name == "create_artifact")
            assert result["ok"] is False, result
    finally:
        await store.close()
