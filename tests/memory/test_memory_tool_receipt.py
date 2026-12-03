"""End-to-end tests verifying memory tool writes flow through record_memory_op to finalize receipts."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import START, StateGraph

from tests.helpers.state import make_job_store, state_env
from topdown_agent.agent import continuation, finalize, hooks, request_scope
from topdown_agent.agent.state import AgentState
from topdown_agent.agent.tools.memory import build_memory_tools
from topdown_agent.repos import agent_segments
from topdown_agent.runtime.memory import store as mem_store

_THREAD = "22222222-2222-2222-2222-222222222222"
_REQUEST = "req-tool-mem-1"


@pytest.fixture
async def tool_receipt_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolate state_dir user memory, workspace, and SQLite segment store."""
    monkeypatch.delenv("STUDIO_MEMORY_DIR", raising=False)
    state_env(monkeypatch, tmp_path)
    ws_root = tmp_path / "ws"
    ws_root.mkdir(parents=True, exist_ok=True)
    job_store = await make_job_store(tmp_path)
    monkeypatch.setattr(request_scope, "get_job_store", lambda: job_store, raising=False)
    monkeypatch.setattr(hooks, "dispatch_turn_end", lambda *_a, **_kw: None)
    monkeypatch.setattr(hooks, "dispatch_gate", AsyncMock(return_value=hooks.GateOutcome()))
    monkeypatch.setattr(continuation, "reply_check", lambda *_a, **_kw: None)
    adapter = SimpleNamespace(
        get_workspace_for_thread=AsyncMock(return_value=SimpleNamespace(root=ws_root)),
        build_active_sweeps_block=AsyncMock(return_value=""),
    )
    mem_tool = build_memory_tools(adapter)[0]
    yield mem_tool, adapter, job_store, ws_root
    await job_store.close()


def _compile_graph(database, adapter, prepare):
    builder = StateGraph(AgentState)
    builder.add_node("prepare", prepare)
    builder.add_node("compact", lambda _state: {})
    builder.add_node("finalize", finalize.make_finalize_node(adapter=adapter, bg_model=None, title_model=None))
    builder.add_edge(START, "prepare")
    builder.add_edge("prepare", "finalize")
    builder.add_edge("compact", "finalize")
    return request_scope.compile_agent_graph(builder, database=database)


def _memory_receipts(messages: list) -> list[AIMessage]:
    return [
        m for m in messages
        if isinstance(m, AIMessage)
        and isinstance(m.id, str)
        and m.id.startswith(finalize.MEMORY_RECEIPT_ID_PREFIX)
    ]


@pytest.mark.parametrize("op", ["create", "str_replace", "delete"])
@pytest.mark.parametrize("scope", ["user", "workspace"])
async def test_memory_tool_write_records_segment_op_and_attaches_receipt(tool_receipt_env, op: str, scope: str):
    mem_tool, adapter, job_store, ws_root = tool_receipt_env
    entry_name = "protocol-rule.md"
    if op in ("str_replace", "delete"):
        mem_store.create(
            scope,
            entry_name,
            "Protocol default rule",
            "Initial FDR threshold is 1%.",
            workspace_root=str(ws_root),
        )

    async def prepare(_state, config):
        seg = request_scope.segments.current(config)
        tool_cfg = {
            **config,
            "configurable": {**config["configurable"], "segment_id": seg.run_id},
        }
        payload = {"op": op, "scope": scope, "name": entry_name}
        if op == "create":
            payload.update({"description": "Protocol default rule", "body": "Keep FDR at 1%."})
        elif op == "str_replace":
            payload.update({"old": "1%", "new": "0.5%"})
        raw = await mem_tool.ainvoke(payload, tool_cfg)
        assert json.loads(raw)["ok"] is True
        return {"messages": [AIMessage(content="Updated memory.", id=f"ai-{uuid4().hex}")]}

    graph = _compile_graph(job_store.database, adapter, prepare)
    result = await graph.ainvoke(
        {"messages": [HumanMessage(content="Save this rule", id="tool-mem-1")]},
        {"configurable": {"thread_id": _THREAD, "ui_lang": "en"}, "run_id": str(uuid4())},
    )

    receipts = _memory_receipts(result["messages"])
    assert len(receipts) == 1
    assert entry_name in str(receipts[0].content)
    assert "Settings → Memory" in str(receipts[0].content)

    async with job_store.database.read() as conn:
        rows = await agent_segments.for_request(conn, _REQUEST)
    assert len(rows) == 1
    assert json.loads(rows[0]["memory_ops_json"]) == [{"op": op, "scope": scope, "name": entry_name}]


async def test_memory_tool_view_and_error_do_not_record_ops_or_receipt(tool_receipt_env):
    mem_tool, adapter, job_store, ws_root = tool_receipt_env
    mem_store.create(
        "user",
        "existing.md",
        "Existing note",
        "Keep decoys filtered.",
        workspace_root=str(ws_root),
    )

    async def prepare(_state, config):
        seg = request_scope.segments.current(config)
        tool_cfg = {
            **config,
            "configurable": {**config["configurable"], "segment_id": seg.run_id},
        }
        view_res = json.loads(await mem_tool.ainvoke({"op": "view", "scope": "user", "name": "existing.md"}, tool_cfg))
        assert view_res["ok"] is True
        err_missing_name = json.loads(await mem_tool.ainvoke({"op": "delete", "scope": "user"}, tool_cfg))
        assert err_missing_name["ok"] is False
        err_dup = json.loads(
            await mem_tool.ainvoke(
                {"op": "create", "scope": "user", "name": "existing.md", "description": "dup", "body": "dup"},
                tool_cfg,
            )
        )
        assert err_dup["ok"] is False
        return {"messages": [AIMessage(content="Checked memory.", id=f"ai-{uuid4().hex}")]}

    graph = _compile_graph(job_store.database, adapter, prepare)
    result = await graph.ainvoke(
        {"messages": [HumanMessage(content="Show my note", id="tool-mem-1")]},
        {"configurable": {"thread_id": _THREAD, "ui_lang": "en"}, "run_id": str(uuid4())},
    )

    assert _memory_receipts(result["messages"]) == []
    async with job_store.database.read() as conn:
        rows = await agent_segments.for_request(conn, _REQUEST)
    assert len(rows) == 1
    assert json.loads(rows[0]["memory_ops_json"]) == []


async def test_memory_tool_without_segment_id_falls_back_to_thread_id(tool_receipt_env):
    mem_tool, adapter, job_store, _ = tool_receipt_env

    async def prepare(_state, config):
        # Omit configurable.segment_id to exercise record_memory_op's thread_id fallback.
        tool_cfg = {"configurable": {"thread_id": config["configurable"]["thread_id"]}}
        res = json.loads(
            await mem_tool.ainvoke(
                {
                    "op": "create",
                    "scope": "workspace",
                    "name": "thread-fallback.md",
                    "description": "Thread lookup fallback",
                    "body": "Recorded using thread_id when segment_id is omitted.",
                },
                tool_cfg,
            )
        )
        assert res["ok"] is True
        return {"messages": [AIMessage(content="Saved note.", id=f"ai-{uuid4().hex}")]}

    graph = _compile_graph(job_store.database, adapter, prepare)
    result = await graph.ainvoke(
        {"messages": [HumanMessage(content="Save note", id="tool-mem-1")]},
        {"configurable": {"thread_id": _THREAD, "ui_lang": "en"}, "run_id": str(uuid4())},
    )

    assert len(_memory_receipts(result["messages"])) == 1
    async with job_store.database.read() as conn:
        rows = await agent_segments.for_request(conn, _REQUEST)
    assert len(rows) == 1
    assert json.loads(rows[0]["memory_ops_json"]) == [
        {"op": "create", "scope": "workspace", "name": "thread-fallback.md"}
    ]
