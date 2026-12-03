"""Ordinary task endings, using small synthetic files and scripted models."""
from __future__ import annotations

import json
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from tests.helpers.request_scope import compile_test_graph
from tests.helpers.state import state_env
from topdown_agent.agent import hooks, run_wake
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.graph import build_agent_graph
from topdown_agent.agent.tools.file_ops import build_file_tools
from topdown_agent.agent.tools.knowledge import build_knowledge_tools
from topdown_agent.agent.tools.plan import build_plan_tools


class ScriptedModel:
    def __init__(self, replies, review):
        self.replies = iter(replies)
        self.review = review
        self.calls = []
        self.reviews = 0

    def bind_tools(self, *args, **kwargs):
        return self

    def bind(self, **kwargs):
        return self

    async def ainvoke(self, messages, config=None, **kwargs):
        if any("Ordinary task completion review" in str(m.content) for m in messages):
            self.reviews += 1
            value = self.review() if callable(self.review) else self.review
            return AIMessage(content=json.dumps(value))
        self.calls.append(messages)
        reply = next(self.replies, AIMessage(content="The requested task remains unfinished."))
        if isinstance(reply, BaseException):
            raise reply
        return reply


def call(name, args, ident):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": ident}])


@pytest.fixture
async def setup_graph(tmp_path, monkeypatch, file_workspace):
    state_env(monkeypatch, tmp_path)
    monkeypatch.setattr(hooks, "dispatch_turn_end", lambda *a, **k: None)
    monkeypatch.setattr(run_wake, "pending_for", lambda tid: False)
    adapter = AgentAdapter(Mock(), Mock(), tmp_path)
    await file_workspace(adapter, CFG["configurable"]["thread_id"])
    for name in ("build_tree_context_cached", "build_recent_user_ops_block",
                 "build_canvas_summary", "build_unresolved_failures_block", "build_active_sweeps_block"):
        setattr(adapter, name, AsyncMock(return_value=""))
    adapter.get_workspace_for_thread = AsyncMock(return_value=None)

    def build(replies, review):
        model = ScriptedModel(replies, review)
        tools = build_file_tools(adapter) + build_plan_tools(adapter) + build_knowledge_tools(adapter)
        compiled = compile_test_graph(
            build_agent_graph(model, tools, adapter),
            checkpointer=MemorySaver(),
        )
        return compiled, model
    build.adapter = adapter
    return build


def decision(status="continue", **kw):
    return {"status": status, "remaining": ["write the requested summary"],
            "next_step": "write the summary using the available file tool", "blocker": "",
            "new_information": False, "remaining_inputs": [], **kw}


def state(**kw):
    return {"messages": [HumanMessage(content="Inspect this folder and write a summary to `analysis/result.txt`.", id="request")],
            "approval_mode": "auto", **kw}


CFG = {"configurable": {"thread_id": "ordinary", "ui_lang": "en"}, "recursion_limit": 100}


async def test_move_completion_does_not_recreate_source(setup_graph, tmp_path):
    (tmp_path / "analysis").mkdir()
    (tmp_path / "analysis/source.txt").write_text("original\n")
    graph, model = setup_graph([
        call("move_file", {"source_path": "analysis/source.txt", "destination_path": "analysis/result.txt"}, "move"),
        AIMessage(content="Moved the requested file."),
    ], decision("complete", remaining=[], next_step="", deliverables=["analysis/result.txt"]))
    result = await graph.ainvoke(state(messages=[HumanMessage(content="Move `analysis/source.txt` to `analysis/result.txt`.", id="move-request")]), CFG)
    assert (tmp_path / "analysis/result.txt").read_text() == "original\n"
    assert not (tmp_path / "analysis/source.txt").exists()
    assert result["messages"][-1].content == "Moved the requested file."
    assert len(model.calls) == 2, "successful move was reopened to create the old input path"

async def test_repeated_identical_reads_are_not_execution_progress(setup_graph, tmp_path, monkeypatch):
    monkeypatch.setenv("STUDIO_CHAT_CONTINUATION_MAX_RESUMES", "3")
    (tmp_path / "analysis").mkdir()
    (tmp_path / "analysis/input.txt").write_text("unchanged\n")
    replies = []
    for index in range(4):
        replies.extend([call("read_file", {"file_path": "analysis/input.txt"}, f"read-{index}"), AIMessage(content="The summary still remains.")])
    graph, model = setup_graph(replies, decision())
    await graph.ainvoke(state(), CFG)
    assert len(model.calls) <= 4, "identical reads bypassed the independent no-progress stop"

async def test_model_setup_error_remains_a_user_visible_error(setup_graph, monkeypatch, tmp_path):
    from tests.models.conftest import ANTHROPIC_RECORD, record_dict
    from topdown_agent.models import factory
    from topdown_agent.models.config import ModelRecord, ModelsConfig

    state_dir = tmp_path / "missing-secret-state"
    rec = ModelRecord.model_validate(record_dict(ANTHROPIC_RECORD))
    factory.activate(ModelsConfig.model_construct(version=1, models={"main": rec}),
                     state_dir=state_dir, env_getter=lambda _n: None)
    try:
        tools = (
            build_file_tools(setup_graph.adapter)
            + build_plan_tools(setup_graph.adapter)
            + build_knowledge_tools(setup_graph.adapter)
        )
        graph = compile_test_graph(build_agent_graph(None, tools, setup_graph.adapter), checkpointer=MemorySaver())
        result = await graph.ainvoke(state(), CFG)
        assert result["messages"][-1].response_metadata.get("llm_error") == "SecretError"
    finally:
        factory.activate(None, state_dir=state_dir, env_getter=lambda _n: None)

async def test_read_argument_correction_in_one_retry(setup_graph, tmp_path):
    (tmp_path / "analysis").mkdir()
    (tmp_path / "analysis/input.txt").write_text("ok\n")
    graph, _ = setup_graph([
        call("read_file", {"file_path": "analysis/input.txt", "encoding": "utf-8"}, "bad-args"),
        call("read_file", {"file_path": "analysis/input.txt"}, "corrected-args"),
        AIMessage(content="Read the file."),
    ], decision("complete", remaining=[], next_step="", deliverables=[]))
    result = await graph.ainvoke(state(messages=[HumanMessage(content="Read `analysis/input.txt`.", id="read-request")]), CFG)
    results = [m for m in result["messages"] if m.type == "tool"]
    print("ARGUMENTS", [m.content for m in results])
    assert len(results) == 2
    assert "INVALID_ARGUMENT" in results[0].content and "encoding" in results[0].content
    assert "ok" in results[1].content


async def test_normal_error_json_in_content_is_preserved():
    from topdown_agent.agent.graph import _llm_ainvoke_with_retry
    normal = AIMessage(content='{"error":{"code":429,"message":"example only"}}')
    fake = Mock(ainvoke=AsyncMock(return_value=normal))
    assert await _llm_ainvoke_with_retry(fake, [], {}) is normal
    assert fake.ainvoke.await_count == 1
