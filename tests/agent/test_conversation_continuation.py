"""Ordinary task endings, using small synthetic files and scripted models."""
from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from topdown_agent.agent import hooks, goal, run_wake
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.graph import build_agent_graph
from topdown_agent.agent.tools.file_ops import build_file_tools
from topdown_agent.agent.tools.plan import build_plan_tools
from topdown_agent.agent.tools.knowledge import build_knowledge_tools
from tests.helpers.state import state_env
from tests.helpers.request_scope import compile_test_graph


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
    return build


async def test_loaded_script_capability_survives_a_summary_without_its_tool_result(
        setup_graph, tmp_path, monkeypatch):
    from topdown_agent.agent.prompts import build_prompt_messages
    from topdown_agent.runtime import skills
    monkeypatch.setattr(skills, "_DEFAULT_DIR", tmp_path / "skills")
    skills.reset_cache_for_tests()
    skill = tmp_path / "skills" / "table-helper"
    (skill / "scripts").mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: table-helper\ndescription: Transform small text tables.\n---\nRun the supplied helper for the table transformation.\n")
    script = skill / "scripts" / "transform.py"
    script.write_text("print('transformed')\n")
    graph, _ = setup_graph([call("load_skill", {"name": "table-helper"}, "load"), AIMessage(content="Loaded.")],
                           decision("complete", remaining=[], next_step=""))
    result = await graph.ainvoke(state(messages=[HumanMessage(content="Load the table helper.", id="request")]), CFG)
    capabilities = result.get("loaded_capabilities") or {}
    assert capabilities.get("table-helper", {}).get("loaded") is True, "loaded executable capability was not checkpointed"
    assert str(script) in capabilities["table-helper"]["scripts"]
    compressed = {**result, "context": {"running_summary": {"summary": "A helper was read."}}}
    prompts = build_prompt_messages(compressed, [HumanMessage(content="Continue the task.")], workspace_root=str(tmp_path))
    text = "\n".join(str(m.content) for m in prompts)
    assert str(script) in text and "executable" in text.lower()


def decision(status="continue", **kw):
    return {"status": status, "remaining": ["write the requested summary"],
            "next_step": "write the summary using the available file tool", "blocker": "",
            "new_information": False, "remaining_inputs": [], **kw}


def state(**kw):
    return {"messages": [HumanMessage(content="Inspect this folder and write a summary to `analysis/result.txt`.", id="request")],
            "approval_mode": "auto", **kw}


CFG = {"configurable": {"thread_id": "ordinary", "ui_lang": "en"}, "recursion_limit": 100}


@pytest.mark.parametrize("status,blocker", [("blocked", "The source value must be supplied by the user."),
                                            ("needs_user", "A paid service needs the user's decision.")])
async def test_real_user_decision_ends_without_continuing(setup_graph, status, blocker):
    # A blocker stands on a failed receipt of this turn (DEC-355); here the source read fails.
    first = (call("read_file", {"file_path": "missing/source.txt"}, "inspect") if status == "blocked"
             else call("list_directory", {}, "inspect"))
    graph, model = setup_graph([first, AIMessage(content=blocker)],
                              decision(status, blocker=blocker, attempted=["inspected the folder"]))
    result = await graph.ainvoke(state(), CFG)
    assert len(model.calls) == 2
    assert result["messages"][-1].content == blocker


async def test_background_obligation_waits_for_the_existing_wake(setup_graph):
    from tests.helpers import request_scope as test_request_scope
    from topdown_agent.runtime import run_table

    graph, model = setup_graph(
        [call("list_directory", {}, "inspect"), AIMessage(content="Waiting for the running job.")], decision(),
    )
    original_ainvoke = model.ainvoke
    inserted = False

    async def ainvoke_with_run(messages, config=None, **kwargs):
        nonlocal inserted
        if not inserted:
            inserted = True
            db = test_request_scope.database_for(graph.checkpointer)
            async with db.write() as tx:
                await run_table.insert_run(
                    tx, run_id="run-bg-conv", thread_id=CFG["configurable"]["thread_id"],
                    kind="conversion", state="RUNNING", request_id="req-request",
                )
        return await original_ainvoke(messages, config=config, **kwargs)

    model.ainvoke = ainvoke_with_run
    result = await graph.ainvoke(state(), CFG)
    assert len(model.calls) == 2
    assert result["messages"][-1].content == "Waiting for the running job."


async def test_goal_mode_keeps_its_existing_ending(setup_graph, monkeypatch):
    monkeypatch.setattr(goal, "load", lambda tid: {"status": "paused"})
    graph, model = setup_graph([call("list_directory", {}, "inspect"), AIMessage(content="Paused.")], decision())
    await graph.ainvoke(state(), CFG)
    assert len(model.calls) == 2 and model.reviews == 0


async def test_a_response_body_error_never_executes_its_partial_tool_call(setup_graph, tmp_path, monkeypatch):
    monkeypatch.setenv("STUDIO_CHAT_MODEL_RETRY_BASE_SECONDS", "0")
    bad = call("write_file", {"file_path": "analysis/result.txt", "text": "discarded\n", "append": True}, "partial")
    bad.additional_kwargs["error"] = {"type": "server_error", "code": 503}
    graph, _ = setup_graph([bad, call("write_file", {"file_path": "analysis/result.txt", "text": "verified\n", "append": True}, "write"),
                           AIMessage(content="The summary is ready.")], decision("complete", remaining=[], next_step="", deliverables=["analysis/result.txt"]))
    result = await graph.ainvoke(state(), CFG)
    assert (tmp_path / "analysis/result.txt").read_text() == "verified\n"
    assert sum(m.type == "tool" and m.name == "write_file" for m in result["messages"]) == 1


