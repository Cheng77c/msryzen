"""Ordinary chat (no goal): the reply is delivered as written, with no completion review and
no resume. Two checks that call no model may send a reply back, each once per request."""
from __future__ import annotations

from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from tests.helpers.request_scope import compile_test_graph
from tests.helpers.state import state_env
from topdown_agent.agent import continuation, hooks, run_wake
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.graph import build_agent_graph
from topdown_agent.agent.tools.file_ops import build_file_tools
from topdown_agent.agent.tools.plan import build_plan_tools


class ScriptedModel:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.calls: list[list] = []

    def bind_tools(self, *args, **kwargs):
        return self

    def bind(self, **kwargs):
        return self

    async def ainvoke(self, messages, config=None, **kwargs):
        self.calls.append(messages)
        return next(self.replies, AIMessage(content="(no further scripted reply)"))


def call(name, args, ident):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": ident}])


CFG = {"configurable": {"thread_id": "ordinary", "ui_lang": "en"}, "recursion_limit": 60}


def state(text="Write a short summary to analysis/result.txt.", **kw):
    return {"messages": [HumanMessage(content=text, id="request")],
            "approval_mode": "auto", **kw}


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

    def build(replies):
        model = ScriptedModel(replies)
        tools = build_file_tools(adapter) + build_plan_tools(adapter)
        return compile_test_graph(build_agent_graph(model, tools, adapter), checkpointer=MemorySaver()), model
    return build


def visible(result):
    return [m for m in result["messages"]
            if isinstance(m, AIMessage) and not str(m.id or "").startswith("do-not-render-")]


async def test_reply_is_delivered_as_written_with_one_model_call(setup_graph):
    reply = "Here is the answer: 42."
    graph, model = setup_graph([AIMessage(content=reply)])
    result = await graph.ainvoke(state("What is six times seven?"), CFG)
    assert len(model.calls) == 1, "an ordinary reply called the model again (review or resume)"
    assert result["messages"][-1].content == reply
    assert not any(str(m.id or "").startswith("do-not-render-task-") for m in result["messages"])


async def test_an_unfinished_task_is_not_resumed(setup_graph, tmp_path):
    # Before: the completion review found the requested file missing and resumed the turn.
    reply = "I looked at the folder. The summary has not been written."
    graph, model = setup_graph([call("list_directory", {}, "ls"), AIMessage(content=reply)])
    result = await graph.ainvoke(state(), CFG)
    assert len(model.calls) == 2
    assert result["messages"][-1].content == reply
    assert not (tmp_path / "analysis/result.txt").exists()


async def test_unkept_promise_is_continued_once(setup_graph):
    promise = "I checked the inputs. I'll now write the summary to the report."
    graph, model = setup_graph([AIMessage(content=promise), AIMessage(content=promise)])
    result = await graph.ainvoke(state("Summarize the inputs."), CFG)
    assert len(model.calls) == 2, "the promise check must run exactly once per request"
    assert sum(1 for m in result["messages"] if continuation.is_notice(m)) == 1
    assert result["messages"][-1].content == promise


async def test_checks_restart_with_a_new_user_request(setup_graph):
    promise = "Next, I will run the comparison."
    graph, model = setup_graph([AIMessage(content=promise), AIMessage(content=promise),
                                AIMessage(content=promise), AIMessage(content=promise)])
    await graph.ainvoke(state("Compare them."), CFG)
    await graph.ainvoke({"messages": [HumanMessage(content="Go on.", id="second")]}, CFG)
    assert len(model.calls) == 4


async def test_no_check_while_approval_is_pending(setup_graph):
    promise = "I'll now run the search."
    graph, model = setup_graph([AIMessage(content=promise)])
    await graph.ainvoke(state("Run the search.", pending_approval={"id": "a1", "tool_calls": []}), CFG)
    assert len(model.calls) == 1


async def test_no_check_and_no_rewrite_while_background_work_is_pending(setup_graph):
    from tests.helpers import request_scope as test_request_scope
    from topdown_agent.runtime import run_table

    reply = "I checked the folder. I'll now run TopPIC on it."
    graph, model = setup_graph([AIMessage(content=reply)])
    original_ainvoke = model.ainvoke

    async def ainvoke_with_run(messages, config=None, **kwargs):
        db = test_request_scope.database_for(graph.checkpointer)
        async with db.write() as tx:
            await run_table.insert_run(
                tx, run_id="run-bg-as", thread_id=CFG["configurable"]["thread_id"],
                kind="autosearch", state="RUNNING", request_id="req-request",
            )
        return await original_ainvoke(messages, config=config, **kwargs)

    model.ainvoke = ainvoke_with_run
    result = await graph.ainvoke(state("Run the search."), CFG)
    assert len(model.calls) == 1
    assert result["messages"][-1].content == reply, "the waiting reply was replaced"
    assert not any(continuation.is_notice(m) for m in result["messages"])
    assert "reason_code" not in (result["messages"][-1].response_metadata or {})


async def test_no_check_and_no_rewrite_while_jobs_in_flight(setup_graph):
    from tests.helpers import request_scope as test_request_scope
    from topdown_agent.runtime import run_table

    reply = "The workflow is running. I'll report the results when it finishes."
    graph, model = setup_graph([AIMessage(content=reply)])
    original_ainvoke = model.ainvoke

    async def ainvoke_with_job(messages, config=None, **kwargs):
        db = test_request_scope.database_for(graph.checkpointer)
        async with db.write() as tx:
            await run_table.insert_run(
                tx, run_id="run-bg", job_group_id="grp-bg",
                thread_id=CFG["configurable"]["thread_id"],
                panel="bottom-up", tab_id="tab-bg", plan={}, request_id="req-request",
            )
        return await original_ainvoke(messages, config=config, **kwargs)

    model.ainvoke = ainvoke_with_job
    result = await graph.ainvoke(state("Run the workflow."), CFG)
    assert len(model.calls) == 1
    assert result["messages"][-1].content == reply, "the waiting reply was replaced"
    assert "reason_code" not in (result["messages"][-1].response_metadata or {})


async def test_a_wake_turn_reports_and_stops(setup_graph):
    reply = "The run finished; results are in results/table.tsv which I'll now summarize."
    graph, model = setup_graph([AIMessage(content=reply)])
    wake = HumanMessage(content="[Automatic notice, not written by the user] A run ended.",
                        id=f"{run_wake.NOTICE_ID_PREFIX}x")
    await graph.ainvoke(state("Run it.", messages=[HumanMessage(content="Run it.", id="request"),
                                                   AIMessage(content="Started."), wake]), CFG)
    assert len(model.calls) == 1


@pytest.mark.parametrize("text,expected", [
    ("I checked the folder. I'll now run TopPIC on it.", True),
    ("Inputs are ready. Next, I will build the workflow:", True),
    ("数据已检查完毕。接下来我将运行搜索。", True),
    ("Let me know if you want the plot as PDF.", False),
    ("Shall I run the search now?", False),
    ("I'll run it once you confirm the FDR threshold.", False),
    ("The search found 120 proteoforms.", False),
    ("需要我继续运行搜索吗？", False),
])
def test_unkept_promise(text, expected):
    assert continuation.unkept_promise(text) is expected


def test_legacy_review_bookkeeping_stays_out_of_the_model_view():
    legacy = [
        HumanMessage(content="Turn 1.", id="u1"),
        AIMessage(content="answer", id="a1"),
        AIMessage(content="[Task completion check recorded.]", id="do-not-render-task-review-x"),
        AIMessage(content="Continuing the unfinished task (1/3).", id="do-not-render-task-continuation-y",
                  response_metadata={"task_continuation": 1}),
        AIMessage(content="second answer", id="a2"),
    ]
    view = continuation.with_continuation_view(legacy)
    assert [m.id for m in view] == ["u1", "a1", "a2"]


async def test_reply_checks_do_not_block_the_event_loop(setup_graph):
    queue = pytest.importorskip("langgraph_runtime_inmem.queue")
    claim = "I checked the inputs. I'll now write the table."
    graph, model = setup_graph([AIMessage(content=claim), AIMessage(content=claim)])
    bb = queue._enable_blockbuster()
    try:
        await graph.ainvoke(state("Make the table."), CFG)
    finally:
        bb.deactivate()
    assert len(model.calls) == 2


# ── approval gate: the receipt of a user-approved call says so ───────────────

async def test_a_call_the_user_approved_carries_the_approval_in_its_receipt(setup_graph, tmp_path):
    import json

    from langgraph.types import Command
    target = tmp_path / "note.txt"
    graph, model = setup_graph([call("write_file", {"path": str(target), "content": "hi"}, "w1"),
                                AIMessage(content="Done.")])
    cfg = {**CFG, "configurable": {**CFG["configurable"], "thread_id": "appr"}}
    await graph.ainvoke(state("Write a note.", approval_mode="manual"), cfg)
    snap = await graph.aget_state(cfg)
    pending = snap.values.get("pending_approval")
    if not pending:
        pytest.skip("write_file needs no approval card in this configuration")
    result = await graph.ainvoke(Command(resume={"approved": True, "approval_id": pending["approval_id"]}), cfg)
    receipts = [m for m in result["messages"] if getattr(m, "name", "") == "write_file"]
    assert receipts, result["messages"]
    body = json.loads(receipts[-1].content)
    assert body["approval"]["approved_by_user"] is True and body["approval"]["note"]


async def test_a_call_allowed_without_a_card_has_no_approval_field(setup_graph, tmp_path, plan_tool_on):
    import json
    graph, model = setup_graph([call("update_plan", {"plan": [{"step": "a", "status": "pending"}]}, "p1"),
                                AIMessage(content="Done.")])
    result = await graph.ainvoke(state("Plan it."), CFG)
    receipts = [m for m in result["messages"] if getattr(m, "name", "") == "update_plan"]
    assert receipts and "approval" not in json.loads(receipts[-1].content)
