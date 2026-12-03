"""Phase 3 Task 3.2: reason gating driven by permissions.decide().

These tests pin the *when do we enter approval* decision now that the gate
is `permissions.decide(...).behavior == "ask"` instead of the old
`approval_mode == "interactive" and tool in SUBMIT|DESTRUCTIVE` check.

Coverage:
  auto + run_workflow start asks once, then the approved call returns a submission receipt.

  NOTE: submit_topfd and delete_node left the agent with tool layer v3. An
  unregistered tool is allowed by default, so a case driving one passes without
  any policy being consulted — which is why this case drives a registered op.
  The gated flows (pause → approve, edited params, reject, two gated calls in
  one message) live in test_gate_direct_execution.py; permission decisions for
  the live tools are pinned in test_permissions_op.py and
  test_meta_tool_permissions.py.

We drive the compiled graph with a MemorySaver checkpointer and a fake model
that emits a single tool_call, then inspect the resulting interrupt + state.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from tests.helpers.request_scope import compile_test_graph
from tests.helpers.state import state_env
from topdown_agent.agent.adapter import AgentAdapter, PreflightResult
from topdown_agent.agent.graph import build_agent_graph
from topdown_agent.agent.tools import build_agent_tools
from topdown_agent.runtime.models import JobRef
from topdown_agent.workspace import Workspace


@pytest.fixture(autouse=True)
def _short_grace(monkeypatch):
    monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "0.01")


def _valid_preflight() -> PreflightResult:
    return PreflightResult(
        valid=True, normalized_params={}, param_catalog={},
        warnings_structured=[], command_preview=[], errors=[],
    )


def _bind_tools_router(bound: Mock, side_channel: Mock, tools: list):
    binds = iter([bound])

    def _bind(bound_tools=(), *a, **k):
        if any(getattr(t, "name", "") == "update_plan" for t in bound_tools):
            return bound
        return next(binds, side_channel)

    return _bind


def _fake_submit_dag(tmp_path: Path):
    async def _submit(*_a, **kw):
        from tests.helpers.state import seed_thread
        from topdown_agent.runtime import run_table, state_db
        if state_db._database is not None and kw.get("thread_id"):
            st = state_db.get_job_store()
            await seed_thread(st, kw["thread_id"], tmp_path / "ws")
            if await st.get_run(run_id="grp-001") is None:
                await st.create_run(
                    run_id="grp-001", thread_id=kw["thread_id"],
                    panel=kw.get("panel") or "bottom-up", tab_id=kw.get("tab_id"),
                    job_group_id="grp-001", plan={}, request_id=None,
                )
                await st.transition_run(run_id="grp-001", to=run_table.RUNNING)
        pending = asyncio.get_running_loop().create_future()
        return ({"job_group_id": "grp-001", "node_id": "n-001", "root_id": "r-001"}, pending)
    return _submit


def _build_graph(tmp_path: Path, responses, seen: list | None = None,
                 graph_doc: dict | None = None, raise_on_call: BaseException | None = None, resolver=None,
                 *, workspace: Workspace | None = None):
    """Compiled graph with MemorySaver, fake model, mock adapter.

    *responses* is a single AIMessage or a list consumed in order across
    successive reason turns (so multi-loop flows terminate on a text reply).
    *seen*, when given, receives the message list the model was invoked with
    on every call — what the model was actually shown, which a scripted reply
    alone cannot tell you. *raise_on_call*, when given, makes every call to
    the bound model's ``ainvoke`` raise it instead of returning a response —
    for testing how ``reason`` handles a failed LLM call.
    """
    if isinstance(responses, AIMessage):
        responses = [responses]
    (tmp_path / "sample.mzML").touch()
    jm = Mock()
    jm.submit_step = AsyncMock(
        return_value=JobRef(
            job_id="n-001", node_id="n-001", root_id="r-001",
            output_dir="/ws/jobs/n-001", log_path=None, mode="job",
        )
    )
    jm.cancel = AsyncMock(return_value=True)
    jm.get_job = AsyncMock(return_value=None)
    jm.get_lineage_tree = AsyncMock(return_value=None)
    jm.export_agent_context = AsyncMock(return_value=None)

    store = Mock()
    store.get_node = AsyncMock(return_value=None)
    store.list_children = AsyncMock(return_value=[])
    store.list_roots_by_thread = AsyncMock(return_value=[])
    store.list_nodes_by_root = AsyncMock(return_value=[])
    # control_autosearch builds its SweepManager from the JobStore's path.
    store._db_path = str(tmp_path / "jobs.db")
    # run_workflow start reads the thread's graph doc: one tab, one step.
    store.get_graph_doc = AsyncMock(return_value=graph_doc or {
        "active_tab_id": "tab-1",
        "tabs": [{"tab_id": "tab-1", "panel": "bottom-up",
                  "steps": [{"step_id": "convert", "tool": "msconvert"}], "edges": []}],
    })
    jm._store = store

    svc = Mock()
    svc.locate.return_value = ("/bin/true", None)
    svc.introspect = Mock(return_value=Mock(param_schema={}))
    svc.validate = AsyncMock(
        return_value=Mock(valid=True, normalized_params={}, errors=(), warnings=(), command_preview=[])
    )

    adapter = AgentAdapter(jm, svc, tmp_path / "ws", resolver=resolver)
    adapter.build_tree_context_cached = AsyncMock(return_value="")
    adapter.build_recent_user_ops_block = AsyncMock(return_value="")
    adapter.build_canvas_summary = AsyncMock(return_value="")
    adapter.build_unresolved_failures_block = AsyncMock(return_value="")
    adapter.build_active_sweeps_block = AsyncMock(return_value="")
    adapter.get_workspace_for_thread = AsyncMock(return_value=workspace)
    adapter.preflight = AsyncMock(return_value=_valid_preflight())
    adapter.preview_dag_steps = AsyncMock(
        return_value=[{"step_id": "convert", "tool": "msconvert"}])
    adapter.preview_scoped_run = AsyncMock(return_value={
        "run": [{"step_id": "convert", "tool": "msconvert"}], "reused": {}, "skipped": []})
    # run_workflow start is gated since M8 §5.3, so the run approval card gets
    # built here; without this the real preflight would walk an empty mock graph.
    adapter.preview_dag_execution = AsyncMock(return_value={
        "valid": True, "errors": [], "warnings": [], "execution_plan": []})
    # The real submit hands back the running task; run_workflow waits a grace
    # period on it before answering with a receipt. A task that never finishes
    # keeps this a receipt (kind "submission").
    adapter.submit_dag_oneshot = AsyncMock(side_effect=_fake_submit_dag(tmp_path))

    tools = build_agent_tools(adapter)
    call_count = 0

    async def fake_ainvoke(msgs, cfg=None):
        nonlocal call_count
        if seen is not None:
            seen.append(list(msgs))
        if raise_on_call is not None:
            raise raise_on_call
        r = responses[min(call_count, len(responses) - 1)]
        call_count += 1
        return r

    bound = Mock()
    bound.ainvoke = fake_ainvoke
    # Turn-end side channels (the user-memory writer builds a create_agent on
    # this same model) call bind_tools too. Handed the scripted stub, they
    # consumed replies at random and flaked multi-turn tests; only the graph's
    # mode bindings get the script, later binds get an inert model.
    side_channel = Mock()
    side_channel.ainvoke = AsyncMock(return_value=AIMessage(content=""))
    model = Mock()
    model.bind_tools = Mock(side_effect=_bind_tools_router(bound, side_channel, tools))
    # summarize node calls model.ainvoke directly (only above token threshold,
    # but keep it awaitable so the node never trips on a bare Mock).
    model.ainvoke = AsyncMock(return_value=AIMessage(content="summary"))

    return compile_test_graph(build_agent_graph(model, tools, adapter), checkpointer=MemorySaver())


def _tool_call_response(name: str, args: dict) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": "tc-1", "type": "tool_call"}],
    )


async def _run(compiled, state: dict, thread_id: str):
    cfg = {"configurable": {"thread_id": thread_id}}
    result = await compiled.ainvoke(state, cfg)
    snap = await compiled.aget_state(cfg)
    return result, snap


async def test_model_search_then_run_reaches_approval(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state_env(monkeypatch, tmp_path)
    root = tmp_path / "ws"
    root.mkdir()
    search = AIMessage(content="", tool_calls=[{
        "name": "find_tools", "args": {"op": "search", "query": "msconvert"},
        "id": "search-1", "type": "tool_call",
    }])
    start = _tool_call_response("run_workflow", {"action": "start"})
    seen: list = []
    compiled = _build_graph(
        tmp_path, [search, start, AIMessage(content="Started.")], seen,
        workspace=Workspace(str(root)),
    )
    cfg = {"configurable": {"thread_id": "t-search-and-run"}}
    await compiled.ainvoke({
        "messages": [HumanMessage(content="Run msconvert.")],
        "approval_mode": "interactive",
    }, cfg)
    receipt = next(m for m in seen[1] if isinstance(m, ToolMessage) and m.tool_call_id == "search-1")
    catalogue = json.loads(receipt.content)
    assert catalogue["ok"] and catalogue["data"]["tools"][0]["name"] == "msconvert"

    snap = await compiled.aget_state(cfg)
    assert snap.next == ("await_approval",)
    await compiled.ainvoke(Command(resume={
        "approved": True,
        "approval_id": snap.values["pending_approval"]["approval_id"],
        "confirmed_params": {},
    }), cfg)
    snap = await compiled.aget_state(cfg)
    assert snap.next == ()
    submission = next(m for m in snap.values["messages"] if isinstance(m, ToolMessage) and m.tool_call_id == "tc-1")
    assert json.loads(submission.content)["job_ref"]["id"] == "grp-001"


@pytest.mark.asyncio
async def test_interactive_run_workflow_start_is_gated_then_executes(tmp_path: Path) -> None:
    """interactive + run_workflow start -> gated, approved -> the same call executes
    and submits without the model being asked to re-emit it."""
    resp_start = _tool_call_response("run_workflow", {"action": "start"})
    resp_done = AIMessage(content="已开始运行。")
    compiled = _build_graph(tmp_path, [resp_start, resp_done])
    state = {
        "messages": [HumanMessage(content="跑一下")],
        "approval_mode": "interactive",
        "pending_approval": None,
    }
    cfg = {"configurable": {"thread_id": "t-run-a"}}
    await compiled.ainvoke(state, cfg)
    snap = await compiled.aget_state(cfg)
    assert snap.next == ("await_approval",)
    approval_id = snap.values["pending_approval"]["approval_id"]

    await compiled.ainvoke(
        Command(resume={"approved": True, "approval_id": approval_id,
                        "confirmed_params": {}}), cfg)
    snap = await compiled.aget_state(cfg)
    assert snap.next == ()
    assert snap.values.get("pending_approval") is None
    tool_msgs = [m for m in snap.values["messages"] if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in tool_msgs] == ["tc-1"]
    receipt = json.loads(tool_msgs[0].content)
    assert receipt["status"] == "background"
    assert receipt["job_ref"]["id"] == "grp-001"


def _run_call(n: int) -> AIMessage:
    return AIMessage(content="", tool_calls=[{
        "name": "run_workflow", "args": {"action": "start"},
        "id": f"tc-{n}", "type": "tool_call"}])


@pytest.mark.asyncio
async def test_a_run_on_changed_inputs_is_approved_again(tmp_path: Path) -> None:
    """P6: approving one run used to approve every later run in the thread —
    the grant was `op:run_workflow.start`. Now the same run again goes through,
    and the same tab re-run after its input file was swapped asks again."""
    doc = {"active_tab_id": "tab-1",
           "tabs": [{"tab_id": "tab-1", "panel": "bottom-up", "raw_paths": ["/d/a.mzML"],
                     "steps": [{"step_id": "convert", "tool": "msconvert"}], "edges": []}]}
    compiled = _build_graph(tmp_path, [
        _run_call(1), AIMessage(content="started"),
        _run_call(2), AIMessage(content="again"),
        _run_call(3), AIMessage(content="third"),
    ], graph_doc=doc)
    cfg = {"configurable": {"thread_id": "t-p6"}}

    await compiled.ainvoke({"messages": [HumanMessage(content="run")],
                            "approval_mode": "interactive",
                            "pending_approval": None}, cfg)
    snap = await compiled.aget_state(cfg)
    assert snap.next == ("await_approval",)
    first_id = snap.values["pending_approval"]["approval_id"]
    await compiled.ainvoke(Command(resume={"approved": True, "approval_id": first_id}), cfg)
    snap = await compiled.aget_state(cfg)
    assert snap.next == ()

    await compiled.ainvoke({"messages": [HumanMessage(content="run it again")]}, cfg)
    snap = await compiled.aget_state(cfg)
    assert snap.next == (), "the same run on the same inputs must not ask again"
    assert sum(isinstance(m, ToolMessage) for m in snap.values["messages"]) == 2

    doc["tabs"][0]["raw_paths"] = ["/d/b.mzML"]
    await compiled.ainvoke({"messages": [HumanMessage(content="run on the new file")]}, cfg)
    snap = await compiled.aget_state(cfg)
    assert snap.next == ("await_approval",), "a run on a swapped input must ask again"
    assert snap.values["pending_approval"]["approval_id"] != first_id


_CJK = "[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]"


@pytest.mark.asyncio
@pytest.mark.parametrize("resume", [
    {"approved": True, "approval_id": "approval:wrong:0000"},
    {"approved": True},
    {"approved": False},
])
async def test_approval_mismatch_expiry_and_rejection_answer_in_english(
    tmp_path: Path, resume: dict,
) -> None:
    """D4: what the model reads after a mismatched, missing or rejected approval."""
    import re
    compiled = _build_graph(tmp_path, [_run_call(1), AIMessage(content="ok")])
    cfg = {"configurable": {"thread_id": "t-d4"}}
    await compiled.ainvoke({"messages": [HumanMessage(content="run")],
                            "approval_mode": "interactive",
                            "pending_approval": None}, cfg)
    snap = await compiled.aget_state(cfg)
    if resume.get("approved") is False:
        resume = {**resume, "approval_id": snap.values["pending_approval"]["approval_id"]}
    await compiled.ainvoke(Command(resume=resume), cfg)
    snap = await compiled.aget_state(cfg)
    (msg,) = [m for m in snap.values["messages"] if isinstance(m, ToolMessage)]
    body = json.loads(msg.content)
    assert body["error_code"] in ("APPROVAL_EXPIRED", "APPROVAL_REJECTED")
    assert body["message"] and not re.search(_CJK, body["message"]), body


@pytest.mark.asyncio
async def test_an_expired_approval_answers_in_english(tmp_path: Path, monkeypatch) -> None:
    import re
    # The card is built already expired, so the resume takes the expiry branch.
    monkeypatch.setattr("topdown_agent.agent.approval._now_iso_plus_hours",
                        lambda _n: "2000-01-01T00:00:00+00:00")
    compiled = _build_graph(tmp_path, [_run_call(1), AIMessage(content="ok")])
    cfg = {"configurable": {"thread_id": "t-d4-exp"}}
    await compiled.ainvoke({"messages": [HumanMessage(content="run")],
                            "approval_mode": "interactive",
                            "pending_approval": None}, cfg)
    snap = await compiled.aget_state(cfg)
    pending = snap.values["pending_approval"]
    assert pending["expires_at"].startswith("2000-")
    await compiled.ainvoke(Command(resume={"approved": True,
                                           "approval_id": pending["approval_id"]}), cfg)
    snap = await compiled.aget_state(cfg)
    (msg,) = [m for m in snap.values["messages"] if isinstance(m, ToolMessage)]
    body = json.loads(msg.content)
    assert body["error_code"] == "APPROVAL_EXPIRED"
    assert "24 hours" in body["message"] and not re.search(_CJK, body["message"])
