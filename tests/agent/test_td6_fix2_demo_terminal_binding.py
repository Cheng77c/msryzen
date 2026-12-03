from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command

from tests.agent.test_continuation_review_a2 import ScriptedModel, decision, setup_graph, state
from tests.agent.test_demo_builtin_skill_approvals import demo_installation  # noqa: F401
from tests.helpers.request_scope import build_test_graph
from topdown_agent.agent import bash_rules, goal, permissions
from topdown_agent.agent.tools import build_agent_tools, find_tools, terminal
from topdown_agent.runtime import demo_sessions
from topdown_agent.service import sandbox
from topdown_agent.workspace import Workspace

_TRACE_FIXTURE = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "td6_replay"
    / "trace_1234f27b_slice.json"
)


class _RecordingToolBindModel(ScriptedModel):
    def __init__(self, replies, review):
        super().__init__(replies, review)
        self.bound_tool_sets: list[list[str]] = []

    def bind_tools(self, tools, **kwargs):
        self.bound_tool_sets.append(sorted(t.name for t in tools))
        return super().bind_tools(tools, **kwargs)


def _setup_demo_env(monkeypatch, setup_graph, tmp_path, *, is_demo: bool):
    monkeypatch.setattr(goal, "is_demo", lambda _tid: is_demo)
    monkeypatch.setattr(goal, "load", lambda _tid: None)
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
    monkeypatch.setattr(find_tools, "_search", lambda *a, **k: ([], 0))
    monkeypatch.setattr(demo_sessions, "workspace_for_thread", lambda _tid: str(tmp_path))
    monkeypatch.setattr(sandbox, "package_dir", lambda: None)
    monkeypatch.setattr(sandbox, "session_package_dir", lambda *_a: None)
    ws = Workspace(str(tmp_path))
    monkeypatch.setattr(terminal, "_resolve_workspace", AsyncMock(return_value=ws))
    setup_graph.adapter.get_workspace_for_thread = AsyncMock(return_value=ws)
    return ws


@pytest.mark.asyncio
async def test_fix2_demo_hides_terminal_when_bash_present_non_demo_unchanged(
    setup_graph, tmp_path, monkeypatch
):
    tools = build_agent_tools(setup_graph.adapter)
    expected_ordinary = sorted(
        t.name for t in tools if t.name != "update_plan"
    )
    assert "bash" in expected_ordinary and "terminal" in expected_ordinary

    # 1. Non-demo session keeps exact same bound toolset (including terminal + bash).
    _setup_demo_env(monkeypatch, setup_graph, tmp_path, is_demo=False)
    model_nd = _RecordingToolBindModel(
        [AIMessage(content="Done.")],
        decision("complete", remaining=[], next_step=""),
    )
    graph_nd = build_test_graph(model_nd, tools, setup_graph.adapter)
    observed_nd: list[list[str]] = []

    from topdown_agent.agent import reason_steps

    orig_select = reason_steps._select_reason_binding

    async def spy_select(ctx, closing, bindings):
        reason_tools, chosen = await orig_select(ctx, closing, bindings)
        if not closing:
            observed_nd.append(sorted(t.name for t in reason_tools))
        return reason_tools, chosen

    monkeypatch.setattr(reason_steps, "_select_reason_binding", spy_select)
    await graph_nd.ainvoke(
        state(),
        {"configurable": {"thread_id": "non-demo-tid", "ui_lang": "en"}, "recursion_limit": 50},
    )
    assert observed_nd == [expected_ordinary]

    # 2. Demo session with bash present hides terminal from bound model while keeping bash.
    _setup_demo_env(monkeypatch, setup_graph, tmp_path, is_demo=True)
    observed_demo: list[list[str]] = []

    async def spy_select_demo(ctx, closing, bindings):
        reason_tools, chosen = await orig_select(ctx, closing, bindings)
        if not closing:
            observed_demo.append(sorted(t.name for t in reason_tools))
        return reason_tools, chosen

    monkeypatch.setattr(reason_steps, "_select_reason_binding", spy_select_demo)
    model_demo = _RecordingToolBindModel(
        [AIMessage(content="Done.")],
        decision("complete", remaining=[], next_step=""),
    )
    graph_demo = build_test_graph(model_demo, tools, setup_graph.adapter)
    await graph_demo.ainvoke(
        state(),
        {"configurable": {"thread_id": "demo-tid", "ui_lang": "en"}, "recursion_limit": 50},
    )
    expected_demo = [name for name in expected_ordinary if name != "terminal"]
    assert observed_demo == [expected_demo]
    assert expected_demo in model_demo.bound_tool_sets

    # 3. Demo session without bash (e.g., terminal-only security tests) still keeps terminal bound.
    term_only = terminal.build_terminal_tools(setup_graph.adapter)
    observed_term_only: list[list[str]] = []

    async def spy_select_term_only(ctx, closing, bindings):
        reason_tools, chosen = await orig_select(ctx, closing, bindings)
        if not closing:
            observed_term_only.append(sorted(t.name for t in reason_tools))
        return reason_tools, chosen

    monkeypatch.setattr(reason_steps, "_select_reason_binding", spy_select_term_only)
    model_term = _RecordingToolBindModel(
        [AIMessage(content="Done.")],
        decision("complete", remaining=[], next_step=""),
    )
    graph_term = build_test_graph(model_term, term_only, setup_graph.adapter)
    await graph_term.ainvoke(
        state(),
        {"configurable": {"thread_id": "demo-tid-2", "ui_lang": "en"}, "recursion_limit": 50},
    )
    assert observed_term_only == [["terminal"]]


@pytest.mark.asyncio
async def test_fix2_demo_replay_and_resume_with_history_and_open_terminal(
    setup_graph, tmp_path, monkeypatch
):
    _setup_demo_env(monkeypatch, setup_graph, tmp_path, is_demo=True)
    monkeypatch.setattr(terminal, "_render", lambda *_a: "terminal-resumed-ok")
    monkeypatch.setattr(terminal, "_settle", AsyncMock())
    monkeypatch.setattr(terminal, "validate_demo_mount_plan", None, raising=False)
    monkeypatch.setattr(sandbox, "validate_demo_mount_plan", lambda *_a, **_k: None)

    raw_slice = json.loads(_TRACE_FIXTURE.read_text(encoding="utf-8"))["messages_41_to_end"]
    replay_msgs = [HumanMessage(id="req", content="Inspect dataset directories.")]
    for idx, item in enumerate(raw_slice):
        if item["type"] == "ai" and idx < len(raw_slice) - 1:
            replay_msgs.append(
                AIMessage(content=item["content"] or "", tool_calls=item.get("tool_calls") or [])
            )
        elif item["type"] == "tool":
            replay_msgs.append(
                ToolMessage(
                    name=item["name"],
                    tool_call_id=item.get("tool_call_id") or f"tc-{idx}",
                    content=item["content"] or "",
                    status=item.get("status") or "success",
                )
            )

    # Register an open terminal session matching t-c7ef1b1e from the replay trace.
    read_fd, write_fd = os.pipe()
    open_session = SimpleNamespace(
        session_id="t-c7ef1b1e",
        running=True,
        master_fd=write_fd,
        last_used=0.0,
        workspace=str(tmp_path),
        demo_plan={"workspace": str(tmp_path)},
        human_approved=True,
    )
    monkeypatch.setitem(terminal._sessions, "demo-replay", {"t-c7ef1b1e": open_session})

    tools = build_agent_tools(setup_graph.adapter)
    from topdown_agent.agent import reason_steps

    orig_select = reason_steps._select_reason_binding
    bound_history: list[list[str]] = []

    async def spy_select(ctx, closing, bindings):
        reason_tools, chosen = await orig_select(ctx, closing, bindings)
        if not closing:
            bound_history.append(sorted(t.name for t in reason_tools))
        return reason_tools, chosen

    monkeypatch.setattr(reason_steps, "_select_reason_binding", spy_select)

    try:
        # Step 1: Historical terminal messages in state do not break replay; model binds without terminal.
        model = ScriptedModel(
            [AIMessage(content="Completed with bash summary.")],
            decision("complete", remaining=[], next_step=""),
        )
        graph = build_test_graph(model, tools, setup_graph.adapter)
        res = await graph.ainvoke(
            state(messages=replay_msgs),
            {"configurable": {"thread_id": "demo-replay", "ui_lang": "en"}, "recursion_limit": 50},
        )
        assert bound_history and "terminal" not in bound_history[0]
        assert "bash" in bound_history[0]
        assert "Completed with bash summary." in str(res["messages"][-1].content)

        # Step 2: Existing pending approval on terminal.write (like #45 in 1234f27b) still executes when resumed
        # because tool_map keeps terminal and existing permission gates remain untouched.
        bound_resume: list[list[str]] = []

        async def spy_select_resume(ctx, closing, bindings):
            reason_tools, chosen = await orig_select(ctx, closing, bindings)
            if not closing:
                bound_resume.append(sorted(t.name for t in reason_tools))
            return reason_tools, chosen

        monkeypatch.setattr(reason_steps, "_select_reason_binding", spy_select_resume)
        pending_tc = raw_slice[-1]["tool_calls"][0]
        model2 = ScriptedModel(
            [
                AIMessage(content="", tool_calls=[pending_tc]),
                AIMessage(content="Resumed cleanly."),
            ],
            decision("complete", remaining=[], next_step=""),
        )
        graph2 = build_test_graph(model2, tools, setup_graph.adapter)
        cfg2 = {"configurable": {"thread_id": "demo-replay", "ui_lang": "en"}, "recursion_limit": 50}
        await graph2.ainvoke(state(messages=replay_msgs), cfg2)
        pending_state = await graph2.aget_state(cfg2)
        pending = pending_state.values.get("pending_approval") or {}
        assert pending.get("tool_names") == ["terminal"]
        resumed = await graph2.ainvoke(
            Command(resume={"approved": True, "approval_id": pending["approval_id"]}),
            cfg2,
        )
        tool_msgs = [m for m in resumed["messages"] if isinstance(m, ToolMessage) and m.name == "terminal"]
        assert any("terminal-resumed-ok" in str(m.content) for m in tool_msgs)
        assert bound_resume and all("terminal" not in names for names in bound_resume)
    finally:
        os.close(read_fd)
        os.close(write_fd)


def test_fix2_terminal_description_clarifies_interactive_boundary(setup_graph):
    term_tool = terminal.build_terminal_tools(setup_graph.adapter)[0]
    desc = term_tool.description
    assert "bash" in desc and "run_workflow" in desc
    assert "batch" in desc.lower() or "heredoc" in desc.lower() or "script" in desc.lower()


def test_fix2_permissions_and_demo_approval_gates_remain_intact(demo_installation):
    workspace, _, _ = demo_installation
    args = {"action": "write", "session_id": "t-review", "text": "echo hi"}
    gate = permissions.decide(
        "terminal", args, {"approval_mode": "auto", "approved_categories": [], "elevated_paths": []},
        workspace_root=str(workspace), thread_id="demo-session",
    )
    assert gate.behavior == "ask"
    assert goal.review_ask("demo-session", gate.code, unsandboxed=False, tool="terminal", args=args, workspace_root=str(workspace)) is None
