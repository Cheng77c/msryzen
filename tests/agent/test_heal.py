"""Tests for the heal_messages graph node — adjacency-aware history repair."""
from __future__ import annotations

import pytest
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    RemoveMessage,
    ToolMessage,
)

from topdown_agent.agent.heal import (
    find_orphan_tool_calls,
    find_orphan_tool_messages,
    make_heal_node,
)


def _ai_with_calls(*tcs, id: str | None = None, content: str = "") -> AIMessage:
    return AIMessage(
        id=id,
        content=content,
        tool_calls=[
            {"name": name, "args": args, "id": tcid}
            for name, args, tcid in tcs
        ],
    )


# ── find_orphan_tool_calls (AIMessage(tc) → no ADJACENT ToolMessage) ─────────


def test_find_orphans_empty():
    assert find_orphan_tool_calls([]) == []


def test_find_orphans_no_tool_calls():
    msgs = [HumanMessage(content="hi"), AIMessage(content="hello")]
    assert find_orphan_tool_calls(msgs) == []


def test_find_orphans_all_responded():
    msgs = [
        HumanMessage(content="ls"),
        _ai_with_calls(("list_directory", {"path": "."}, "tc1")),
        ToolMessage(content="a\nb", tool_call_id="tc1", name="list_directory"),
    ]
    assert find_orphan_tool_calls(msgs) == []


def test_find_orphans_single_unresponded():
    ai = _ai_with_calls(("topfd", {"input": "x"}, "tc1"))
    msgs = [HumanMessage(content="run topfd"), ai]
    orphans = find_orphan_tool_calls(msgs)
    assert len(orphans) == 1
    assert orphans[0][1] == "tc1"


def test_find_orphans_partial_response():
    ai = _ai_with_calls(
        ("ls", {"path": "a"}, "tc_a"),
        ("ls", {"path": "b"}, "tc_b"),
        ("ls", {"path": "c"}, "tc_c"),
    )
    msgs = [
        HumanMessage(content="scan"),
        ai,
        ToolMessage(content="ok", tool_call_id="tc_a", name="ls"),
        ToolMessage(content="ok", tool_call_id="tc_b", name="ls"),
    ]
    orphans = find_orphan_tool_calls(msgs)
    assert [tc_id for _, tc_id in orphans] == ["tc_c"]


def test_find_orphans_across_multiple_ai_messages():
    msgs = [
        _ai_with_calls(("tool1", {}, "old1")),
        ToolMessage(content="r", tool_call_id="old1", name="tool1"),
        HumanMessage(content="next"),
        _ai_with_calls(("tool2", {}, "new1"), ("tool2", {}, "new2")),
    ]
    orphans = find_orphan_tool_calls(msgs)
    assert sorted(tc_id for _, tc_id in orphans) == ["new1", "new2"]


def test_find_orphans_response_separated_by_human_is_not_a_response():
    """The provider requires adjacency, so a ToolMessage stranded behind a
    Human message leaves its call orphaned — the old 'exists anywhere in the
    history' check let this shape through and earned a 400."""
    msgs = [
        _ai_with_calls(("submit_topfd", {}, "tc1")),
        HumanMessage(content="edited question"),
        ToolMessage(content="late", tool_call_id="tc1", name="submit_topfd"),
    ]
    orphans = find_orphan_tool_calls(msgs)
    assert [tc_id for _, tc_id in orphans] == ["tc1"]


# ── find_orphan_tool_messages (ToolMessage → no ADJACENT AIMessage(tc)) ──────


def test_find_orphan_messages_empty():
    assert find_orphan_tool_messages([]) == []


def test_find_orphan_messages_well_formed():
    msgs = [
        _ai_with_calls(("ls", {}, "tc1")),
        ToolMessage(content="ok", tool_call_id="tc1", name="ls"),
    ]
    assert find_orphan_tool_messages(msgs) == []


def test_find_orphan_messages_detects_orphan_at_head():
    """Reproduces the DeepSeek 400 bug: ToolMessage with no preceding AI(tc)."""
    msgs = [
        ToolMessage(content="stale", tool_call_id="ghost", name="read_file", id="t1"),
        ToolMessage(content="stale", tool_call_id="ghost2", name="read_file", id="t2"),
        HumanMessage(content="continue", id="h1"),
        _ai_with_calls(("ls", {}, "good")),
        ToolMessage(content="ok", tool_call_id="good", name="ls"),
    ]
    orphans = find_orphan_tool_messages(msgs)
    orphan_ids = {m.tool_call_id for m in orphans}
    assert orphan_ids == {"ghost", "ghost2"}


def test_find_orphan_messages_ignores_well_paired_ones_in_same_history():
    msgs = [
        _ai_with_calls(("ls", {}, "a")),
        ToolMessage(content="ok", tool_call_id="a", name="ls"),
        ToolMessage(content="orphan", tool_call_id="b", name="ls", id="orphan-id"),
    ]
    orphans = find_orphan_tool_messages(msgs)
    assert len(orphans) == 1
    assert orphans[0].tool_call_id == "b"


def test_find_orphan_messages_detects_late_response():
    msgs = [
        _ai_with_calls(("ls", {}, "a")),
        HumanMessage(content="wait", id="h1"),
        ToolMessage(content="late", tool_call_id="a", name="ls", id="t-late"),
    ]
    orphans = find_orphan_tool_messages(msgs)
    assert [m.id for m in orphans] == ["t-late"]


def test_find_orphan_messages_detects_duplicate_response():
    msgs = [
        _ai_with_calls(("ls", {}, "a")),
        ToolMessage(content="ok", tool_call_id="a", name="ls", id="t1"),
        ToolMessage(content="dup", tool_call_id="a", name="ls", id="t2"),
    ]
    orphans = find_orphan_tool_messages(msgs)
    assert [m.id for m in orphans] == ["t2"]


# ── heal node ────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_heal_noop_when_history_clean():
    node = make_heal_node()
    msgs = [
        HumanMessage(content="ls"),
        _ai_with_calls(("ls", {}, "tc1")),
        ToolMessage(content="ok", tool_call_id="tc1", name="ls"),
    ]
    update = await node({"messages": msgs})
    assert update == {}


@pytest.mark.asyncio
async def test_heal_injects_synthetic_for_tail_orphan_tool_call():
    """Cancelled mid-turn run: the call sits at the tail, so an appended
    response still lands adjacent to its AIMessage."""
    node = make_heal_node()
    msgs = [
        HumanMessage(content="topfd it"),
        _ai_with_calls(("submit_topfd", {"input": "x"}, "tc1"), id="ai1"),
    ]
    update = await node({"messages": msgs})
    synth = update["messages"]
    assert len(synth) == 1
    assert isinstance(synth[0], ToolMessage)
    assert synth[0].tool_call_id == "tc1"
    assert synth[0].name == "submit_topfd"
    assert synth[0].status == "error"
    assert "cancel" in synth[0].content.lower()


@pytest.mark.asyncio
async def test_heal_synthesizes_only_for_the_tail_call_site():
    """Partial parallel cancellation at the tail keeps the answered call and
    appends responses for the rest — order stays AI, ok, synth, synth."""
    node = make_heal_node()
    msgs = [
        HumanMessage(content="scan three dirs"),
        _ai_with_calls(
            ("ls", {"path": "a"}, "ta"),
            ("ls", {"path": "b"}, "tb"),
            ("ls", {"path": "c"}, "tc"),
            id="ai1",
        ),
        ToolMessage(content="A", tool_call_id="ta", name="ls"),
    ]
    update = await node({"messages": msgs})
    synth = update["messages"]
    assert sorted(s.tool_call_id for s in synth) == ["tb", "tc"]
    for s in synth:
        assert s.status == "error"
        assert s.name == "ls"


@pytest.mark.asyncio
async def test_heal_strips_calls_cut_off_by_a_later_message():
    """The edit-a-history-message bug: appending a synthetic response here
    would BUILD the illegal AI(tc) / Human / Tool ordering the provider
    rejects, so the unanswered call is dropped from the AIMessage instead."""
    node = make_heal_node()
    msgs = [
        HumanMessage(content="topfd it"),
        _ai_with_calls(("submit_topfd", {"input": "x"}, "tc1"), id="ai1"),
        HumanMessage(content="继续"),
    ]
    update = await node({"messages": msgs})
    out = update["messages"]
    assert len(out) == 1
    assert isinstance(out[0], RemoveMessage)   # empty shell, nothing to keep
    assert out[0].id == "ai1"
    assert not any(isinstance(m, ToolMessage) for m in out)


@pytest.mark.asyncio
async def test_heal_keeps_answered_calls_when_stripping():
    """Parallel call site cut off mid-flight: the adjacent response for `ta`
    is still valid, so only the unanswered siblings are removed."""
    node = make_heal_node()
    msgs = [
        HumanMessage(content="scan three dirs"),
        _ai_with_calls(
            ("ls", {"path": "a"}, "ta"),
            ("ls", {"path": "b"}, "tb"),
            ("ls", {"path": "c"}, "tc"),
            id="ai1",
        ),
        ToolMessage(content="A", tool_call_id="ta", name="ls"),
        HumanMessage(content="继续"),
    ]
    update = await node({"messages": msgs})
    out = update["messages"]
    assert len(out) == 1
    repaired = out[0]
    assert isinstance(repaired, AIMessage)
    assert repaired.id == "ai1"
    assert [tc["id"] for tc in repaired.tool_calls] == ["ta"]


@pytest.mark.asyncio
async def test_heal_keeps_ai_message_with_content_when_stripping():
    node = make_heal_node()
    msgs = [
        _ai_with_calls(("ls", {}, "tc1"), id="ai1", content="正在查看目录…"),
        HumanMessage(content="算了"),
    ]
    update = await node({"messages": msgs})
    repaired = update["messages"][0]
    assert isinstance(repaired, AIMessage)
    assert repaired.tool_calls == []
    assert repaired.content == "正在查看目录…"


@pytest.mark.asyncio
async def test_heal_repairs_the_edited_history_shape():
    """Regression for the 'Internal error' after editing an old message:
    AI(tool_calls) / Human(edited) / Tool(stale result). Both halves are
    illegal — the call has no adjacent response and the response has no
    adjacent call."""
    node = make_heal_node()
    msgs = [
        _ai_with_calls(("submit_topfd", {}, "tc1"), id="ai1"),
        HumanMessage(content="edited question", id="h1"),
        ToolMessage(content="{}", tool_call_id="tc1", name="submit_topfd", id="t1"),
    ]
    update = await node({"messages": msgs})
    removed = {m.id for m in update["messages"] if isinstance(m, RemoveMessage)}
    assert removed == {"ai1", "t1"}
    assert not any(isinstance(m, ToolMessage) for m in update["messages"])


@pytest.mark.asyncio
async def test_heal_removes_orphan_tool_messages():
    """Regression for the trace-019e14c7 bug: a ToolMessage at the head of
    state.messages with no preceding AI(tool_calls). The buggy fix was at
    the prompt-assembly layer; this layer should also defensively delete
    orphans so future paths can't accidentally surface them either.
    """
    node = make_heal_node()
    msgs = [
        ToolMessage(content="{}", tool_call_id="ghost1", name="read_file", id="t1"),
        ToolMessage(content="{}", tool_call_id="ghost2", name="read_file", id="t2"),
        HumanMessage(content="continue", id="h1"),
        _ai_with_calls(("ls", {}, "good")),
        ToolMessage(content="ok", tool_call_id="good", name="ls"),
    ]
    update = await node({"messages": msgs})
    removed = [m for m in update["messages"] if isinstance(m, RemoveMessage)]
    removed_ids = {m.id for m in removed}
    assert removed_ids == {"t1", "t2"}


@pytest.mark.asyncio
async def test_heal_handles_both_directions_in_one_pass():
    node = make_heal_node()
    msgs = [
        ToolMessage(content="orphan", tool_call_id="ghost", name="read_file", id="t1"),
        HumanMessage(content="next", id="h1"),
        _ai_with_calls(("submit_topfd", {}, "pending"), id="ai1"),
        HumanMessage(content="cancel and retry", id="h2"),
    ]
    update = await node({"messages": msgs})
    removed = {m.id for m in update["messages"] if isinstance(m, RemoveMessage)}
    assert removed == {"t1", "ai1"}


@pytest.mark.asyncio
async def test_heal_output_is_structurally_valid_after_reduction():
    """End-to-end: apply the node's update the way add_messages would and
    assert every remaining ToolMessage directly follows its call site."""
    node = make_heal_node()
    msgs = [
        HumanMessage(content="go", id="h0"),
        _ai_with_calls(("ls", {}, "tc1"), id="ai1"),
        HumanMessage(content="edited", id="h1"),
        ToolMessage(content="{}", tool_call_id="tc1", name="ls", id="t1"),
    ]
    update = await node({"messages": msgs})

    by_id = {m.id: m for m in msgs}
    removed = {m.id for m in update["messages"] if isinstance(m, RemoveMessage)}
    for m in update["messages"]:
        if not isinstance(m, RemoveMessage) and getattr(m, "id", None) in by_id:
            by_id[m.id] = m
    reduced = [by_id[m.id] for m in msgs if m.id not in removed]
    appended = [
        m for m in update["messages"]
        if isinstance(m, ToolMessage) and m.id not in by_id
    ]
    reduced.extend(appended)

    assert find_orphan_tool_calls(reduced) == []
    assert find_orphan_tool_messages(reduced) == []


@pytest.mark.asyncio
async def test_heal_stays_quiet_on_a_well_formed_history(caplog):
    """没损坏就不该有日志 —— 否则告警会被噪音淹没。"""
    node = make_heal_node()
    msgs = [
        HumanMessage(content="go", id="h0"),
        _ai_with_calls(("ls", {}, "tc1"), id="ai1"),
        ToolMessage(content="{}", tool_call_id="tc1", name="ls", id="t1"),
    ]
    with caplog.at_level("WARNING", logger="topdown_agent.agent.heal"):
        assert await node({"messages": msgs}) == {}
    assert caplog.records == []


@pytest.mark.asyncio
async def test_heal_warns_with_per_shape_counts_when_it_repairs(caplog):
    """M2 §3.4：修到东西就打 warning。第一类计数不为零，说明有退出路径漏了
    答复（或者进程被 SIGKILL 了）—— 这条日志就是那个信号。"""
    node = make_heal_node()
    msgs = [
        HumanMessage(content="go", id="h0"),
        # 第 3 类：没有任何调用认领的结果
        ToolMessage(content="{}", tool_call_id="ghost", name="ls", id="t0"),
        # 第 1 类：尾部两条调用没有结果
        _ai_with_calls(("ls", {}, "tc1"), ("cat", {}, "tc2"), id="ai1"),
    ]
    with caplog.at_level("WARNING", logger="topdown_agent.agent.heal"):
        update = await node({"messages": msgs})

    assert update["messages"]
    assert len(caplog.records) == 1
    text = caplog.records[0].getMessage()
    assert "2 tail orphan tool_call(s)" in text
    assert "0 cut-off tool_call(s)" in text
    assert "1 misplaced tool message(s)" in text


class _RecordingModel:
    def __init__(self) -> None:
        self.calls: list[list] = []

    def bind_tools(self, *_args, **_kwargs):
        return self

    def bind(self, **_kwargs):
        return self

    async def ainvoke(self, messages, _config=None, **_kwargs):
        self.calls.append(list(messages))
        return AIMessage(content="ok")


async def _build_heal_graph(tmp_path, monkeypatch, file_workspace, thread_id: str):
    from unittest.mock import AsyncMock, Mock

    from langgraph.checkpoint.memory import MemorySaver

    from tests.helpers.request_scope import compile_test_graph
    from tests.helpers.state import state_env
    from topdown_agent.agent import hooks, run_wake
    from topdown_agent.agent.adapter import AgentAdapter
    from topdown_agent.agent.graph import build_agent_graph
    from topdown_agent.agent.tools.file_ops import build_file_tools

    state_env(monkeypatch, tmp_path)
    monkeypatch.setattr(hooks, "dispatch_turn_end", lambda *a, **k: None)
    monkeypatch.setattr(run_wake, "pending_for", lambda _tid: False)
    adapter = AgentAdapter(Mock(), Mock(), tmp_path)
    await file_workspace(adapter, thread_id)
    for name in (
        "build_tree_context_cached",
        "build_recent_user_ops_block",
        "build_canvas_summary",
        "build_unresolved_failures_block",
        "build_active_sweeps_block",
    ):
        setattr(adapter, name, AsyncMock(return_value=""))
    adapter.get_workspace_for_thread = AsyncMock(return_value=None)
    model = _RecordingModel()
    graph = compile_test_graph(
        build_agent_graph(model, build_file_tools(adapter), adapter),
        checkpointer=MemorySaver(),
    )
    return graph, model


@pytest.mark.asyncio
async def test_heal_strips_cutoff_tool_call_before_model_invocation(
    tmp_path, monkeypatch, file_workspace, caplog,
):
    """B1: checkpoint ends with an unanswered tool call and user sends a new message;
    heal strips the orphan call without forging a receipt and logs one warning."""
    graph, model = await _build_heal_graph(tmp_path, monkeypatch, file_workspace, "heal-b1")
    cfg = {"configurable": {"thread_id": "heal-b1", "ui_lang": "en"}, "recursion_limit": 60}
    await graph.aupdate_state(
        cfg,
        {
            "messages": [
                HumanMessage(content="run", id="u1"),
                _ai_with_calls(("list_directory", {}, "tc-orphan"), id="ai-orphan"),
            ],
            "approval_mode": "auto",
        },
    )

    with caplog.at_level("WARNING", logger="topdown_agent.agent.heal"):
        result = await graph.ainvoke(
            {"messages": [HumanMessage(content="continue with new message", id="u2")]},
            cfg,
        )

    assert len(model.calls) == 1
    sent_messages = model.calls[0]
    assert not any(
        tc.get("id") == "tc-orphan"
        for m in sent_messages
        if isinstance(m, AIMessage)
        for tc in (m.tool_calls or [])
    )
    assert not any(
        "Successfully handled tool call." in str(m.content)
        for m in sent_messages
    )
    repair_logs = [r for r in caplog.records if "heal_messages repaired" in r.getMessage()]
    assert len(repair_logs) == 1
    assert result["messages"][-1].content == "ok"
