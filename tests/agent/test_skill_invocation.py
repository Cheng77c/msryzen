"""Tests for history-persisted explicit skill invocations and per-segment load caps."""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import MemorySaver

from tests.helpers.request_scope import compile_test_graph
from tests.helpers.state import state_env
from topdown_agent.agent import (
    compaction,
    continuation,
    goal,
    hooks,
    prompt_budget,
    prompts,
    reason_steps,
    run_wake,
    thread_stop,
)
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.graph import build_agent_graph
from topdown_agent.agent.heal import make_heal_node
from topdown_agent.agent.request_scope import compile_agent_graph
from topdown_agent.agent.tools import knowledge as knowledge_mod
from topdown_agent.agent.tools.knowledge import build_knowledge_tools
from topdown_agent.runtime import skills, state_db


class _ScriptedModel:
    """Minimal scripted chat model for graph-level skill tests."""

    def __init__(self, replies: list[AIMessage]) -> None:
        self._replies = iter(replies)
        self.calls: list[list] = []

    def bind_tools(self, *_args, **_kwargs):
        return self

    def bind(self, **_kwargs):
        return self

    async def ainvoke(self, messages, config=None, **_kwargs):
        if any("Ordinary task completion review" in str(m.content) for m in messages):
            return AIMessage(content=json.dumps({
                "status": "complete",
                "remaining": [],
                "next_step": "",
                "blocker": "",
                "new_information": False,
                "remaining_inputs": [],
            }))
        self.calls.append(list(messages))
        return next(self._replies, AIMessage(content="Done."))


def _seed_skills(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, names: tuple[str, ...]) -> Path:
    seed = tmp_path / "skills"
    for name in names:
        (seed / name).mkdir(parents=True)
        (seed / name / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: desc {name}\n---\n# {name}\nbody of {name}\n",
            encoding="utf-8",
        )
    monkeypatch.setattr(skills, "_DEFAULT_DIR", seed)
    skills.reset_cache_for_tests()
    return seed


@pytest.fixture
def four_skills(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    yield _seed_skills(tmp_path, monkeypatch, ("alpha", "beta", "gamma", "delta"))
    skills.reset_cache_for_tests()


@pytest.fixture
def eight_skills(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    yield _seed_skills(
        tmp_path,
        monkeypatch,
        ("alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta"),
    )
    skills.reset_cache_for_tests()


@pytest.fixture(autouse=True)
def _isolated_skill_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state_env(monkeypatch, tmp_path)
    knowledge_mod._LOADED_SKILLS.clear()
    knowledge_mod._MISSING_SKILLS.clear()
    seg_loads = getattr(knowledge_mod, "_SEGMENT_SKILL_LOADS", None)
    if seg_loads is not None:
        seg_loads.clear()
    yield
    knowledge_mod._LOADED_SKILLS.clear()
    knowledge_mod._MISSING_SKILLS.clear()
    seg_loads = getattr(knowledge_mod, "_SEGMENT_SKILL_LOADS", None)
    if seg_loads is not None:
        seg_loads.clear()


def _load_skill_tool():
    return next(t for t in build_knowledge_tools(None) if t.name == "load_skill")


def _make_graph(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    replies: list[AIMessage],
    *,
    extra_tools: list | None = None,
    database=None,
):
    monkeypatch.setattr(hooks, "dispatch_turn_end", lambda *a, **k: None)
    monkeypatch.setattr(run_wake, "pending_for", lambda _tid: False)
    adapter = AgentAdapter(Mock(), Mock(), tmp_path)
    for name in (
        "build_tree_context_cached",
        "build_recent_user_ops_block",
        "build_canvas_summary",
        "build_unresolved_failures_block",
        "build_active_sweeps_block",
    ):
        setattr(adapter, name, AsyncMock(return_value=""))
    adapter.get_workspace_for_thread = AsyncMock(return_value=None)
    model = _ScriptedModel(replies)
    tools = [*build_knowledge_tools(adapter), *(extra_tools or ())]
    builder = build_agent_graph(model, tools, adapter)
    compiled = (
        compile_agent_graph(builder, checkpointer=MemorySaver(), database=database)
        if database is not None
        else compile_test_graph(builder, checkpointer=MemorySaver())
    )
    return compiled, model


def _reduce_by_id(existing: list, updates: list) -> list:
    by_id = {m.id: m for m in existing if getattr(m, "id", None)}
    out = list(existing)
    for msg in updates:
        mid = getattr(msg, "id", None)
        if mid and mid in by_id:
            idx = next(i for i, cur in enumerate(out) if getattr(cur, "id", None) == mid)
            out[idx] = msg
        else:
            out.append(msg)
    return out


# ── Explicit skill messages and heal injection ───────────────────────────────


@pytest.mark.parametrize(
    ("text", "expected_names"),
    [
        ("Use /alpha to inspect this", ["alpha"]),
        ("Run with $beta please", ["beta"]),
        ("/alpha /beta /gamma /delta", ["alpha", "beta", "gamma"]),
        ("Nothing in /data/alpha/out.txt", []),
    ],
)
def test_explicit_skill_messages_shape_and_cap(four_skills: Path, text: str, expected_names: list[str]) -> None:
    user_msg = HumanMessage(content=text, id="u-1")
    msgs = prompts.explicit_skill_messages(user_msg)
    assert [m.additional_kwargs["skill_invocation"] for m in msgs] == expected_names
    for name, msg in zip(expected_names, msgs, strict=True):
        assert isinstance(msg, HumanMessage)
        assert msg.id == f"do-not-render-skill-u-1-{name}"
        assert f"body of {name}" in str(msg.content)
        assert text not in str(msg.content)


@pytest.mark.parametrize(
    "notice",
    [
        HumanMessage(content="/alpha wake notice", id=run_wake.notice_id("j1")),
        HumanMessage(content="/alpha goal notice", id=f"{goal.NOTICE_ID_PREFIX}1"),
        HumanMessage(content="/alpha cont notice", id=f"{continuation._CONTINUATION_NOTICE_PREFIX}1"),
        HumanMessage(content="/alpha sys event", id="sys-1", additional_kwargs={"system_event": {"v": 1}}),
        HumanMessage(content="/alpha ctx", id="ctx-1", additional_kwargs={"platform_context": {"v": 1}}),
        HumanMessage(
            content="/alpha inv",
            id="do-not-render-skill-u-alpha",
            additional_kwargs={"skill_invocation": "alpha"},
        ),
    ],
)
def test_explicit_skill_messages_ignores_non_user_messages(four_skills: Path, notice: HumanMessage) -> None:
    assert prompts.explicit_skill_messages(notice) == []


@pytest.mark.asyncio
async def test_heal_writes_once_and_rerunning_same_id_overwrites_without_warning(
    four_skills: Path, caplog: pytest.LogCaptureFixture
) -> None:
    heal = make_heal_node()
    user_msg = HumanMessage(content="Please run /alpha now", id="u-42")
    with caplog.at_level("WARNING", logger="topdown_agent.agent.heal"):
        first = await heal({"messages": [user_msg]})
    assert caplog.records == []
    assert [m.id for m in first["messages"]] == ["do-not-render-skill-u-42-alpha"]

    reduced = _reduce_by_id([user_msg], first["messages"])
    assert await heal({"messages": reduced}) == {}

    rerun = await heal({"messages": [user_msg]})
    reduced_again = _reduce_by_id(reduced, rerun["messages"])
    assert sum(1 for m in reduced_again if "skill_invocation" in (m.additional_kwargs or {})) == 1


@pytest.mark.asyncio
async def test_explicit_skill_persists_once_in_history_and_never_reinjects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, four_skills: Path
) -> None:
    call_alpha = AIMessage(
        content="",
        tool_calls=[{"name": "load_skill", "args": {"name": "alpha"}, "id": "tc-1"}],
    )
    graph, model = _make_graph(
        tmp_path,
        monkeypatch,
        [call_alpha, AIMessage(content="First"), AIMessage(content="Second")],
    )
    cfg = {"configurable": {"thread_id": "t-explicit-graph", "ui_lang": "en"}, "recursion_limit": 40}

    first = await graph.ainvoke({"messages": [HumanMessage(content="Check /alpha please", id="u-1")]}, cfg)
    skill_msgs = [m for m in first["messages"] if "skill_invocation" in (m.additional_kwargs or {})]
    assert len(skill_msgs) == 1
    assert skill_msgs[0].id == "do-not-render-skill-u-1-alpha"

    # Calling load_skill("alpha") inside the same run returns the one-liner stub because heal recorded it
    # via record_explicit_skill_load and compact's forget_skills_not_in_view treated skill_invocation as visible.
    tool_msgs = [m for m in first["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 1
    assert knowledge_mod._SKILL_ONE_LINER in str(tool_msgs[0].content)
    assert "body of alpha" not in str(tool_msgs[0].content)

    # Volatile tail must not repeat explicit skills on any model call.
    assert len(model.calls) == 2
    for sent in model.calls:
        assert "body of alpha" not in str(sent[-1].content)
        assert sum(1 for m in sent if "skill_invocation" in (getattr(m, "additional_kwargs", None) or {})) == 1

    # Second turn without mentions must not add another skill_invocation message.
    second = await graph.ainvoke({"messages": [HumanMessage(content="Thanks, continue", id="u-2")]}, cfg)
    skill_msgs_after = [m for m in second["messages"] if "skill_invocation" in (m.additional_kwargs or {})]
    assert len(skill_msgs_after) == 1


@pytest.mark.asyncio
async def test_user_prompt_submit_hook_receives_user_text_when_skill_mentioned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, four_skills: Path
) -> None:
    hooks.reset_hooks_for_tests()
    seen: list[str] = []

    async def gate(ctx):
        seen.append(ctx.prompt)
        return hooks.GateOutcome()

    hooks.register_gate(hooks.USER_PROMPT_SUBMIT, gate)
    try:
        graph, _model = _make_graph(tmp_path, monkeypatch, [AIMessage(content="Reply")])
        cfg = {"configurable": {"thread_id": "t-hook-user-text", "ui_lang": "en"}, "recursion_limit": 40}
        await graph.ainvoke({"messages": [HumanMessage(content="Use /alpha please", id="u-hook")]}, cfg)
    finally:
        hooks.reset_hooks_for_tests()
    assert seen == ["Use /alpha please"]


@pytest.mark.asyncio
async def test_stopped_thread_clears_stop_and_replies_when_user_mentions_skill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, four_skills: Path, persist_request_stop
) -> None:
    graph, model = _make_graph(
        tmp_path,
        monkeypatch,
        [AIMessage(content="Reply")],
        database=state_db.get_job_store().database,
    )
    tid = "t-stop-explicit-skill"
    cfg = {"configurable": {"thread_id": tid, "ui_lang": "en"}, "recursion_limit": 40}
    await persist_request_stop(tid, user_message_id="u-old")
    assert await thread_stop.is_stopped(tid)
    await graph.ainvoke({"messages": [HumanMessage(content="Use /alpha please", id="u-new")]}, cfg)
    assert not await thread_stop.is_stopped(tid)
    assert len(model.calls) == 1


def test_parse_selected_node_id_skips_skill_invocation_messages(four_skills: Path) -> None:
    from topdown_agent.agent.graph import _parse_selected_node_id

    node_id = "7b0a1c2d-1234-5678-9abc-def012345678"
    user_with_marker = HumanMessage(
        content=f"[context: user selected node {node_id} (topfd, COMPLETED)]\nUse /alpha",
        id="u-sel-1",
    )
    injected_1 = prompts.explicit_skill_messages(user_with_marker)
    assert len(injected_1) == 1
    assert _parse_selected_node_id([user_with_marker, *injected_1]) == node_id

    follow_up = HumanMessage(content="Now check /beta without selection", id="u-sel-2")
    injected_2 = prompts.explicit_skill_messages(follow_up)
    assert (
        _parse_selected_node_id(
            [user_with_marker, *injected_1, AIMessage(content="ok"), follow_up, *injected_2]
        )
        is None
    )


@pytest.mark.asyncio
async def test_analyze_annotate_triggers_when_user_mentions_skill(four_skills: Path) -> None:
    from topdown_agent.agent.hooks import annotate as hk_annotate

    node_id = "12345678-1234-1234-1234-123456789abc"
    user_msg = HumanMessage(
        content=f"Please analyze the results (node ID: {node_id}) with /alpha",
        id="u-analyze",
    )
    skill_msgs = prompts.explicit_skill_messages(user_msg)
    assert len(skill_msgs) == 1

    updates: list[tuple[str, str]] = []

    class _FakeAdapter:
        async def update_agent_note(self, nid: str, note: str) -> None:
            updates.append((nid, note))

    class _FakeBgModel:
        async def ainvoke(self, *_args, **_kwargs) -> AIMessage:
            return AIMessage(content="简短分析注释")

    ctx = hooks.HookContext(
        thread_id="t-annotate",
        state={},
        messages=[user_msg, *skill_msgs],
        config={},
        adapter=_FakeAdapter(),
        ai_response=AIMessage(content="分析结论如下"),
        bg_model=_FakeBgModel(),
        is_turn_final=True,
    )
    await hk_annotate.analyze_annotate(ctx)
    assert updates == [(node_id, "简短分析注释")]

    follow_up = HumanMessage(content="Now explain /beta", id="u-follow")
    follow_skills = prompts.explicit_skill_messages(follow_up)
    assert (
        hk_annotate._extract_analyze_node_id(
            [user_msg, *skill_msgs, AIMessage(content="分析结论如下"), follow_up, *follow_skills]
        )
        is None
    )


# ── Downstream exclusion of skill_invocation messages ────────────────────────


@pytest.mark.asyncio
async def test_downstream_helpers_skip_skill_invocation_messages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, four_skills: Path
) -> None:
    user_msg = HumanMessage(content="Please run /alpha analysis", id="u-eng")
    skill_msg = prompts.explicit_skill_messages(user_msg)[0]
    ai_msg = AIMessage(content="Working on it.", id="ai-1")
    msgs = [user_msg, skill_msg, ai_msg]

    assert compaction.is_user_message(user_msg) is True
    assert compaction.is_user_message(skill_msg) is False
    assert continuation.origin(msgs) == ("u-eng", "Please run /alpha analysis")
    assert continuation.language({"configurable": {}}, msgs) == "en"
    assert continuation.turn_messages(msgs) == msgs

    captured: list[str] = []
    monkeypatch.setattr(
        reason_steps.goal_mode,
        "from_run",
        lambda _tid, _w, origin, _cfg: captured.append(origin) or {},
    )
    monkeypatch.setattr(reason_steps.goal_mode, "available", lambda: False)
    monkeypatch.setattr(reason_steps.goal_mode, "load", lambda _tid: None)
    ctx = reason_steps.SegCtx(
        thread_id="t-goal",
        approval_mode="auto",
        messages=[user_msg, skill_msg],
        window_hint=None,
        is_new_user_turn=True,
        clear_denied={},
        goal=None,
        ordinary=True,
        lang="en",
        context_all={},
        session_id="",
        pending_approval=None,
        plan=None,
    )
    await reason_steps.ensure_goal_from_config(ctx, {"configurable": {"goal_objective": "Run alpha"}})
    assert captured == ["u-eng"]


# ── Attack X4: compaction read ledger + visibility + reload=true ─────────────


@pytest.mark.asyncio
async def test_compaction_records_explicit_skill_and_supports_reload(four_skills: Path) -> None:
    user_msg = HumanMessage(content="Use /alpha", id="u-x4")
    skill_msg = prompts.explicit_skill_messages(user_msg)[0]
    span = [user_msg, skill_msg, AIMessage(content="step 1", id="a1")]

    reads = compaction.extract_reads(span)
    assert reads["skills"] == ["alpha"]
    kept = compaction.user_messages_within_budget(
        span,
        budget_tokens=5000,
        token_counter=lambda ms: sum(len(str(m.content)) for m in ms),
    )
    assert kept == {0}

    cfg = {"configurable": {"thread_id": "t-x4"}}
    full = await _load_skill_tool().ainvoke({"name": "alpha"}, cfg)
    assert "body of alpha" in full

    # While skill_invocation stays in view, forget_skills_not_in_view keeps alpha recorded.
    knowledge_mod.forget_skills_not_in_view("t-x4", [user_msg, skill_msg], summary=None)
    stub = await _load_skill_tool().ainvoke({"name": "alpha"}, cfg)
    assert knowledge_mod._SKILL_ONE_LINER in stub

    # After compaction drops skill_msg into summary mentioning alpha, reload=true restores the full body.
    knowledge_mod.forget_skills_not_in_view(
        "t-x4", [HumanMessage(content="later", id="u-2")], summary="alpha key points"
    )
    stub_after = await _load_skill_tool().ainvoke({"name": "alpha"}, cfg)
    assert knowledge_mod._SKILL_ONE_LINER in stub_after
    reloaded = await _load_skill_tool().ainvoke({"name": "alpha", "reload": True}, cfg)
    assert reloaded == full

    # If compacted away without mention in summary, alpha is forgotten and loads full without reload=True.
    knowledge_mod.forget_skills_not_in_view("t-x4", [HumanMessage(content="later", id="u-2")], summary="unrelated")
    fresh = await _load_skill_tool().ainvoke({"name": "alpha"}, cfg)
    assert fresh == full


# ── Attack X8: per-segment skill load limit ──────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scenario",
    ["cap_and_next_segment", "repeat_stub_not_counted", "missing_not_counted", "no_segment_id_unlimited"],
)
async def test_load_skill_per_segment_limit_matrix(eight_skills: Path, scenario: str) -> None:
    tool = _load_skill_tool()
    six = ("alpha", "beta", "gamma", "delta", "epsilon", "zeta")
    if scenario == "cap_and_next_segment":
        seg1 = {"configurable": {"thread_id": "t-seg", "segment_id": "seg-1"}}
        for name in six:
            assert f"body of {name}" in await tool.ainvoke({"name": name}, seg1)
        limited = json.loads(await tool.ainvoke({"name": "eta"}, seg1))
        assert limited["ok"] is False
        assert limited["error_code"] == "SKILL_LOAD_LIMIT"
        assert "本段" in limited["message"] and all(n in limited["message"] for n in six)
        assert "从用户消息或作业唤醒开始，到给出最终回复为止" in limited["message"]
        assert "已达上限" in limited["message"] and "本段内再申请都会被拒" in limited["message"]
        assert "6" in limited["message"]
        assert "下一次用户消息或作业唤醒" in limited["next_step"]
        assert "Cannot load skill" not in limited["message"]
        # Next segment (e.g. wake or next user segment) is independent and eta was not marked seen.
        seg2 = {"configurable": {"thread_id": "t-seg", "segment_id": "seg-2"}}
        assert "body of eta" in await tool.ainvoke({"name": "eta"}, seg2)
    elif scenario == "repeat_stub_not_counted":
        seg1 = {"configurable": {"thread_id": "t-stub", "segment_id": "seg-1"}}
        assert "body of alpha" in await tool.ainvoke({"name": "alpha"}, seg1)
        assert "body of beta" in await tool.ainvoke({"name": "beta"}, seg1)
        assert knowledge_mod._SKILL_ONE_LINER in await tool.ainvoke({"name": "alpha"}, seg1)
        for name in ("gamma", "delta", "epsilon", "zeta"):
            assert f"body of {name}" in await tool.ainvoke({"name": name}, seg1)
        # Even at 6/6, a repeat stub is still returned instead of SKILL_LOAD_LIMIT.
        assert knowledge_mod._SKILL_ONE_LINER in await tool.ainvoke({"name": "alpha"}, seg1)
        limited = json.loads(await tool.ainvoke({"name": "eta"}, seg1))
        assert limited["error_code"] == "SKILL_LOAD_LIMIT"
    elif scenario == "missing_not_counted":
        seg1 = {"configurable": {"thread_id": "t-miss", "segment_id": "seg-1"}}
        assert json.loads(await tool.ainvoke({"name": "missing"}, seg1))["error_code"] == "SKILL_NOT_FOUND"
        for name in six:
            assert f"body of {name}" in await tool.ainvoke({"name": name}, seg1)
    else:
        no_seg = {"configurable": {"thread_id": "t-noseg"}}
        for name in (*six, "eta", "theta"):
            assert f"body of {name}" in await tool.ainvoke({"name": name}, no_seg)


@pytest.mark.asyncio
async def test_explicit_mentions_count_toward_segment_limit_in_graph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, eight_skills: Path
) -> None:
    calls = AIMessage(
        content="",
        tool_calls=[
            {"name": "load_skill", "args": {"name": n}, "id": f"tc-{n}"}
            for n in ("delta", "epsilon", "zeta", "eta")
        ],
    )
    graph, _ = _make_graph(tmp_path, monkeypatch, [calls, AIMessage(content="Done")])
    cfg = {"configurable": {"thread_id": "t-mix", "ui_lang": "en"}, "recursion_limit": 40}
    res = await graph.ainvoke({"messages": [HumanMessage(content="Use /alpha /beta /gamma", id="u-mix")]}, cfg)
    receipts = {m.tool_call_id: m for m in res["messages"] if isinstance(m, ToolMessage)}
    # Three explicit mentions leave 3 slots in the segment; three succeed and one hits SKILL_LOAD_LIMIT.
    bodies = {k: str(v.content) for k, v in receipts.items()}
    ok_ids = [k for k, v in bodies.items() if "body of " in v]
    err_ids = [k for k, v in bodies.items() if k not in ok_ids]
    assert len(ok_ids) == 3 and len(err_ids) == 1
    err = json.loads(bodies[err_ids[0]])
    assert err["error_code"] == "SKILL_LOAD_LIMIT"
    assert all(n in err["message"] for n in ("alpha", "beta", "gamma"))
    assert receipts[err_ids[0]].status == "error"


def test_m6_constant_and_legacy_reply_limit_removed() -> None:
    import topdown_agent.agent.graph as graph_mod

    assert not hasattr(graph_mod, "LOAD_SKILL_PER_REPLY")
    assert not hasattr(graph_mod, "_deferred_skill_load")
    assert not hasattr(prompts, "MAX_EXPLICIT_SKILLS")
    assert not hasattr(prompts, "_explicit_skills_block")
    assert prompt_budget.MAX_SKILL_LOADS_PER_SEGMENT == 6
    assert f"每段最多装 {prompt_budget.MAX_SKILL_LOADS_PER_SEGMENT} 张" in prompts._SKILL_USAGE_RULES
    assert "从用户消息或作业唤醒开始，到给出最终回复为止" in prompts._SKILL_USAGE_RULES
    assert prompts._SKILL_USAGE_RULES in prompts.SYSTEM_PROMPT
    assert "使用规则" not in (prompts._build_cards_index_block() or "")


def _trace_load_card(monkeypatch: pytest.MonkeyPatch, delays: dict[str, float]) -> list[str]:
    from topdown_agent.runtime import knowledge_loader

    orig_load_card = knowledge_loader.load_card
    events: list[str] = []

    def traced_load_card(name: str) -> str | None:
        events.append(f"start:{name}")
        if delay := delays.get(name):
            time.sleep(delay)
        res = orig_load_card(name)
        events.append(f"end:{name}")
        return res

    monkeypatch.setattr(knowledge_loader, "load_card", traced_load_card)
    return events


@pytest.mark.asyncio
async def test_load_skill_batch_executes_in_call_order_and_caps_first_six(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, eight_skills: Path
) -> None:
    names = ("alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta")
    events = _trace_load_card(monkeypatch, {"alpha": 0.05, "beta": 0.03})
    calls = AIMessage(
        content="",
        tool_calls=[{"name": "load_skill", "args": {"name": n}, "id": f"tc-{n}"} for n in names],
    )
    graph, _ = _make_graph(tmp_path, monkeypatch, [calls, AIMessage(content="Done")])
    cfg = {"configurable": {"thread_id": "t-seq-8", "ui_lang": "en"}, "recursion_limit": 40}
    res = await graph.ainvoke({"messages": [HumanMessage(content="Load eight skills", id="u-seq-8")]}, cfg)
    tool_msgs = [m for m in res["messages"] if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in tool_msgs] == [f"tc-{n}" for n in names]
    assert events == [f"{phase}:{n}" for n in names for phase in ("start", "end")]
    for msg, name in zip(tool_msgs[:6], names[:6], strict=True):
        assert msg.status != "error"
        assert f"body of {name}" in str(msg.content)
    for msg in tool_msgs[6:]:
        assert msg.status == "error"
        assert json.loads(str(msg.content))["error_code"] == "SKILL_LOAD_LIMIT"
    assert set(res.get("loaded_capabilities") or {}) == set(names[:6])


@pytest.mark.asyncio
async def test_other_read_only_tools_stay_concurrent_alongside_sequential_load_skill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, four_skills: Path
) -> None:
    skill_events = _trace_load_card(monkeypatch, {"alpha": 0.04})
    live_searches = 0
    peak_searches = 0

    async def fake_web_search(query: str) -> str:
        nonlocal live_searches, peak_searches
        live_searches += 1
        peak_searches = max(peak_searches, live_searches)
        await asyncio.sleep(0.04)
        live_searches -= 1
        return json.dumps({"ok": True, "kind": "search", "message": query})

    search_tool = StructuredTool.from_function(coroutine=fake_web_search, name="web_search", description="search")
    batch = AIMessage(
        content="",
        tool_calls=[
            {"name": "web_search", "args": {"query": "q1"}, "id": "ws-1"},
            {"name": "load_skill", "args": {"name": "alpha"}, "id": "ls-a"},
            {"name": "web_search", "args": {"query": "q2"}, "id": "ws-2"},
            {"name": "load_skill", "args": {"name": "beta"}, "id": "ls-b"},
        ],
    )
    graph, _ = _make_graph(tmp_path, monkeypatch, [batch, AIMessage(content="Done")], extra_tools=[search_tool])
    cfg = {"configurable": {"thread_id": "t-mix-par", "ui_lang": "en"}, "recursion_limit": 40}
    res = await graph.ainvoke({"messages": [HumanMessage(content="Mixed batch", id="u-mix-par")]}, cfg)
    tool_msgs = [m for m in res["messages"] if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in tool_msgs] == ["ws-1", "ls-a", "ws-2", "ls-b"]
    assert peak_searches == 2
    assert skill_events == ["start:alpha", "end:alpha", "start:beta", "end:beta"]
