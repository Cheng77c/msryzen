"""Stage 1 tests for prompt layout, skill-index snapshots, cache breakpoints, and wake objectives."""
from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver

from tests.helpers.state import make_job_store, seed_thread, state_env
from topdown_agent.agent import (
    compaction,
    continuation,
    finalize,
    goal,
    hooks,
    prompt_budget,
    prompts,
    reason_steps,
    request_scope,
    run_wake,
    turn_block,
    wake,
)
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.graph import (
    _patch_tool_call_args,
    _trim_prompt_for_overflow,
    _turn_inlined_chars,
    build_agent_graph,
)
from topdown_agent.agent.hooks import annotate as hk_annotate
from topdown_agent.api import thread_messages as tm
from topdown_agent.api import threads as threads_api
from topdown_agent.models.config import ModelRecord
from topdown_agent.runtime import run_table, skills, state_db
from topdown_agent.runtime import thread_title as tt


class _SpyChatModel:
    """Minimal chat model double recording prompt views handed to ainvoke."""

    def __init__(self, reply: str = "Ok.") -> None:
        self.reply = reply
        self.calls: list[list[Any]] = []

    def bind_tools(self, *_args: Any, **_kwargs: Any) -> _SpyChatModel:
        return self

    def bind(self, **_kwargs: Any) -> _SpyChatModel:
        return self

    async def ainvoke(self, messages: list[Any], _config: Any = None, **_kwargs: Any) -> AIMessage:
        self.calls.append(messages)
        return AIMessage(content=self.reply)


def _model_rec(*, protocol: str, prompt_cache: str) -> ModelRecord:
    raw_protocol = "anthropic" if protocol == "anthropic" else "openai_compat"
    is_ant = raw_protocol == "anthropic"
    return ModelRecord.model_validate({
        "protocol": raw_protocol,
        "provider": protocol,
        "model": f"fake-{protocol}",
        "base_url": "https://example.invalid",
        "api_key": "env:FAKE_TEST_KEY",
        "timeout": {"connect": 10.0, "idle": 60.0, "total": 120.0},
        "reasoning": {
            "effort": "medium" if is_ant else None,
            "display": "summarized" if is_ant else None,
        },
        "capabilities": {
            "tool_calling": True,
            "parallel_tool_calls": True,
            "vision": False,
            "context_window": 200_000,
            "max_output_tokens": 8192,
            "reasoning": "adaptive" if is_ant else "none",
            "reasoning_field": None,
            "strict_tools": is_ant,
            "input_examples": False,
            "defer_loading": False,
            "prompt_cache": prompt_cache,
        },
    })


def _write_skill(seed: Path, name: str, description: str) -> None:
    d = seed / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}\n---\n\n# {name}\n\nBody.\n",
        encoding="utf-8",
    )


def _compiled_graph(tmp_path: Path, model: _SpyChatModel):
    adapter = AgentAdapter(Mock(), Mock(), tmp_path)
    for name in (
        "build_tree_context_cached",
        "build_recent_user_ops_block",
        "build_canvas_summary",
        "build_unresolved_failures_block",
        "build_background_jobs_block",
        "build_active_sweeps_block",
    ):
        setattr(adapter, name, AsyncMock(return_value=""))
    adapter.get_workspace_for_thread = AsyncMock(return_value=None)
    builder = build_agent_graph(model, [], adapter)
    return request_scope.compile_agent_graph(builder, checkpointer=MemorySaver())


def test_prefix_has_single_two_block_system_message_and_explicit_cache_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    seed = tmp_path / "skills"
    _write_skill(seed, "alpha", "Alpha skill.")
    monkeypatch.setattr(skills, "_DEFAULT_DIR", seed)
    skills.reset_cache_for_tests()
    try:
        monkeypatch.setattr(
            prompts, "model_record", lambda _role: _model_rec(protocol="anthropic", prompt_cache="explicit"),
            raising=False,
        )
        explicit_msgs = prompts.build_prompt_messages({}, [HumanMessage(content="hi")])
        assert sum(1 for m in explicit_msgs if isinstance(m, SystemMessage)) == 1
        head = explicit_msgs[0]
        assert isinstance(head, SystemMessage) and isinstance(head.content, list)
        assert len(head.content) == 2
        assert head.content[0] == {
            "type": "text",
            "text": prompts.SYSTEM_PROMPT,
            "cache_control": {"type": "ephemeral", "ttl": "1h"},
        }
        assert head.content[1]["type"] == "text"
        assert "**alpha**" in head.content[1]["text"]
        assert head.content[1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}

        for cache_mode in ("implicit", "none"):
            monkeypatch.setattr(
                prompts, "model_record", lambda _role, cm=cache_mode: _model_rec(protocol="openai", prompt_cache=cm),
                raising=False,
            )
            non_exp = prompts.build_prompt_messages({}, [HumanMessage(content="hi")])
            assert isinstance(non_exp[0].content, list) and len(non_exp[0].content) == 2
            assert "cache_control" not in non_exp[0].content[0]
            assert "cache_control" not in non_exp[0].content[1]
    finally:
        skills.reset_cache_for_tests()


def test_volatile_tail_is_platform_context_human_message_without_skill_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.agent import turn_block

    seed = tmp_path / "skills"
    _write_skill(seed, "alpha", "Alpha skill.")
    monkeypatch.setattr(skills, "_DEFAULT_DIR", seed)
    skills.reset_cache_for_tests()
    try:
        msgs = prompts.build_prompt_messages(
            {},
            [HumanMessage(content="hi", id="u-1")],
            workspace_root="/ws",
            canvas_summary='## Canvas: top-down · tab "t1" [tab_id=t1] (origin=user, active)\n- s1: tool=topfd',
            background_jobs="## 后台作业\n- job-1",
        )
        tail = msgs[-1]
        assert isinstance(tail, HumanMessage)
        assert isinstance(tail.content, list) and len(tail.content) == 1
        assert tail.content[0]["type"] == "text"
        text = tail.content[0]["text"]
        assert text.startswith(turn_block.PLATFORM_CONTEXT_HEADER + "\n\n")
        assert "## Available Skills" not in text
        assert "## Workspace" in text and "## 后台作业" in text and "## Active Workflow" in text
        pc = (tail.additional_kwargs or {}).get("platform_context")
        assert isinstance(pc, dict) and pc.get("v") == 1
        kinds = [item.get("kind") for item in pc.get("items", [])]
        assert "background_jobs" in kinds and "canvas_summary" in kinds
        assert "session_state" not in kinds and "tree_yaml" not in kinds
    finally:
        skills.reset_cache_for_tests()


async def test_skill_index_snapshot_persists_within_request_and_refreshes_on_new_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    seed = tmp_path / "skills"
    _write_skill(seed, "alpha", "Alpha skill.")
    monkeypatch.setattr(skills, "_DEFAULT_DIR", seed)
    skills.reset_cache_for_tests()
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    monkeypatch.setattr(request_scope, "get_job_store", lambda: store, raising=False)
    monkeypatch.setattr(run_wake, "pending_for", lambda _tid: False)
    try:
        tid = str(uuid.uuid4())
        model = _SpyChatModel()
        graph = _compiled_graph(tmp_path, model)
        cfg = {"configurable": {"thread_id": tid, "ui_lang": "en"}}
        await graph.ainvoke({"messages": [HumanMessage(content="First question", id="u1")]}, cfg)
        first_blocks = model.calls[0][0].content
        assert "**alpha**" in first_blocks[1]["text"]

        # Modify skills mid-request; next turn inside a same-request wake keeps snapshot.
        _write_skill(seed, "beta", "Beta newly installed.")
        async with store.database.read() as conn:
            latest = await conn.execute(
                "SELECT request_id FROM agent_request WHERE thread_id = ? ORDER BY created_at DESC LIMIT 1", (tid,),
            )
            row = await latest.fetchone()
        req1_id = str(row["request_id"])
        async with store.database.write() as tx:
            await tx.execute(
                "UPDATE agent_request SET state = 'waiting_background' WHERE request_id = ?", (req1_id,),
            )
        wake_msg = HumanMessage(
            content="[Automatic notice, not written by the user]\n{}",
            id=run_wake.notice_id("j-snap"),
            additional_kwargs={
                "system_event": {
                    "v": 1, "kind": "run_wake", "request_id": req1_id, "mode": "continue",
                    "job_id": "j-snap", "job_kind": "workflow", "event": "final",
                    "status": "COMPLETED", "name": "TopFD", "count": 1, "is_last": True,
                },
            },
        )
        await graph.ainvoke({"messages": [wake_msg]}, cfg)
        same_req_blocks = model.calls[1][0].content
        assert same_req_blocks == first_blocks
        assert "**beta**" not in same_req_blocks[1]["text"]

        # New user request computes updated hash and sees beta.
        await graph.ainvoke({"messages": [HumanMessage(content="New request", id="u2")]}, cfg)
        new_req_blocks = model.calls[2][0].content
        assert "**beta**" in new_req_blocks[1]["text"]
    finally:
        skills.reset_cache_for_tests()
        await store.close()


async def test_select_reason_binding_adds_call_cache_breakpoint_only_for_explicit_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bound_calls: list[dict[str, Any]] = []

    class _FakeBound:
        def bind(self, **kwargs: Any) -> _FakeBound:
            bound_calls.append(kwargs)
            return self

    monkeypatch.setattr(reason_steps, "get_model", lambda *_a, **_kw: _FakeBound())
    ctx = reason_steps.SegCtx(
        thread_id="t1", approval_mode="auto", messages=[], window_hint=None,
        is_new_user_turn=True, clear_denied={}, goal=None, ordinary=True, lang="en",
        context_all={}, session_id="s1", pending_approval=None, plan=None,
    )
    bindings = reason_steps.ModelBindings(model=None, tools=[], tool_map={}, bound_model=None)

    monkeypatch.setattr(
        reason_steps, "model_record", lambda _role: _model_rec(protocol="anthropic", prompt_cache="explicit"),
    )
    await reason_steps._select_reason_binding(ctx, None, bindings)
    assert bound_calls == [{"cache_control": {"type": "ephemeral"}}]

    bound_calls.clear()
    monkeypatch.setattr(
        reason_steps, "model_record", lambda _role: _model_rec(protocol="openai", prompt_cache="implicit"),
    )
    await reason_steps._select_reason_binding(ctx, None, bindings)
    assert bound_calls == []


def test_dead_job_notes_and_anthropic_bridge_removed() -> None:
    assert not hasattr(continuation, "dead_job_note")
    assert not hasattr(continuation, "_polls_job")
    assert not hasattr(continuation, "with_dead_job_notes")
    assert not hasattr(reason_steps, "_anthropic_messages")


def test_anthropic_request_payload_accepts_built_prompt_without_bridge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from langchain_anthropic import ChatAnthropic

    seed = tmp_path / "skills"
    _write_skill(seed, "alpha", "Alpha skill.")
    monkeypatch.setattr(skills, "_DEFAULT_DIR", seed)
    skills.reset_cache_for_tests()
    try:
        monkeypatch.setattr(
            prompts, "model_record", lambda _role: _model_rec(protocol="anthropic", prompt_cache="explicit"),
            raising=False,
        )
        view = prompts.build_prompt_messages({}, [HumanMessage(content="hi", id="u-1")])
        assert sum(1 for m in view if isinstance(m, SystemMessage)) == 1
        chat = ChatAnthropic(model="claude-sonnet-4-20250514", api_key="sk-ant-test")
        payload = chat._get_request_payload(view)
        assert isinstance(payload["system"], list) and len(payload["system"]) == 2
        assert payload["system"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
        assert payload["system"][1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    finally:
        skills.reset_cache_for_tests()


async def test_run_table_background_jobs_and_adapter_block(tmp_path: Path) -> None:
    store = await make_job_store(tmp_path)
    try:
        tid = "t-bg-jobs"
        await seed_thread(store, tid, tmp_path)
        async with store.database.write() as tx:
            await tx.execute(
                "INSERT INTO agent_request "
                "(request_id, thread_id, state, opened_by, user_message_id, created_at, updated_at) "
                "VALUES ('req-1', ?, 'waiting_background', 'user', 'u-1', "
                "'2026-11-20T01:00:00Z', '2026-11-20T01:00:00Z')",
                (tid,),
            )
            rows = [
                ("r-run", "workflow", tid, "req-1", "g1", "QUEUED", 1, "2026-11-20T01:00:00Z", '{"name": "TopPIC"}'),
                ("r-auto", "autosearch", tid, "req-1", None, "RUNNING", 1,
                 "2026-11-20T01:05:00Z", '{"name": "Sweep A"}'),
                ("r-nd", "workflow", tid, "req-1", "g2", "NEEDS_DECISION", 1, "2026-11-20T01:06:00Z", "{}"),
                ("r-int", "bash", tid, "req-1", None, "INTERRUPTED", 0, "2026-11-20T01:07:00Z", '{"name": "bg-sh"}'),
                ("r-cr", "workflow", tid, "req-1", "g3", "CANCEL_REQUESTED", 1, "2026-11-20T01:08:00Z", "{}"),
                ("r-done", "workflow", tid, "req-1", "g4", "COMPLETED", 1, "2026-11-20T01:09:00Z", "{}"),
            ]
            for rid, kind, t, req, grp, st, ntf, sub, meta in rows:
                await tx.execute(
                    "INSERT INTO runs (run_id, kind, thread_id, request_id, job_group_id, "
                    "panel, state, notify, submitted_at, metadata_json) "
                    "VALUES (?, ?, ?, ?, ?, 'bottom-up', ?, ?, ?, ?)",
                    (rid, kind, t, req, grp, st, ntf, sub, meta),
                )
        async with store.database.read() as conn:
            jobs = await run_table.background_jobs(conn, tid)
        assert {j.run_id for j in jobs} == {"r-run", "r-auto", "r-nd", "r-int"}
        by_id = {j.run_id: j for j in jobs}
        assert by_id["r-auto"].kind == "autosearch" and by_id["r-auto"].will_wake is True
        assert by_id["r-int"].will_wake is False and by_id["r-int"].submitted_at == "2026-11-20T01:07:00Z"

        jm = Mock()
        jm._store = store
        adapter = AgentAdapter(jm, Mock(), tmp_path)
        block = await adapter.build_background_jobs_block(tid)
        assert "AutoSearch" in block
        assert "r-run" in block and "r-int" in block
        assert "2026-11-20T01:05:00Z" in block
        assert "r-cr" not in block and "r-done" not in block

        mock_adapter = AgentAdapter(Mock(), Mock(), tmp_path)
        assert await mock_adapter.build_background_jobs_block(tid) == ""
    finally:
        await store.close()


def test_objective_block_escapes_truncates_and_renders_between_header_and_facts() -> None:
    block = wake.objective_block("Analyze <HeLa> & TMT", acceptance=["check <FDR> & plot"])
    assert "<objective>" in block and "</objective>" in block
    assert "Analyze &lt;HeLa&gt; &amp; TMT" in block
    assert "check &lt;FDR&gt; &amp; plot" in block
    assert wake.objective_block("Plain task", acceptance=[]) == "<objective>\nPlain task\n</objective>"

    long_block = wake.objective_block("A" * 5000)
    assert len(long_block) <= prompt_budget.OBJECTIVE_BLOCK_MAX_CHARS
    assert "原文" in long_block

    plan_with_obj = wake.WakePlan(deliver="run", mode="continue", objective=True)
    facts = {"event": "final", "request_id": "req-1", "job_id": "j1", "status": "COMPLETED"}
    msg = wake.render_wake_message(plan_with_obj, facts, lang="en", objective="Analyze <HeLa> & compare")
    lines = msg["content"].splitlines()
    assert lines[0].startswith("[Automatic notice")
    obj_start = msg["content"].index("<objective>")
    facts_idx = msg["content"].index('"job_id": "j1"')
    assert len(lines[0]) < obj_start < facts_idx

    plan_no_obj = wake.WakePlan(deliver="run", mode="report", objective=False)
    msg_no_obj = wake.render_wake_message(plan_no_obj, facts, lang="en", objective="Should not show")
    assert "<objective>" not in msg_no_obj["content"]


async def test_wake_delivery_resolves_objective_from_request_user_message_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.agent.test_wake_objective import _ConvClient
    from topdown_agent.agent import request_state, wake_delivery
    from topdown_agent.obs.segment_row import SegmentOutcome
    from topdown_agent.repos import agent_requests, wake_outbox

    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    monkeypatch.setattr(wake_delivery, "MAX_POLL_SECONDS", 0.02)
    tid = "55555555-5555-5555-5555-555555555555"
    client = _ConvClient([
        {"type": "human", "id": "u-older", "content": "Wrong older ask"},
        {"type": "human", "id": "u-req-1",
         "content": "[context: user selected node deadbeef (topfd, COMPLETED)]\nCompare <A> & <B>"},
    ])
    try:
        async with store.database.write() as tx:
            seg = request_state.OpenSegment("r0", request_state.SegmentKind.USER, "2026-11-20T10:00:00Z")
            await agent_requests.transition(
                tx, "req-1", request_state.OpenRequest(seg, tid, "user", "u-req-1"), expect_rev=None,
            )
            row = await agent_requests.get(tx, "req-1")
            await agent_requests.transition(
                tx, "req-1", request_state.SegmentEnded(SegmentOutcome("waiting_background"), "2026-11-20T10:00:05Z"),
                expect_rev=row["rev"],
            )
            await wake_outbox.enqueue(
                tx, notice_id="n-obj-1", thread_id=tid, request_id="req-1", event="final",
                facts_json=json.dumps({
                    "event": "final", "job_id": "n-obj-1", "job_kind": "workflow",
                    "request_id": "req-1", "status": "COMPLETED", "is_last": True,
                }),
            )
        await wake_delivery.deliver_pending(store.database, client=client)
        assert len(client.created_msgs) == 1
        content = client.created_msgs[0]["content"]
        assert content.count("<objective>") == 1 and content.count("</objective>") == 1
        assert "<objective>\nCompare &lt;A&gt; &amp; &lt;B&gt;\n</objective>" in content
        assert "Wrong older ask" not in content

        async with store.database.write() as tx:
            r1 = await agent_requests.get(tx, "req-1")
            await agent_requests.transition(
                tx, "req-1",
                request_state.OpenSegment("r1", request_state.SegmentKind.WAKE, "2026-11-20T10:01:00Z"),
                expect_rev=r1["rev"],
            )
            r2 = await agent_requests.get(tx, "req-1")
            await agent_requests.transition(
                tx, "req-1", request_state.SegmentEnded(SegmentOutcome("reply_done"), "2026-11-20T10:01:05Z"),
                expect_rev=r2["rev"],
            )
            await wake_outbox.enqueue(
                tx, notice_id="n-rep-1", thread_id=tid, request_id="req-1", event="final",
                facts_json=json.dumps({
                    "event": "final", "job_id": "n-rep-1", "job_kind": "workflow",
                    "request_id": "req-1", "status": "COMPLETED", "is_last": True,
                }),
            )
        await wake_delivery.deliver_pending(store.database, client=client)
        assert len(client.created_msgs) == 2
        assert client.created_msgs[1]["content"].count("<objective>") == 0
    finally:
        await store.close()


class _ScriptedSpyModel(_SpyChatModel):
    """Spy model returning scripted AIMessages in order while recording prompts."""

    def __init__(self, replies: list[AIMessage]) -> None:
        super().__init__()
        self._replies = list(replies)

    async def ainvoke(self, messages: list[Any], _config: Any = None, **_kwargs: Any) -> AIMessage:
        self.calls.append(messages)
        return self._replies.pop(0)


async def _seed_turn_ctx_graph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replies: list[AIMessage], *, tools: list[Any] | None = None,
    tree_seq: list[str] | None = None,
) -> tuple[Any, _ScriptedSpyModel, Any]:
    from topdown_agent.agent import graph as graph_mod
    from topdown_agent.agent import permissions

    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    monkeypatch.setattr(request_scope, "get_job_store", lambda: store, raising=False)
    monkeypatch.setattr(state_db, "get_job_store", lambda: store, raising=False)
    monkeypatch.setattr(run_wake, "pending_for", lambda _tid: False)
    monkeypatch.setattr(hooks, "dispatch_turn_end", lambda *a, **k: None)
    monkeypatch.setattr(
        graph_mod, "decide", lambda *_a, **_kw: permissions.PermissionDecision("allow", "test"),
    )
    adapter = AgentAdapter(Mock(), Mock(), tmp_path)
    for name in (
        "build_recent_user_ops_block", "build_canvas_summary",
        "build_unresolved_failures_block", "build_background_jobs_block", "build_active_sweeps_block",
    ):
        setattr(adapter, name, AsyncMock(return_value=""))
    seq = list(tree_seq or [])
    adapter.build_tree_context_cached = AsyncMock(side_effect=(lambda *_a, **_kw: seq.pop(0) if seq else ""))
    adapter.get_workspace_for_thread = AsyncMock(return_value=None)
    model = _ScriptedSpyModel(replies)
    builder = build_agent_graph(model, tools or [], adapter, annotate_model=_SpyChatModel())
    compiled = request_scope.compile_agent_graph(builder, checkpointer=MemorySaver())
    return compiled, model, store


async def test_turn_block_persisted_and_no_change_no_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    @tool("find_tools")
    def find_tools_stub(query: str = "topfd") -> str:
        """Return unchanged observation JSON."""
        return json.dumps({"ok": True, "kind": "observation", "query": query})

    replies = [
        AIMessage(content="", tool_calls=[{"id": "tc-1", "name": "find_tools", "args": {"query": "topfd"}}]),
        AIMessage(content="All clear."),
    ]
    graph, model, store = await _seed_turn_ctx_graph(tmp_path, monkeypatch, replies, tools=[find_tools_stub])
    try:
        cfg = {"configurable": {"thread_id": str(uuid.uuid4()), "ui_lang": "en"}}
        await graph.ainvoke(
            {"messages": [HumanMessage(content="check status", id="u1")], "approval_mode": "auto"}, cfg,
        )
        assert len(model.calls) == 2
        assert turn_block.is_platform_context(model.calls[0][-1])
        assert not turn_block.is_platform_context(model.calls[1][-1])

        saved = (await graph.aget_state(cfg)).values["messages"]
        persisted = [m for m in saved if turn_block.is_platform_context(m)]
        assert len(persisted) == 1
        assert str(persisted[0].id or "").startswith("do-not-render-turn-ctx-")
    finally:
        await store.close()


async def test_adjacent_requests_strict_prefix_without_compaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    @tool("find_tools")
    def step_check(query: str = "topfd") -> str:
        """Return step observation JSON."""
        return json.dumps({"ok": True, "kind": "observation", "query": query})

    trees = ["nodes: [n1]\n", "nodes: [n1, n2]\n", "nodes: [n1, n2, n3]\n"]
    tree_idx = [0]

    class _AdvancingSpy(_ScriptedSpyModel):
        async def ainvoke(self, messages: list[Any], _config: Any = None, **_kwargs: Any) -> AIMessage:
            reply = await super().ainvoke(messages, _config, **_kwargs)
            if tree_idx[0] + 1 < len(trees):
                tree_idx[0] += 1
            return reply

    _g, _m, store = await _seed_turn_ctx_graph(tmp_path, monkeypatch, [], tools=[step_check])
    model = _AdvancingSpy([
        AIMessage(content="", tool_calls=[{"id": "tc-1", "name": "find_tools", "args": {"query": "topfd"}}]),
        AIMessage(content="Step 1 done."),
        AIMessage(content="Step 2 done."),
    ])
    adapter = AgentAdapter(Mock(), Mock(), tmp_path)
    for name in (
        "build_recent_user_ops_block",
        "build_unresolved_failures_block", "build_background_jobs_block", "build_active_sweeps_block",
    ):
        setattr(adapter, name, AsyncMock(return_value=""))
    adapter.build_canvas_summary = AsyncMock(side_effect=lambda *_a, **_kw: trees[tree_idx[0]])
    adapter.get_workspace_for_thread = AsyncMock(return_value=None)
    graph = request_scope.compile_agent_graph(
        build_agent_graph(model, [step_check], adapter, annotate_model=_SpyChatModel()),
        checkpointer=MemorySaver(),
    )
    try:
        cfg = {"configurable": {"thread_id": str(uuid.uuid4()), "ui_lang": "en"}}
        await graph.ainvoke({"messages": [HumanMessage(content="turn 1", id="u1")], "approval_mode": "auto"}, cfg)
        await graph.ainvoke({"messages": [HumanMessage(content="turn 2", id="u2")], "approval_mode": "auto"}, cfg)
        assert len(model.calls) == 3
        for prev, curr in zip(model.calls, model.calls[1:], strict=False):
            prev_sig = [(type(m).__name__, m.id, m.content) for m in prev]
            curr_sig = [(type(m).__name__, m.id, m.content) for m in curr[: len(prev)]]
            assert curr_sig == prev_sig
            delta_ctx = [m for m in curr[len(prev) :] if turn_block.is_platform_context(m)]
            assert len(delta_ctx) == 1
            assert "更新" in turn_block.platform_context_text(delta_ctx[0])
    finally:
        await store.close()


def test_no_change_no_block_and_incremental_diff() -> None:
    m1 = prompts.build_prompt_messages(
        {}, [HumanMessage(content="hi", id="u1")], workspace_root="/ws", canvas_summary="## Canvas\n- s1: a\n",
    )
    ctx1 = m1[-1]
    assert turn_block.is_platform_context(ctx1)
    assert "Workspace" in turn_block.platform_context_text(ctx1)
    assert "更新" not in turn_block.platform_context_text(ctx1)

    hist2 = [HumanMessage(content="hi", id="u1"), ctx1, AIMessage(content="ok", id="a1")]
    m2 = prompts.build_prompt_messages({}, hist2, workspace_root="/ws", canvas_summary="## Canvas\n- s1: b\n")
    ctx2 = m2[-1]
    assert turn_block.is_platform_context(ctx2) and ctx2 is not ctx1
    t2 = turn_block.platform_context_text(ctx2)
    assert "更新" in t2 and "Active Workflow" in t2
    assert "## Workspace" not in t2 and "## Session state" not in t2

    hist3 = hist2 + [ctx2, AIMessage(content="", id="a2", tool_calls=[{"id": "c1", "name": "t", "args": {}}]),
                     ToolMessage(content="res", tool_call_id="c1", id="tm1")]
    m3 = prompts.build_prompt_messages({}, hist3, workspace_root="/ws", canvas_summary="## Canvas\n- s1: b\n")
    assert m3[-1] is hist3[-1]

    hist4 = hist3 + [HumanMessage(content="next", id="u2")]
    m4 = prompts.build_prompt_messages({}, hist4, workspace_root="/ws", canvas_summary="")
    ctx4 = m4[-1]
    assert turn_block.is_platform_context(ctx4) and "本段当前为空" in turn_block.platform_context_text(ctx4)

    hist5 = hist4 + [ctx4, AIMessage(content="done", id="a3")]
    assert prompts.build_prompt_messages({}, hist5, workspace_root="/ws", canvas_summary="")[-1] is hist5[-1]


def test_post_compaction_reemits_all_sections_once() -> None:
    u1 = HumanMessage(content="hi", id="u1")
    ctx1 = prompts.build_prompt_messages({}, [u1], workspace_root="/ws", canvas_summary="## Canvas\n- s1: a\n")[-1]
    a1 = AIMessage(content="", id="a1", tool_calls=[{"id": "c1", "name": "export_job_context", "args": {}}])
    t1 = ToolMessage(content="X" * 3000, tool_call_id="c1", name="export_job_context", id="t1")

    masked_view = compaction.build_view([u1, ctx1, a1, t1], {"compaction": {"masked_until": "t1"}})
    rebuilt_mask = prompts.build_prompt_messages(
        {}, [*masked_view, HumanMessage(content="u2", id="u2")],
        workspace_root="/ws", canvas_summary="## Canvas\n- s1: a\n",
    )
    assert "## Workspace" in turn_block.platform_context_text(rebuilt_mask[-1])
    assert "## Active Workflow" in turn_block.platform_context_text(rebuilt_mask[-1])

    summary_view = compaction.build_view(
        [u1, ctx1, a1, t1, HumanMessage(content="u2", id="u2")],
        {"running_summary": {"summary": "sum", "summarized_ids": ["u1", ctx1.id, "a1", "t1"]}},
    )
    rebuilt_sum = prompts.build_prompt_messages(
        {}, summary_view, workspace_root="/ws", canvas_summary="## Canvas\n- s1: a\n",
    )
    assert "## Workspace" in turn_block.platform_context_text(rebuilt_sum[-1])
    assert "更新" not in turn_block.platform_context_text(rebuilt_sum[-1])


def test_turn_block_separate_block_after_human() -> None:
    from langchain_anthropic import ChatAnthropic

    view = prompts.build_prompt_messages(
        {}, [HumanMessage(content="user question", id="u1")], canvas_summary="## Canvas\n- s1: a\n",
    )
    assert isinstance(view[-2], HumanMessage) and not turn_block.is_platform_context(view[-2])
    assert turn_block.is_platform_context(view[-1])
    payload = ChatAnthropic(model="claude-sonnet-4-20250514", api_key="sk-ant-test")._get_request_payload(view)
    user_blocks = payload["messages"][-1]["content"]
    assert isinstance(user_blocks, list) and len(user_blocks) >= 2
    assert any("user question" in str(b) for b in user_blocks[:-1])
    assert turn_block.PLATFORM_CONTEXT_HEADER in str(user_blocks[-1])
    assert "user question" not in str(user_blocks[-1])


def test_turn_usage_and_compaction_exclude_platform_context() -> None:
    turn_ctx = prompts.build_prompt_messages({}, [HumanMessage(content="hi", id="u1")], workspace_root="/ws")[-1]
    assert compaction.is_user_message(turn_ctx) is False
    skill_msg = HumanMessage(content="skill", id="do-not-render-skill-1", additional_kwargs={"skill_invocation": "s"})
    usage_msgs = [
        HumanMessage(content="go", id="u1"), skill_msg, turn_ctx,
        AIMessage(content="a1", usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120}),
        ToolMessage(content="ok", tool_call_id="c1", name="t"),
        turn_ctx.model_copy(update={"id": "do-not-render-turn-ctx-2"}),
        AIMessage(content="a2", usage_metadata={"input_tokens": 140, "output_tokens": 40, "total_tokens": 180}),
    ]
    assert goal.turn_usage(usage_msgs) == (2, 300)
    dict_ctx = {"type": "human", "content": "ctx", "additional_kwargs": {"platform_context": {"v": 1, "items": []}}}
    assert goal.turn_usage([dict_ctx, usage_msgs[-1]]) == (1, 180)


async def test_finalize_and_annotate_skip_platform_context(monkeypatch: pytest.MonkeyPatch) -> None:
    turn_ctx = prompts.build_prompt_messages({}, [HumanMessage(content="hi", id="u1")], workspace_root="/ws")[-1]
    last_ai = AIMessage(content="Next, I will check files.")
    assert finalize._entered_on_human_turn(
        [HumanMessage(content="go"), ToolMessage(content="ok", tool_call_id="c1", name="t"), turn_ctx, last_ai],
        last_ai,
    ) is False
    assert finalize._entered_on_human_turn([HumanMessage(content="go"), turn_ctx, last_ai], last_ai) is True
    wake_msg = HumanMessage(
        content="wake", id=run_wake.notice_id("j1"),
        additional_kwargs={"system_event": {"v": 1, "kind": "run_wake", "mode": "report"}},
    )
    monkeypatch.setattr(continuation, "reply_check", lambda *_a: AIMessage(content="nudge"))
    fctx = Mock(messages=[wake_msg, turn_ctx, last_ai], last_ai=last_ai, lang="en")
    seg = Mock(fired_checks=set(), mark_check_fired=AsyncMock(return_value=True))
    assert await finalize._ordinary_reply_nudge({}, fctx, seg, False) is None
    nid = "12345678-1234-1234-1234-123456789abc"
    assert hk_annotate._extract_analyze_node_id(
        [HumanMessage(content=f"Please analyze the results (node ID: {nid})"), turn_ctx],
    ) == nid


async def test_graph_and_continuation_skip_platform_context(monkeypatch: pytest.MonkeyPatch) -> None:
    turn_ctx = prompts.build_prompt_messages({}, [HumanMessage(content="hi", id="u1")], workspace_root="/ws")[-1]
    nid = "12345678-1234-1234-1234-123456789abc"
    u_sel = HumanMessage(content=f"[context: user selected node {nid} (topfd, COMPLETED)]\nhi", id="u1")
    assert continuation.origin([u_sel, turn_ctx]) == ("u1", "hi")
    turn = [u_sel, AIMessage(content="x"), turn_ctx]
    assert continuation.turn_messages(turn) == turn
    assert _turn_inlined_chars([
        u_sel, ToolMessage(content="A" * 500, tool_call_id="c1", name="bash"),
        turn_ctx, ToolMessage(content="B" * 200, tool_call_id="c2", name="bash"),
    ]) == 700
    recorded_origin: list[str] = []
    monkeypatch.setattr(goal, "from_run", lambda _t, _w, origin_id, _cfg: recorded_origin.append(origin_id))
    gctx = reason_steps.SegCtx(
        thread_id="t1", approval_mode="auto", messages=[u_sel, turn_ctx], window_hint=None,
        is_new_user_turn=True, clear_denied={}, goal=None, ordinary=True, lang="en",
        context_all={}, session_id="s1", pending_approval=None, plan=None,
    )
    await reason_steps.ensure_goal_from_config(gctx, {"configurable": {"goal_objective": "Finish"}})
    assert recorded_origin == ["u1"]


async def test_regenerate_thread_title_excludes_platform_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    dict_ctx = {"type": "human", "content": "[平台上下文，非用户输入]",
                "additional_kwargs": {"platform_context": {"v": 1, "items": []}}}
    db_file = tmp_path / "cp.sqlite"
    db_file.write_text("", encoding="utf-8")
    seen_title_inputs: list[tuple[str, str]] = []

    async def _fake_generate(_model: Any, user_text: str, reply: str) -> str:
        seen_title_inputs.append((user_text, reply))
        return "Valid Title"

    monkeypatch.setattr(tm, "_checkpoints_db", lambda: db_file)
    monkeypatch.setattr(
        tm, "thread_messages_with_tip",
        AsyncMock(return_value=(None, [dict_ctx, {"type": "human", "content": "Analyze HeLa"},
                                       {"type": "ai", "content": "Done."}])),
    )
    monkeypatch.setattr(threads_api, "_title_model", lambda: object())
    monkeypatch.setattr(tt, "generate", _fake_generate)
    monkeypatch.setattr(tt, "write", AsyncMock())
    monkeypatch.setattr("topdown_agent.agent.hooks.thread_title.forget", lambda _tid: None)
    resp = await threads_api.regenerate_thread_title("t-title")
    assert resp.status_code == 200 and seen_title_inputs == [("Analyze HeLa", "Done.")]
    monkeypatch.setattr(
        tm, "thread_messages_with_tip",
        AsyncMock(return_value=(None, [dict_ctx, {"type": "ai", "content": "Done."}])),
    )
    assert (await threads_api.regenerate_thread_title("t-title")).status_code == 409


def test_overflow_trim_and_patch_args_strip_thinking_blocks() -> None:
    turn_ctx = prompts.build_prompt_messages({}, [HumanMessage(content="hi", id="u1")], workspace_root="/ws")[-1]
    ai_thk = AIMessage(
        id="ai-t",
        content=[{"type": "thinking", "thinking": "sec", "signature": "sig"},
                 {"type": "redacted_thinking", "data": "rd"}, {"type": "text", "text": "ans"}],
        tool_calls=[{"id": "tc-1", "name": "bash", "args": {"command": "ls"}}],
        additional_kwargs={"reasoning_content": "ds-r"},
    )
    patched = _patch_tool_call_args(ai_thk, "tc-1", {"command": "pwd"})
    assert patched.content == [{"type": "text", "text": "ans"}]
    assert patched.additional_kwargs["reasoning_content"] == "ds-r"
    trimmed = _trim_prompt_for_overflow([SystemMessage(content="sys"), HumanMessage(content="u1"), ai_thk, turn_ctx])
    assert sum(1 for m in trimmed if isinstance(m, SystemMessage)) == 1
    assert isinstance(trimmed[1], HumanMessage)
    ai_kept = next(m for m in trimmed if isinstance(m, AIMessage))
    assert not any(isinstance(b, dict) and b.get("type") in ("thinking", "redacted_thinking") for b in ai_kept.content)


async def test_continue_once_and_marked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    @tool("find_tools")
    def step_check(query: str = "topfd") -> str:
        """Return observation JSON."""
        return json.dumps({"ok": True, "kind": "observation", "query": query})

    replies = [
        AIMessage(content="Started."),
        AIMessage(content="", tool_calls=[{"id": "tc-w", "name": "find_tools", "args": {"query": "topfd"}}]),
        AIMessage(content="Continued."),
        AIMessage(content="Handled."),
    ]
    graph, model, store = await _seed_turn_ctx_graph(tmp_path, monkeypatch, replies, tools=[step_check])
    try:
        cfg = {"configurable": {"thread_id": str(uuid.uuid4()), "ui_lang": "zh"}}
        await graph.ainvoke({"messages": [HumanMessage(content="开始", id="u1")], "approval_mode": "auto"}, cfg)
        wake_msg = HumanMessage(
            content="[平台通知，非用户输入] 完成。", id=run_wake.notice_id("j-a7"),
            additional_kwargs={"system_event": {
                "v": 1, "kind": "run_wake", "request_id": "req-u1", "mode": "continue",
                "job_id": "j-a7", "job_kind": "workflow", "event": "final", "status": "COMPLETED", "is_last": True,
            }},
        )
        await graph.ainvoke({"messages": [wake_msg], "approval_mode": "auto"}, cfg)
        await graph.ainvoke({"messages": [HumanMessage(content="下一句", id="u2")], "approval_mode": "auto"}, cfg)
        directive = "本请求的后台作业已全部结束"
        hit_msgs = [m for m in model.calls[-1] if directive in turn_block.platform_context_text(m)]
        assert len(hit_msgs) == 1
        assert turn_block.is_platform_context(hit_msgs[0])
        assert turn_block.platform_context_text(hit_msgs[0]).startswith(turn_block.PLATFORM_CONTEXT_HEADER)
        assert str(hit_msgs[0].id or "").startswith("do-not-render-")
        assert compaction.is_user_message(hit_msgs[0]) is False
    finally:
        await store.close()



def _cleared_delta_text(kind: str) -> str:
    first = turn_block.build_platform_context_message([(kind, "body"), ("workspace", "ws")])
    prior = [HumanMessage(content="hi", id="u1"), first]
    delta = turn_block.diff_platform_context_message(prior, [("workspace", "ws")])
    assert delta is not None
    return turn_block.platform_context_text(delta)


def test_cleared_background_jobs_delta_states_facts_without_cancel_wording() -> None:
    text = _cleared_delta_text("background_jobs")
    assert "清空" not in text
    assert "已结束" in text and "当前没有" in text
    assert "## [更新] 后台作业" in text


def test_cleared_other_section_delta_uses_neutral_wording() -> None:
    text = _cleared_delta_text("preferences")
    assert "清空" not in text
    assert "本段当前为空" in text
    assert "## [更新] Preferences" in text


def test_cleared_delta_keeps_hash_manifest_shape() -> None:
    first = turn_block.build_platform_context_message([("background_jobs", "b"), ("workspace", "ws")])
    delta = turn_block.diff_platform_context_message([first], [("workspace", "ws")])
    items = turn_block.platform_context_meta(delta)["items"]
    assert items == [{"kind": "background_jobs", "sha256": "", "cleared": True}]


async def test_background_jobs_structured_metadata_tracks_active_and_ended_states(tmp_path: Path) -> None:
    store = await make_job_store(tmp_path)
    try:
        tid = "t-bg-structured"
        await seed_thread(store, tid, tmp_path)
        async with store.database.write() as tx:
            await tx.execute(
                "INSERT INTO agent_request "
                "(request_id, thread_id, state, opened_by, user_message_id, created_at, updated_at) "
                "VALUES ('req-bgm', ?, 'working', 'user', 'u-bgm', '2026-11-20T01:00:00Z', '2026-11-20T01:00:00Z')",
                (tid,),
            )
            for rid, sub in (("r-a", "2026-11-20T01:00:01Z"), ("r-b", "2026-11-20T01:00:02Z")):
                await tx.execute(
                    "INSERT INTO runs (run_id, kind, thread_id, request_id, panel, state, notify, submitted_at) "
                    "VALUES (?, 'bash', ?, 'req-bgm', NULL, 'RUNNING', 1, ?)",
                    (rid, tid, sub),
                )
        jm = Mock()
        jm._store = store
        adapter = AgentAdapter(jm, Mock(), tmp_path)
        u1 = HumanMessage(content="go", id="u-bgm")

        b1 = await adapter.build_background_jobs_block(tid)
        m1 = turn_block.diff_platform_context_message([u1], [("background_jobs", b1), ("workspace", "/ws")])
        assert m1 is not None
        ts1 = turn_block.platform_context_meta(m1).get("ts")
        assert isinstance(ts1, str) and datetime.fromisoformat(ts1.replace("Z", "+00:00")).tzinfo is not None
        bg1 = turn_block.background_jobs_meta(m1)
        assert set(bg1.get("active") or ()) == {"r-a", "r-b"} and bg1.get("ended") == {}

        await store.finish_run("r-a", aggregate_status="COMPLETED")
        b2 = await adapter.build_background_jobs_block(tid)
        m2 = turn_block.diff_platform_context_message(
            [u1, m1, AIMessage(content="ok")], [("background_jobs", b2), ("workspace", "/ws")],
        )
        assert m2 is not None
        assert turn_block.background_jobs_meta(m2) == {"active": ["r-b"], "ended": {"r-a": "COMPLETED"}}

        await store.finish_run("r-b", aggregate_status="FAILED")
        b3 = await adapter.build_background_jobs_block(tid)
        assert b3 == ""
        m3 = turn_block.diff_platform_context_message(
            [u1, m1, m2, AIMessage(content="ok2")], [("workspace", "/ws")],
        )
        assert m3 is not None
        assert turn_block.background_jobs_meta(m3) == {"active": [], "ended": {"r-b": "FAILED"}}
    finally:
        await store.close()


def test_diff_platform_context_without_adapter_snapshot_omits_background_jobs_meta() -> None:
    u1 = HumanMessage(content="hi", id="u-nosnap")
    m1 = prompts.build_prompt_messages(
        {}, [u1], background_jobs="## 后台作业\n- [bash] x (r-x) RUNNING",
    )[-1]
    assert turn_block.background_jobs_meta(m1) == {}
    delta = turn_block.diff_platform_context_message(
        [u1, m1, AIMessage(content="ok")], [("workspace", "/ws")],
    )
    assert delta is not None and turn_block.background_jobs_meta(delta) == {}


async def test_blocked_user_prompt_hook_does_not_leak_bg_snapshot_to_next_turn_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.agent import graph as graph_mod
    from topdown_agent.agent import permissions
    from topdown_agent.agent.request_state import SegmentKind

    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    monkeypatch.setattr(request_scope, "get_job_store", lambda: store, raising=False)
    monkeypatch.setattr(state_db, "get_job_store", lambda: store, raising=False)
    monkeypatch.setattr(run_wake, "pending_for", lambda _tid: False)
    monkeypatch.setattr(hooks, "dispatch_turn_end", lambda *a, **k: None)
    monkeypatch.setattr(graph_mod, "decide", lambda *_a, **_kw: permissions.PermissionDecision("allow", "test"))
    hooks.reset_hooks_for_tests()
    try:
        tid = str(uuid.uuid4())
        await seed_thread(store, tid, tmp_path)
        async with store.database.write() as tx:
            await tx.execute(
                "INSERT INTO runs (run_id, kind, thread_id, panel, state, notify, submitted_at) "
                "VALUES ('r-blk', 'bash', ?, NULL, 'RUNNING', 1, '2026-11-20T01:00:00Z')",
                (tid,),
            )
        jm = Mock()
        jm._store = store
        adapter = AgentAdapter(jm, Mock(), tmp_path)
        for name in (
            "build_tree_context_cached", "build_recent_user_ops_block",
            "build_canvas_summary", "build_unresolved_failures_block", "build_active_sweeps_block",
        ):
            setattr(adapter, name, AsyncMock(return_value=""))
        adapter.get_workspace_for_thread = AsyncMock(return_value=None)
        model = _ScriptedSpyModel([AIMessage(content="Allowed.")])
        builder = build_agent_graph(model, [], adapter, annotate_model=_SpyChatModel())
        compiled = request_scope.compile_agent_graph(builder, checkpointer=MemorySaver(), database=store.database)

        async def _block_gate(_ctx: Any) -> hooks.GateOutcome:
            return hooks.GateOutcome(block=True, reason="blocked by policy")

        hooks.register_gate(hooks.USER_PROMPT_SUBMIT, _block_gate)
        cfg = {"configurable": {"thread_id": tid, "ui_lang": "en"}}
        await compiled.ainvoke({"messages": [HumanMessage(content="blocked", id="u-blk")]}, cfg)
        assert model.calls == []

        seg = request_scope.Segment(tid, "seg-blk-direct", SegmentKind.USER, "continue", database=store.database)
        request_scope.segments.register(seg)
        try:
            cmd = await builder.nodes["reason"].runnable.afunc(
                {"messages": [HumanMessage(content="blocked-direct", id="u-blk-d")]}, cfg,
            )
            assert cmd.goto == "finalize"
            mid_msg = turn_block.diff_platform_context_message(
                [HumanMessage(content="mid", id="u-mid")],
                [("background_jobs", "## 后台作业\n- [bash] x (r-other) RUNNING"), ("workspace", "/ws")],
            )
            assert mid_msg is not None and turn_block.background_jobs_meta(mid_msg) == {}
            await builder.nodes["reason"].runnable.afunc(
                {"messages": [HumanMessage(content="blocked-direct-2", id="u-blk-d2")]}, cfg,
            )
        finally:
            request_scope.segments.remove(seg)
        next_msg = turn_block.diff_platform_context_message(
            [HumanMessage(content="next", id="u-next")],
            [("background_jobs", "## 后台作业\n- [bash] x (r-other) RUNNING"), ("workspace", "/ws")],
        )
        assert next_msg is not None and turn_block.background_jobs_meta(next_msg) == {}

        hooks.reset_hooks_for_tests()
        await compiled.ainvoke({"messages": [HumanMessage(content="allowed", id="u-ok")]}, cfg)
        assert len(model.calls) == 1
        bg = turn_block.background_jobs_meta(model.calls[0][-1])
        assert bg.get("active") == ["r-blk"] and bg.get("segment_id")
    finally:
        hooks.reset_hooks_for_tests()
        turn_block.set_background_jobs_snapshot(None, None)
        await store.close()
