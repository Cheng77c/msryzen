"""Anomaly detection, U-047 thresholds, attention card prompts, and ordinary round-brake removal."""
from __future__ import annotations

import asyncio
import inspect
import json
from datetime import UTC, datetime, timedelta
from typing import TypedDict
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import START, StateGraph

from tests.helpers import request_scope as test_request_scope
from tests.helpers.state import state_env
from topdown_agent.agent import adapter as adapter_mod
from topdown_agent.agent import anomaly, continuation, goal, hooks, reason_steps, request_scope, run_wake
from topdown_agent.agent.graph import build_agent_graph
from topdown_agent.agent.reason_steps import SegCtx
from topdown_agent.agent.request_state import ExitCode, SegmentExit, SegmentKind
from topdown_agent.agent.tools.file_ops import build_file_tools
from topdown_agent.obs.segment_row import SegmentCounters, SegmentOutcome, build_row, call_fingerprint
from topdown_agent.repos import agent_requests, agent_segments
from topdown_agent.runtime import thread_events
from topdown_agent.workspace.paths import PathContext, RootRef


def _receipt_counters(calls: list[tuple[str, dict, bool, str | None]]) -> SegmentCounters:
    counters = SegmentCounters()
    for tool, args, ok, code in calls:
        counters.add_tool_receipt(tool, args, ok=ok, error_code=code, failed=not ok)
    return counters


def _shadow_adapter(tmp_path):
    adp = adapter_mod.AgentAdapter(Mock(), Mock(), tmp_path)
    for name in (
        "build_tree_context_cached",
        "build_recent_user_ops_block",
        "build_canvas_summary",
        "build_unresolved_failures_block",
        "build_active_sweeps_block",
    ):
        setattr(adp, name, AsyncMock(return_value=""))
    root = tmp_path.resolve()
    adp.get_workspace_for_thread = AsyncMock(return_value=Mock(root=root))

    async def _path_context(thread_id: str, *, elevated_paths: tuple[str, ...] = ()) -> PathContext:
        return PathContext(thread_id, RootRef("ws", root), {"ws": root}, Mock(), elevated_paths)

    adp.path_context = _path_context
    return adp


class _Scripted:
    def __init__(self, replies):
        self._it = iter(replies)

    def bind_tools(self, *args, **kwargs):
        return self

    def bind(self, **kwargs):
        return self

    async def ainvoke(self, messages, config=None, **kwargs):
        return next(self._it, AIMessage(content="done"))


def test_shadow_mode_removed_and_u047_defaults_configured() -> None:
    from scripts.e2e.agent_driver import invariants

    assert not hasattr(anomaly, "SHADOW_MODE")
    assert "shadow" not in inspect.signature(anomaly.build_attention).parameters
    assert "shadow" not in inspect.signature(anomaly.flags_for).parameters
    defaults = anomaly.AnomalyThresholds()
    assert defaults == anomaly.AnomalyThresholds(
        repeated_call=4,
        ping_pong=6,
        no_progress_minutes=30.0,
        long_segment_minutes=120.0,
        wake_idle=3,
        token_heavy=35_000_000,
        context_pressure=2,
        model_unavailable=3,
    )
    for kind in (
        "repeated_call",
        "ping_pong",
        "no_progress",
        "wake_idle",
        "long_segment",
        "token_heavy",
        "disk_scratch_over",
        "disk_state_over",
        "disk_volume_low",
        "context_pressure",
        "model_unavailable",
        "step_limit",
    ):
        assert anomaly.flags_for([anomaly.Anomaly(kind=kind, value=1)]) == [kind]
        assert invariants._ID.fullmatch(kind)


def test_repeated_call_triggers_at_threshold_and_across_segments() -> None:
    t0 = datetime(2026, 5, 1, 12, 0, tzinfo=UTC)
    fp = call_fingerprint("read_file", {"file_path": "/ws/a.tsv"}, ok=True)
    assert fp == call_fingerprint("read_file", {"file_path": "/ws/a.tsv"}, ok=True, error_code=None)
    assert fp != call_fingerprint("read_file", {"file_path": "/ws/b.tsv"}, ok=True)

    three = _receipt_counters([("read_file", {"file_path": "/ws/a.tsv"}, True, None)] * 3)
    assert anomaly.detect(three, anomaly.SegmentContext(started_at=t0, now=t0)) == []

    four = _receipt_counters([("read_file", {"file_path": "/ws/a.tsv"}, True, None)] * 4)
    hits = anomaly.detect(four, anomaly.SegmentContext(started_at=t0, now=t0))
    assert anomaly.flags_for(hits) == ["repeated_call"]

    two = _receipt_counters([("read_file", {"file_path": "/ws/a.tsv"}, True, None)] * 2)
    prior = (anomaly.SegmentRecord(max_repeat_call=2, repeat_fingerprint=fp),)
    cross_hits = anomaly.detect(two, anomaly.SegmentContext(prior_segments=prior))
    assert anomaly.flags_for(cross_hits) == ["repeated_call"]


def test_ping_pong_requires_six_full_alternating_cycles() -> None:
    a = ("read_file", {"file_path": "/ws/a.tsv"}, True, None)
    b = ("read_file", {"file_path": "/ws/b.tsv"}, True, None)

    th = anomaly.AnomalyThresholds(repeated_call=10)
    five_cycles = _receipt_counters([a, b] * 5)
    assert anomaly.detect(five_cycles, thresholds=th) == []

    same_call = _receipt_counters([a, a] * 6)
    kinds_same = {hit.kind for hit in anomaly.detect(same_call)}
    assert "ping_pong" not in kinds_same and "repeated_call" in kinds_same

    six_cycles = _receipt_counters([a, b] * 6)
    assert anomaly.flags_for(anomaly.detect(six_cycles, thresholds=th)) == ["ping_pong"]


def test_no_progress_and_long_segment_use_injected_clocks() -> None:
    t0 = datetime(2026, 5, 1, 10, 0, tzinfo=UTC)
    counters = SegmentCounters(last_progress_at=t0)
    assert anomaly.detect(counters, anomaly.SegmentContext(started_at=t0, now=t0 + timedelta(minutes=25))) == []

    hits = anomaly.detect(counters, anomaly.SegmentContext(started_at=t0, now=t0 + timedelta(minutes=31)))
    assert anomaly.flags_for(hits) == ["no_progress"]

    below_u047 = SegmentCounters(last_progress_at=t0 + timedelta(minutes=110))
    assert anomaly.detect(below_u047, anomaly.SegmentContext(started_at=t0, now=t0 + timedelta(minutes=119))) == []

    counters_fresh = SegmentCounters(last_progress_at=t0 + timedelta(minutes=110))
    timeout_hits = anomaly.detect(
        counters_fresh, anomaly.SegmentContext(started_at=t0, now=t0 + timedelta(minutes=125))
    )
    assert anomaly.flags_for(timeout_hits) == ["long_segment"]


def _subagent_row(run_id: str, inp: int, out: int) -> dict[str, str]:
    return {"run_id": run_id, "metadata_json": json.dumps({"usage": {"input_tokens": inp, "output_tokens": out}})}


@pytest.mark.parametrize(
    ("ctx", "counters", "expected"),
    [
        (
            anomaly.SegmentContext(
                segment_kind=SegmentKind.WAKE,
                exit=SegmentExit.REPLY_DONE,
                prior_segments=(
                    anomaly.SegmentRecord(segment_kind="wake", exit="reply_done"),
                    anomaly.SegmentRecord(segment_kind="wake", exit="reply_done"),
                ),
            ),
            SegmentCounters(),
            ["wake_idle"],
        ),
        (
            anomaly.SegmentContext(
                segment_kind=SegmentKind.WAKE,
                exit=SegmentExit.REPLY_DONE,
                submitted_run_ids=("job-1",),
                prior_segments=(
                    anomaly.SegmentRecord(segment_kind="wake", exit="reply_done"),
                    anomaly.SegmentRecord(segment_kind="wake", exit="reply_done"),
                ),
            ),
            SegmentCounters(),
            [],
        ),
        (
            anomaly.SegmentContext(
                segment_kind=SegmentKind.USER,
                exit=SegmentExit.ERROR,
                exit_code="LLM_RATE_LIMIT",
                prior_segments=(
                    anomaly.SegmentRecord(segment_kind="user", exit="error", exit_code="LLM_CONNECTION"),
                    anomaly.SegmentRecord(segment_kind="wake", exit="error", exit_code="LLM_UPSTREAM"),
                ),
            ),
            SegmentCounters(),
            ["model_unavailable"],
        ),
        (
            anomaly.SegmentContext(
                segment_kind=SegmentKind.USER,
                exit=SegmentExit.ERROR,
                exit_code="EXCEPTION:RuntimeError",
                prior_segments=(
                    anomaly.SegmentRecord(segment_kind="user", exit="error", exit_code="LLM_CONNECTION"),
                    anomaly.SegmentRecord(segment_kind="wake", exit="error", exit_code="LLM_UPSTREAM"),
                ),
            ),
            SegmentCounters(),
            [],
        ),
        (
            anomaly.SegmentContext(exit=SegmentExit.LIMIT, exit_code=ExitCode.RECURSION_LIMIT),
            SegmentCounters(),
            ["step_limit"],
        ),
        (
            anomaly.SegmentContext(),
            SegmentCounters(stage3_compactions=2),
            ["context_pressure"],
        ),
        (
            anomaly.SegmentContext(
                subagent_tokens=anomaly.subagent_tokens_from_runs(
                    [_subagent_row("sub-1", 9_000_000, 1_000_000), _subagent_row("sub-1", 9_000_000, 1_000_000)]
                ),
                prior_segments=(anomaly.SegmentRecord(input_tokens=5_000_000, output_tokens=500_000),),
            ),
            SegmentCounters(input_tokens=400_000, output_tokens=200_000),
            [],
        ),
        (
            anomaly.SegmentContext(
                subagent_tokens=anomaly.subagent_tokens_from_runs(
                    [_subagent_row("sub-1", 20_000_000, 5_000_000), _subagent_row("sub-1", 20_000_000, 5_000_000)]
                ),
                prior_segments=(anomaly.SegmentRecord(input_tokens=9_000_000, output_tokens=500_000),),
            ),
            SegmentCounters(input_tokens=400_000, output_tokens=200_000),
            ["token_heavy"],
        ),
        (
            anomaly.SegmentContext(
                disk_events=(
                    anomaly.DiskEvent(kind="disk_scratch_over", scope="thread", used_bytes=25, limit_bytes=20),
                ),
            ),
            SegmentCounters(),
            ["disk_scratch_over"],
        ),
    ],
)
def test_cross_segment_stage3_subagent_and_disk_signals(
    ctx: anomaly.SegmentContext, counters: SegmentCounters, expected: list[str]
) -> None:
    assert anomaly.flags_for(anomaly.detect(counters, ctx)) == expected


def test_attention_payload_emits_immediately_and_enforces_doubling_rule() -> None:
    hit = anomaly.Anomaly(kind="repeated_call", value=4, threshold=4)
    first = anomaly.build_attention(hit, attention_id="att-1")
    assert first == {
        "id": "att-1",
        "source": "chat",
        "kind": "repeated_call",
        "facts": {"value": 4, "threshold": 4},
        "actions": ["dismiss", "stop"],
    }

    seven = anomaly.Anomaly(kind="repeated_call", value=7, threshold=4)
    assert anomaly.build_attention(seven, attention_id="att-2", previous=first) is None

    eight = anomaly.Anomaly(kind="repeated_call", value=8, threshold=4)
    second = anomaly.build_attention(eight, attention_id="att-3", previous=first)
    assert second is not None and second["facts"]["value"] == 8


async def test_graph_anomaly_prompt_emits_attention_and_segment_not_stopped(
    tmp_path, monkeypatch
) -> None:
    state_env(monkeypatch, tmp_path)
    monkeypatch.setattr(hooks, "dispatch_turn_end", lambda *args, **kwargs: None)
    monkeypatch.setattr(run_wake, "pending_for", lambda _tid: False)
    set_calls: list[dict | None] = []
    published: list[tuple[str, str]] = []
    orig_set = agent_requests.set_attention
    orig_publish = thread_events.publish

    async def spy_attention(tx, req_id, payload):
        set_calls.append(payload)
        return await orig_set(tx, req_id, payload)

    def spy_publish(thread_id: str, topic: str) -> int:
        published.append((thread_id, topic))
        return orig_publish(thread_id, topic)

    monkeypatch.setattr(agent_requests, "set_attention", spy_attention)
    monkeypatch.setattr(thread_events, "publish", spy_publish)
    (tmp_path / "a.txt").write_text("alpha\n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("beta\n", encoding="utf-8")

    def read_call(fname: str, cid: str) -> AIMessage:
        return AIMessage(content="", tool_calls=[{"name": "read_file", "args": {"file_path": fname}, "id": cid}])

    ping_pong = [read_call("a.txt" if i % 2 == 0 else "b.txt", f"pp-{i}") for i in range(12)]
    repeats = [read_call("./a.txt", f"rp-{i}") for i in range(4)]
    model = _Scripted([*ping_pong, *repeats, AIMessage(content="finished without stop")])
    adp = _shadow_adapter(tmp_path)
    compiled = test_request_scope.compile_test_graph(
        build_agent_graph(model, build_file_tools(adp), adp),
        checkpointer=MemorySaver(),
    )

    t0 = datetime(2026, 5, 1, 9, 0, tzinfo=UTC)
    times = [t0, t0 + timedelta(hours=2)]

    class _Clock:
        fromisoformat = datetime.fromisoformat

        @staticmethod
        def now(_tz=None):
            return times.pop(0) if times else t0 + timedelta(hours=2)

    monkeypatch.setattr(request_scope, "datetime", _Clock)
    monkeypatch.setattr(anomaly, "utc_now", lambda: t0 + timedelta(hours=2))
    res = await compiled.ainvoke(
        {"messages": [HumanMessage(content="Read inputs.", id="u-prompt")], "approval_mode": "auto"},
        {"configurable": {"thread_id": "t-prompt", "ui_lang": "en"}, "recursion_limit": 80},
    )
    assert res["messages"][-1].content == "finished without stop"
    assert "__interrupt__" not in res
    assert set_calls and ("t-prompt", "request") in published

    db = test_request_scope.database_for(compiled.checkpointer)
    async with db.read() as conn:
        req = await agent_requests.get(conn, "req-u-prompt")
        (row,) = await agent_segments.for_request(conn, "req-u-prompt")
    assert req is not None and req["attention_json"] is not None
    att = json.loads(req["attention_json"])
    assert att["source"] == "chat" and att["actions"] == ["dismiss", "stop"]
    assert row["exit"] == "reply_done"
    assert {"ping_pong", "repeated_call", "no_progress", "long_segment"} <= set(json.loads(row["anomaly_flags_json"]))


@pytest.mark.parametrize("via_error", [True, False], ids=["on_chain_error", "exit_hint"])
async def test_request_scope_close_evaluates_exit_hint_and_on_chain_error(
    tmp_path, monkeypatch, via_error: bool
) -> None:
    state_env(monkeypatch, tmp_path)
    saver = MemorySaver()
    db = test_request_scope.database_for(saver)

    class _S(TypedDict):
        messages: list

    async def node(_state, config):
        if not via_error:
            request_scope.segments.current(config).exit_hint = SegmentOutcome(SegmentExit.LIMIT, ExitCode.STEP_BUDGET)
        return {}

    builder = StateGraph(_S)
    builder.add_node("step", node)
    builder.add_edge(START, "step")
    if via_error:
        builder.add_edge("step", "step")
    compiled = request_scope.compile_agent_graph(builder, checkpointer=saver, database=db)

    cfg = {"configurable": {"thread_id": f"t-close-{via_error}"}, "recursion_limit": 2}
    if via_error:
        with pytest.raises(GraphRecursionError):
            await compiled.ainvoke({"messages": [HumanMessage(content="Go", id="u-err")]}, cfg)
    else:
        await compiled.ainvoke({"messages": [HumanMessage(content="Go", id="u-err")]}, cfg)

    async with db.read() as conn:
        req = await agent_requests.get(conn, "req-u-err")
        (seg_row,) = await agent_segments.for_request(conn, "req-u-err")
    assert json.loads(seg_row["anomaly_flags_json"]) == ["step_limit"]
    assert req is not None and json.loads(req["attention_json"])["kind"] == "step_limit"


def test_stage3_compaction_counters_wire_cooldown_bypass_and_overflow_trim(monkeypatch) -> None:
    from topdown_agent.agent import compaction, graph

    seg = request_scope.Segment("t-s3", "run-s3", SegmentKind.USER, "continue")
    request_scope.segments.register(seg)
    try:
        compaction.clear_cooldowns()
        compaction.set_cooldown("t-s3")
        assert graph._try_bypass_cooldown("t-s3") is True
        assert seg.counters.stage3_compactions == 1

        trimmed = graph._trim_for_overflow(
            [HumanMessage(content="1"), AIMessage(content="2"), AIMessage(content="3"), HumanMessage(content="4")],
            "t-s3",
        )
        assert len(trimmed) < 4
        assert seg.counters.stage3_compactions == 2
        assert anomaly.flags_for(anomaly.detect(seg.counters)) == ["context_pressure"]
    finally:
        compaction.clear_cooldowns()
        request_scope.segments.remove(seg)


def test_subagent_tokens_absent_and_segment_row_unbroken() -> None:
    assert anomaly.subagent_tokens_from_runs([]) == 0
    assert anomaly.subagent_tokens_from_runs([{"run_id": "r1", "metadata_json": "{}"}]) == 0
    seg = Mock(
        run_id="r1",
        request_id="req-1",
        thread_id="t1",
        kind="user",
        mode="continue",
        started_at=datetime(2026, 5, 1, tzinfo=UTC),
        counters=SegmentCounters(anomaly_flags=["no_progress"]),
    )
    row = build_row(seg, SegmentOutcome("reply_done"))
    assert json.loads(row["anomaly_flags_json"]) == ["no_progress"]


def test_compute_brake_ignores_ordinary_thread_and_removes_old_symbols(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(goal, "TURN_ROUND_LIMIT", 2)
    state_env(monkeypatch, tmp_path)
    assert not hasattr(continuation, "progress_round_brake")
    assert not hasattr(goal, "TURN_TOTAL_ROUNDS")

    msgs: list = [HumanMessage(content="go", id="u1")]
    for i in range(3):
        msgs.append(
            AIMessage(
                content="",
                id=f"a{i}",
                tool_calls=[{"name": "read_file", "args": {"file_path": f"{i}.txt"}, "id": f"c{i}"}],
            )
        )
    ctx = SegCtx(
        thread_id="t-ord",
        approval_mode="auto",
        messages=msgs,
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
        plan_tool_enabled=False,
    )
    seg = request_scope.Segment("t-ord", "run-1", SegmentKind.USER, "continue", start_step=0)
    request_scope.segments.register(seg)
    try:
        cfg = {"recursion_limit": 80, "metadata": {"langgraph_step": 1}, "configurable": {"thread_id": "t-ord"}}
        assert asyncio.run(reason_steps.compute_brake(ctx, cfg)) is None
    finally:
        request_scope.segments.remove(seg)


async def test_sqlite_row_history_loads_across_segments_and_subagents(tmp_path) -> None:
    from topdown_agent.db.bootstrap import open_state

    t0 = datetime(2026, 5, 1, 10, 0, tzinfo=UTC)
    fp = call_fingerprint("read_file", {"file_path": "/ws/a.tsv"}, ok=True)
    async with await open_state(tmp_path) as db:
        async with db.write() as tx:
            await agent_requests.insert(
                tx,
                {
                    "request_id": "req-multi",
                    "thread_id": "t-multi",
                    "opened_by": "user",
                    "user_message_id": "msg-1",
                    "state": "working",
                },
            )
            seg1 = request_scope.Segment(
                "t-multi",
                "run-1",
                SegmentKind.USER,
                "continue",
                request_id="req-multi",
                started_at=t0,
                counters=SegmentCounters(
                    max_repeat_call=2,
                    repeat_fingerprint=fp,
                    input_tokens=5_000_000,
                    output_tokens=500_000,
                ),
            )
            await agent_segments.insert(tx, build_row(seg1, SegmentOutcome("waiting_background"), ended_at=t0))
            await tx.execute(
                "INSERT INTO runs (run_id, kind, thread_id, request_id, state, submitted_at, metadata_json) "
                "VALUES (?, 'subagent', ?, ?, 'COMPLETED', ?, ?)",
                (
                    "sub-1",
                    "t-multi",
                    "req-multi",
                    t0.isoformat(),
                    json.dumps({"usage": {"input_tokens": 25_000_000, "output_tokens": 5_000_000}}),
                ),
            )

        counters2 = _receipt_counters([("read_file", {"file_path": "/ws/a.tsv"}, True, None)] * 2)
        counters2.input_tokens = 400_000
        counters2.output_tokens = 200_000
        seg2 = request_scope.Segment(
            "t-multi",
            "run-2",
            SegmentKind.WAKE,
            "continue",
            request_id="req-multi",
            started_at=t0,
            counters=counters2,
        )
        await anomaly.evaluate_segment_end(
            db, seg2, SegmentOutcome(SegmentExit.REPLY_DONE), ended_at=t0 + timedelta(minutes=1)
        )
    assert set(seg2.counters.anomaly_flags) == {"repeated_call", "token_heavy"}
    assert (
        anomaly.subagent_tokens_from_runs([{"run_id": "bad", "metadata_json": '{"usage": {"input_tokens": "oops"}}'}])
        == 0
    )


def test_wake_idle_matches_any_identical_consecutive_exit_without_submissions() -> None:
    waiting = anomaly.SegmentContext(
        segment_kind=SegmentKind.WAKE,
        exit=SegmentExit.WAITING_USER,
        prior_segments=(
            anomaly.SegmentRecord(segment_kind="wake", exit="waiting_user"),
            anomaly.SegmentRecord(segment_kind="wake", exit="waiting_user"),
        ),
    )
    assert anomaly.flags_for(anomaly.detect(SegmentCounters(), waiting)) == ["wake_idle"]

    mixed = anomaly.SegmentContext(
        segment_kind=SegmentKind.WAKE,
        exit=SegmentExit.WAITING_USER,
        prior_segments=(
            anomaly.SegmentRecord(segment_kind="wake", exit="reply_done"),
            anomaly.SegmentRecord(segment_kind="wake", exit="waiting_user"),
        ),
    )
    assert anomaly.detect(SegmentCounters(), mixed) == []


async def test_close_writes_segment_row_and_reraises_when_anomaly_detection_fails(
    tmp_path, monkeypatch, caplog
) -> None:
    from topdown_agent.db.bootstrap import open_state

    state_env(monkeypatch, tmp_path)
    saver = MemorySaver()

    class _S(TypedDict):
        messages: list

    async with await open_state(tmp_path) as db:
        async def failing_node(_state):
            # Trigger a real SQLite failure inside anomaly._load_request_history without touching agent_segment.
            async with db.write() as tx:
                await tx.execute("DROP TABLE runs")
            raise RuntimeError("graph boom")

        builder = StateGraph(_S)
        builder.add_node("step", failing_node)
        builder.add_edge(START, "step")
        compiled = request_scope.compile_agent_graph(builder, checkpointer=saver, database=db)

        caplog.set_level("ERROR", logger="topdown_agent.agent.anomaly")
        with pytest.raises(RuntimeError, match="graph boom"):
            await compiled.ainvoke(
                {"messages": [HumanMessage(content="Go", id="u-close-err")]},
                {"configurable": {"thread_id": "t-close-err"}, "recursion_limit": 10},
            )

        async with db.read() as conn:
            (seg_row,) = await agent_segments.for_request(conn, "req-u-close-err")
    assert seg_row["exit"] == "error"
    assert seg_row["exit_code"] == "EXCEPTION:RuntimeError"
    assert "Anomaly detection failed" in caplog.text
    assert "no such table: runs" in caplog.text


async def test_evaluate_batch_is_fail_open_inside_real_tools_node(tmp_path, monkeypatch, caplog) -> None:
    state_env(monkeypatch, tmp_path)
    monkeypatch.setattr(hooks, "dispatch_turn_end", lambda *args, **kwargs: None)
    monkeypatch.setattr(run_wake, "pending_for", lambda _tid: False)
    (tmp_path / "a.txt").write_text("alpha\n", encoding="utf-8")

    async def broken_for_request(_conn, _request_id):
        raise RuntimeError("segment query failed")

    monkeypatch.setattr(agent_segments, "for_request", broken_for_request)
    model = _Scripted(
        [
            AIMessage(content="", tool_calls=[{"name": "read_file", "args": {"file_path": "a.txt"}, "id": "r-1"}]),
            AIMessage(content="finished cleanly"),
        ]
    )
    adp = _shadow_adapter(tmp_path)
    compiled = test_request_scope.compile_test_graph(
        build_agent_graph(model, build_file_tools(adp), adp),
        checkpointer=MemorySaver(),
    )
    caplog.set_level("ERROR", logger="topdown_agent.agent.anomaly")
    res = await compiled.ainvoke(
        {"messages": [HumanMessage(content="Read a.txt", id="u-batch-err")], "approval_mode": "auto"},
        {"configurable": {"thread_id": "t-batch-err", "ui_lang": "en"}, "recursion_limit": 20},
    )
    assert res["messages"][-1].content == "finished cleanly"
    assert "Anomaly detection failed" in caplog.text


def test_disk_event_carries_incomplete_suggested_actions_and_volume_fields() -> None:
    scratch_ev = anomaly.DiskEvent(
        kind="disk_scratch_over",
        scope=".msryzen/scratch/t1",
        used_bytes=250,
        limit_bytes=100,
        top=({"path": "big.bin", "bytes": 250},),
        incomplete=True,
        suggested_actions=("Remove temporary files.",),
    )
    scratch_hits = anomaly.detect(SegmentCounters(), anomaly.SegmentContext(disk_events=(scratch_ev,)))
    assert len(scratch_hits) == 1
    scratch_payload = anomaly.build_attention(scratch_hits[0], attention_id="att-disk-1")
    assert scratch_payload is not None
    assert scratch_payload["actions"] == ["dismiss", "stop"]
    assert scratch_payload["facts"] == {
        "scope": ".msryzen/scratch/t1",
        "used_bytes": 250,
        "limit_bytes": 100,
        "top": [{"path": "big.bin", "bytes": 250}],
        "incomplete": True,
        "suggested_actions": ["Remove temporary files."],
        "value": 250,
        "threshold": 100,
    }

    vol_ev = anomaly.DiskEvent(
        kind="disk_volume_low",
        scope="volume",
        used_bytes=95 << 30,
        limit_bytes=20 << 30,
        free_bytes=5 << 30,
        total_bytes=100 << 30,
        suggested_actions=("Free disk space.",),
    )
    vol_hits = anomaly.detect(SegmentCounters(), anomaly.SegmentContext(disk_events=(vol_ev,)))
    assert len(vol_hits) == 1
    vol_payload = anomaly.build_attention(vol_hits[0], attention_id="att-disk-2")
    assert vol_payload is not None
    assert vol_payload["facts"]["free_bytes"] == 5 << 30
    assert vol_payload["facts"]["total_bytes"] == 100 << 30
    assert vol_payload["facts"]["value"] == 5 << 30


def _volume_low_hit(free_bytes: int, total_bytes: int = 100 << 30) -> anomaly.Anomaly:
    ev = anomaly.DiskEvent(
        kind="disk_volume_low",
        scope="volume",
        used_bytes=total_bytes - free_bytes,
        limit_bytes=20 << 30,
        free_bytes=free_bytes,
        total_bytes=total_bytes,
    )
    return anomaly.detect(SegmentCounters(), anomaly.SegmentContext(disk_events=(ev,)))[0]


def test_disk_volume_low_alerts_on_drop_and_suppresses_recovery() -> None:
    att_10g = anomaly.build_attention(_volume_low_hit(10 << 30), attention_id="att-vol-10g")
    assert att_10g is not None

    att_2g = anomaly.build_attention(
        _volume_low_hit(2 << 30), attention_id="att-vol-2g", previous=att_10g,
    )
    assert att_2g is not None and att_2g["facts"]["free_bytes"] == (2 << 30)

    att_5g = anomaly.build_attention(_volume_low_hit(5 << 30), attention_id="att-vol-5g")
    assert att_5g is not None

    att_12g = anomaly.build_attention(
        _volume_low_hit(12 << 30), attention_id="att-vol-12g", previous=att_5g,
    )
    assert att_12g is None


async def test_evaluate_batch_prompt_publishes_request_event_and_does_not_stop(
    tmp_path, monkeypatch
) -> None:
    from topdown_agent.db.bootstrap import open_state

    monkeypatch.delenv("LLM_API_KEY", raising=False)
    t0 = datetime(2026, 5, 1, 10, 0, tzinfo=UTC)
    counters = _receipt_counters([("read_file", {"file_path": "/ws/a.tsv"}, True, None)] * 4)
    sub = thread_events.subscribe()
    try:
        async with await open_state(tmp_path) as db:
            async with db.write() as tx:
                await agent_requests.insert(
                    tx,
                    {
                        "request_id": "req-batch",
                        "thread_id": "t-batch",
                        "opened_by": "user",
                        "user_message_id": "msg-batch",
                        "state": "working",
                    },
                )
            seg = request_scope.Segment(
                "t-batch", "run-batch", SegmentKind.USER, "continue",
                request_id="req-batch", started_at=t0, counters=counters, database=db,
            )
            hits = await anomaly.evaluate_batch(seg, now=t0)
            assert [hit.kind for hit in hits] == ["repeated_call"]
            assert seg.counters.anomaly_flags == ["repeated_call"]
            ev = await asyncio.wait_for(anext(sub), timeout=1.0)
            assert (ev.thread_id, ev.topic) == ("t-batch", "request")

            async with db.read() as conn:
                req = await agent_requests.get(conn, "req-batch")
            assert req is not None
            att = json.loads(req["attention_json"])
            assert (att["source"], att["kind"], att["actions"]) == ("chat", "repeated_call", ["dismiss", "stop"])
            assert att["facts"] == {"value": 4, "threshold": 4}

            counters.add_tool_receipt("read_file", {"file_path": "/ws/a.tsv"}, ok=True, error_code=None, failed=False)
            await anomaly.evaluate_batch(seg, now=t0)
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(anext(sub), timeout=0.05)

            for _ in range(3):
                counters.add_tool_receipt(
                    "read_file", {"file_path": "/ws/a.tsv"}, ok=True, error_code=None, failed=False
                )
            await anomaly.evaluate_batch(seg, now=t0)
            ev2 = await asyncio.wait_for(anext(sub), timeout=1.0)
            assert (ev2.thread_id, ev2.topic) == ("t-batch", "request")
            async with db.read() as conn:
                req2 = await agent_requests.get(conn, "req-batch")
            assert json.loads(req2["attention_json"])["facts"]["value"] == 8
    finally:
        await sub.aclose()


async def test_evaluate_batch_and_segment_end_read_env_thresholds_without_llm_key(
    tmp_path, monkeypatch
) -> None:
    from topdown_agent.db.bootstrap import open_state

    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setenv("STUDIO_ANOMALY_REPEATED_CALL", "2")
    monkeypatch.setenv("STUDIO_ANOMALY_LONG_SEGMENT_MINUTES", "10")
    t0 = datetime(2026, 5, 1, 10, 0, tzinfo=UTC)
    counters = _receipt_counters([("read_file", {"file_path": "/ws/a.tsv"}, True, None)] * 2)
    assert anomaly.detect(counters, anomaly.SegmentContext(started_at=t0, now=t0 + timedelta(minutes=11))) == []

    async with await open_state(tmp_path) as db:
        async with db.write() as tx:
            await agent_requests.insert(
                tx,
                {
                    "request_id": "req-env",
                    "thread_id": "t-env",
                    "opened_by": "user",
                    "user_message_id": "msg-env",
                    "state": "working",
                },
            )
        seg = request_scope.Segment(
            "t-env", "run-env", SegmentKind.USER, "continue",
            request_id="req-env", started_at=t0, counters=counters, database=db,
        )
        batch_hits = await anomaly.evaluate_batch(seg, now=t0)
        assert [h.kind for h in batch_hits] == ["repeated_call"]
        counters.last_progress_at = t0 + timedelta(minutes=5)
        att = await anomaly.evaluate_segment_end(
            db, seg, SegmentOutcome(SegmentExit.REPLY_DONE), ended_at=t0 + timedelta(minutes=11)
        )
        assert att is not None and att["kind"] == "long_segment" and att["facts"]["threshold"] == 10.0


def test_next_attention_tracks_prompted_values_independently_per_kind() -> None:
    rc4 = anomaly.Anomaly("repeated_call", value=4, threshold=4)
    rc8 = anomaly.Anomaly("repeated_call", value=8, threshold=4)
    np31 = anomaly.Anomaly("no_progress", value=31.0, threshold=30.0)
    np32 = anomaly.Anomaly("no_progress", value=32.0, threshold=30.0)
    np33 = anomaly.Anomaly("no_progress", value=33.0, threshold=30.0)
    np34 = anomaly.Anomaly("no_progress", value=34.0, threshold=30.0)
    np35 = anomaly.Anomaly("no_progress", value=35.0, threshold=30.0)

    a1 = anomaly.next_attention([rc4, np31])
    assert a1 is not None and a1["kind"] == "repeated_call"
    a2 = anomaly.next_attention([rc4, np32], json.dumps(a1))
    assert a2 is not None and a2["kind"] == "no_progress"
    assert anomaly.next_attention([rc4, np33], json.dumps(a2)) is None

    a4 = anomaly.next_attention([rc8, np34], json.dumps(a2))
    assert a4 is not None and a4["kind"] == "repeated_call" and a4["facts"]["value"] == 8
    assert anomaly.next_attention([rc8, np35], json.dumps(a4)) is None


async def test_ping_pong_with_repeated_call_prompts_each_kind_once_without_oscillation(
    tmp_path, monkeypatch
) -> None:
    from topdown_agent.db.bootstrap import open_state

    published: list[tuple[str, str]] = []
    orig_publish = thread_events.publish
    monkeypatch.setattr(
        thread_events, "publish", lambda tid, topic: published.append((tid, topic)) or orig_publish(tid, topic)
    )

    t0 = datetime(2026, 5, 1, 10, 0, tzinfo=UTC)
    counters = SegmentCounters(last_progress_at=t0)
    async with await open_state(tmp_path) as db:
        async with db.write() as tx:
            await agent_requests.insert(
                tx,
                {
                    "request_id": "req-pp", "thread_id": "t-pp",
                    "opened_by": "user", "user_message_id": "m-pp", "state": "working",
                },
            )
        seg = request_scope.Segment(
            "t-pp", "run-pp", SegmentKind.USER, "continue",
            request_id="req-pp", started_at=t0, counters=counters, database=db,
        )
        seen_ids: list[tuple[int, str, str]] = []
        sequence = [*("a" if i % 2 == 0 else "b" for i in range(13)), "c", "a", "a", "c"]
        for step, target in enumerate(sequence, start=1):
            counters.add_tool_receipt(
                "read_file", {"file_path": f"{target}.txt"}, ok=True, error_code=None, failed=False
            )
            await anomaly.evaluate_batch(seg, now=t0)
            async with db.read() as conn:
                req = await agent_requests.get(conn, "req-pp")
            att = json.loads(req["attention_json"]) if req and req["attention_json"] else None
            if att is not None and (not seen_ids or att["id"] != seen_ids[-1][2]):
                seen_ids.append((step, att["kind"], att["id"]))

    assert [(step, kind) for step, kind, _ in seen_ids] == [
        (7, "repeated_call"),   # 4th 'a'
        (12, "ping_pong"),      # 6 alternating cycles (superseded repeated_call=6 kept silent)
        (15, "repeated_call"),  # 8th 'a' (2x repeated_call; step 13 a=7 did not oscillate)
    ]
    assert len(published) == 3


async def test_simultaneous_repeated_call_and_no_progress_do_not_oscillate_across_batches(
    tmp_path, monkeypatch
) -> None:
    from topdown_agent.db.bootstrap import open_state

    published: list[tuple[str, str]] = []
    orig_publish = thread_events.publish
    monkeypatch.setattr(
        thread_events, "publish", lambda tid, topic: published.append((tid, topic)) or orig_publish(tid, topic)
    )

    t0 = datetime(2026, 5, 1, 10, 0, tzinfo=UTC)
    counters = _receipt_counters([("read_file", {"file_path": "a.txt"}, True, None)] * 4)
    counters.last_progress_at = t0
    async with await open_state(tmp_path) as db:
        async with db.write() as tx:
            await agent_requests.insert(
                tx,
                {
                    "request_id": "req-sim", "thread_id": "t-sim",
                    "opened_by": "user", "user_message_id": "m-sim", "state": "working",
                },
            )
        seg = request_scope.Segment(
            "t-sim", "run-sim", SegmentKind.USER, "continue",
            request_id="req-sim", started_at=t0, counters=counters, database=db,
        )
        await anomaly.evaluate_batch(seg, now=t0 + timedelta(minutes=31))
        await anomaly.evaluate_batch(seg, now=t0 + timedelta(minutes=32))
        counters.add_tool_receipt("read_file", {"file_path": "a.txt"}, ok=True, error_code=None, failed=False)
        await anomaly.evaluate_batch(seg, now=t0 + timedelta(minutes=33))
        async with db.read() as conn:
            att_before = json.loads((await agent_requests.get(conn, "req-sim"))["attention_json"])

    async with await open_state(tmp_path) as db2:
        seg2 = request_scope.Segment(
            "t-sim", "run-sim", SegmentKind.USER, "continue",
            request_id="req-sim", started_at=t0, counters=counters, database=db2,
        )
        await anomaly.evaluate_batch(seg2, now=t0 + timedelta(minutes=34))
        async with db2.read() as conn:
            att_reopen = json.loads((await agent_requests.get(conn, "req-sim"))["attention_json"])
        await anomaly.evaluate_batch(seg2, now=t0 + timedelta(minutes=64))
        end_att = await anomaly.evaluate_segment_end(
            db2, seg2, SegmentOutcome(SegmentExit.REPLY_DONE), ended_at=t0 + timedelta(minutes=65)
        )
        async with db2.read() as conn:
            att_doubled = json.loads((await agent_requests.get(conn, "req-sim"))["attention_json"])

    assert (att_before["kind"], att_reopen["kind"], att_reopen["id"]) == (
        "no_progress", "no_progress", att_before["id"]
    )
    assert (att_doubled["kind"], att_doubled["facts"]["value"]) == ("no_progress", 64.0)
    assert end_att is None and len(published) == 3


def test_data_fingerprint_and_run_identity_react_to_inplace_rewrite(tmp_path) -> None:
    import os

    f = tmp_path / "matrix.tsv"
    f.write_text("a\t1\n")
    link = tmp_path / "alias.tsv"
    link.symlink_to(f)
    fp_orig = anomaly.data_fingerprint([f])
    fp_link = anomaly.data_fingerprint([link])
    assert fp_orig == fp_link
    assert anomaly.run_identity("sage", {"tol": 10}, [f]) == anomaly.run_identity("sage", {"tol": 10}, [link])

    st_before = f.stat()
    f.write_text("a\t2\n")
    os.utime(f, ns=(st_before.st_atime_ns, st_before.st_mtime_ns + 5_000_000))
    fp_after = anomaly.data_fingerprint([f])
    assert fp_after != fp_orig


async def test_run_identity_key_deduplicates_identical_node_runs_and_distinguishes_edits(tmp_path) -> None:
    import os

    from tests.helpers.state import make_job_store, seed_thread
    from topdown_agent.runtime import run_table
    from topdown_agent.runtime.models import InputSpec, InputType, NodeFact
    from topdown_agent.service.models import ToolResult

    store = await make_job_store(tmp_path)
    try:
        ws = await seed_thread(store, "t-id")
        inp = ws / "raw.mzML"
        inp.write_bytes(b"DATA1")
        await store.ensure_lineage_root("root-id", str(inp), thread_id="t-id")
        specs = [InputSpec(path=str(inp), input_type=InputType.PRIMARY, name="raw")]
        async with store.database.write() as tx:
            await run_table.insert_run(
                tx, run_id="r1", job_group_id="jg-1", thread_id="t-id", panel="top-down",
                state=run_table.RUNNING,
            )
            await run_table.insert_run(
                tx, run_id="r2", job_group_id="jg-2", thread_id="t-id", panel="top-down",
                state=run_table.RUNNING,
            )
        for rid, jg, nid in [("r1", "jg-1", "n1"), ("r2", "jg-2", "n2")]:
            out = ws / ".msryzen" / "runs" / rid
            out.mkdir(parents=True, exist_ok=True)
            await store.insert_node(NodeFact(
                node_id=nid, root_id="root-id", parent_node_id=None, job_group_id=jg,
                tool="topfd", inputs=specs, params={"k": 1}, output_dir=str(out),
            ))
            await store.update_node_running(nid, rid)
            await store.finalize_node(nid, ToolResult(
                tool="topfd", run_id=rid, status="completed", output_dir=str(out), output_files=(),
                params_used={"k": 1}, exit_code=0, started_at="2026-01-01T00:00:00Z",
                finished_at="2026-01-01T00:00:01Z", duration_seconds=1.0,
            ))
        async with store.database.read() as conn:
            id1 = await anomaly.run_identity_key(conn, "r1")
            id2 = await anomaly.run_identity_key(conn, "r2")
        assert id1 is not None and id1 == id2

        st = inp.stat()
        inp.write_bytes(b"DATA2")
        os.utime(inp, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000))
        async with store.database.read() as conn:
            id2_modified = await anomaly.run_identity_key(conn, "r2")
        assert id2_modified != id1
    finally:
        await store.close()


