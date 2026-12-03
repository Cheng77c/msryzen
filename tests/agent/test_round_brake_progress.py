"""Ordinary conversations are no longer stopped by the tool-round brake; active goals keep it.

Graph-level scenarios use a scripted model and the real file tools on small synthetic files."""
from __future__ import annotations

import asyncio
import json

import pytest
from langchain_core.messages import AIMessage

from tests.agent.test_continuation_review_a2 import CFG, call, decision, setup_graph, state  # noqa: F401
from tests.helpers import request_scope as test_request_scope
from tests.helpers.state import state_env
from topdown_agent.agent import goal as goal_mode
from topdown_agent.repos import agent_segments

LIMIT = 6
ROUNDS = 4 * LIMIT


@pytest.fixture(autouse=True)
def _limit(monkeypatch, tmp_path):
    monkeypatch.setattr(goal_mode, "TURN_ROUND_LIMIT", LIMIT)
    state_env(monkeypatch, tmp_path)


def _script(every: int, ok: bool = True, writes: bool = True) -> list:
    """ROUNDS tool rounds: every `every`-th is a write (a failing one when ok is False), the
    rest are reads of distinct files; then a final answer."""
    out = []
    for i in range(ROUNDS):
        if writes and (i + 1) % every == 0:
            args = {"file_path": f"out-{i}.txt", "text": "x"} if ok else {"file_path": f"out-{i}.txt"}
            out.append(call("write_file", args, f"w{i}"))
        else:
            out.append(call("read_file", {"file_path": f"in-{i}.txt"}, f"r{i}"))
    return out + [AIMessage(content="done")]


async def _run(setup_graph, tmp_path, replies, thread="ordinary"):
    for i in range(ROUNDS):
        (tmp_path / f"in-{i}.txt").write_text(f"{i}\n")
    graph, _ = setup_graph(replies, decision("complete", remaining=[], deliverables=[]))
    cfg = {**CFG, "configurable": {**CFG["configurable"], "thread_id": thread}, "recursion_limit": 400}
    result = await graph.ainvoke(state(), cfg)
    db = test_request_scope.database_for(graph.checkpointer)
    return result["messages"], db


def _tool_rounds(msgs) -> int:
    return sum(1 for m in msgs if isinstance(m, AIMessage) and m.tool_calls)


def _cap(msgs):
    return [(m.response_metadata or {}).get("goal_cap") for m in msgs if isinstance(m, AIMessage)
            and (m.response_metadata or {}).get("goal_cap")]


@pytest.mark.asyncio
async def test_ordinary_conversation_with_writes_between_reads_is_not_cut(setup_graph, tmp_path):
    msgs, _ = await _run(setup_graph, tmp_path, _script(every=4))
    assert _tool_rounds(msgs) == ROUNDS and not _cap(msgs)
    assert [m for m in msgs if isinstance(m, AIMessage)][-1].content == "done"


@pytest.mark.asyncio
@pytest.mark.parametrize("failing_writes", [False, True])
async def test_ordinary_conversation_without_progress_is_not_cut_at_the_limit(setup_graph, tmp_path, failing_writes):
    replies = _script(every=4, ok=False) if failing_writes else _script(every=4, writes=False)
    msgs, _ = await _run(setup_graph, tmp_path, replies)
    assert _tool_rounds(msgs) == ROUNDS and not _cap(msgs)
    assert [m for m in msgs if isinstance(m, AIMessage)][-1].content == "done"


@pytest.mark.asyncio
async def test_active_goal_ignores_round_brake_and_uses_call_limit(setup_graph, tmp_path):
    await asyncio.to_thread(goal_mode.create, "ordinary", "g")
    await asyncio.to_thread(goal_mode.update, "ordinary", lambda g: g["budget"].update(max_turn_calls=500))
    msgs, _ = await _run(setup_graph, tmp_path, _script(every=4))
    assert _tool_rounds(msgs) == ROUNDS and not _cap(msgs)


# ── write loops on ordinary threads run cleanly with shadow flags ────────────

N = 12
TOTAL = 5 * LIMIT


def _same_write(i): return call("write_file", {"file_path": "x.txt", "text": "same"}, f"w{i}")
def _junk_write(i): return call("write_file", {"file_path": f"junk{i}.txt", "text": "j"}, f"j{i}")
def _noop_edit(i): return call("edit_file", {"file_path": "x.txt", "old_string": "same", "new_string": "same"}, f"e{i}")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kind,rounds,expect_shadow",
    [("same", N, True), ("noop_edit", N, True), ("junk", TOTAL, False)],
)
async def test_ordinary_write_loops_are_not_cut_and_record_shadow_flag(
    setup_graph, tmp_path, kind, rounds, expect_shadow
):
    (tmp_path / "x.txt").write_text("same")
    make = {"same": _same_write, "junk": _junk_write, "noop_edit": _noop_edit}[kind]
    msgs, db = await _run(setup_graph, tmp_path, [make(i) for i in range(rounds)] + [AIMessage(content="done")])
    assert _tool_rounds(msgs) == rounds and not _cap(msgs)
    assert [m for m in msgs if isinstance(m, AIMessage)][-1].content == "done"
    async with db.read() as conn:
        (row,) = await agent_segments.for_request(conn, "req-request")
    flags = json.loads(row["anomaly_flags_json"])
    assert ("repeated_call" in flags) is expect_shadow


@pytest.mark.asyncio
async def test_a_different_text_to_the_same_file_is_progress(setup_graph, tmp_path):
    replies = [call("write_file", {"file_path": "x.txt", "text": str(i)}, f"w{i}") for i in range(3 * LIMIT)]
    msgs, _ = await _run(setup_graph, tmp_path, replies + [AIMessage(content="done")])
    assert _tool_rounds(msgs) == 3 * LIMIT and not _cap(msgs)


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["paused", "complete", "waiting_user"])
async def test_inactive_goal_thread_is_not_cut_and_records_anomaly_flag(
    setup_graph, tmp_path, status, file_workspace
):
    await asyncio.to_thread(goal_mode.create, "ordinary", "g")
    await asyncio.to_thread(goal_mode.update, "ordinary", lambda g: g["budget"].update(max_turn_calls=500))
    await asyncio.to_thread(goal_mode.set_status, "ordinary", status, "p")
    msgs, _ = await _run(setup_graph, tmp_path, _script(every=4))
    assert _tool_rounds(msgs) == ROUNDS and not _cap(msgs)
    await file_workspace(setup_graph.adapter, "ordinary-idle")
    msgs_idle, _ = await _run(setup_graph, tmp_path, _script(every=4, writes=False), thread="ordinary-idle")
    assert _tool_rounds(msgs_idle) == ROUNDS and not _cap(msgs_idle)

    (tmp_path / "x.txt").write_text("same")
    loop_thread = f"ordinary-loop-{status}"
    await file_workspace(setup_graph.adapter, loop_thread)
    await asyncio.to_thread(goal_mode.create, loop_thread, "g")
    await asyncio.to_thread(goal_mode.set_status, loop_thread, status, "p")
    loop_msgs, db = await _run(
        setup_graph, tmp_path, [_same_write(i) for i in range(N)] + [AIMessage(content="done")], thread=loop_thread,
    )
    assert _tool_rounds(loop_msgs) == N and not _cap(loop_msgs)
    async with db.read() as conn:
        (row,) = await agent_segments.for_request(conn, "req-request")
    flags = json.loads(row["anomaly_flags_json"])
    assert "repeated_call" in flags
