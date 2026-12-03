"""Gate routing + direct-execution approval (no LLM re-emit round-trip)."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command

from tests.agent.test_permission_gating import _build_graph, _tool_call_response, _run

_RUN_ID = "autosearch-710a4f2870"


def _fake_sweep_manager(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """control_autosearch builds its SweepManager lazily on the first call; hand it a
    mock so a test can see whether — and with what args — the action ran."""
    sm = Mock()
    sm.abort = AsyncMock(return_value={"ok": True, "run_id": _RUN_ID})
    sm.inject_steering = AsyncMock(return_value={"run_id": _RUN_ID, "queued": True})
    monkeypatch.setattr(
        "topdown_agent.runtime.experimentalist.agent_bridge.SweepManager",
        lambda **_: sm,
    )
    return sm


def _interactive(text: str) -> dict:
    return {"messages": [HumanMessage(content=text)], "approval_mode": "interactive",
            "pending_approval": None, "approved_call_ids": []}


@pytest.mark.asyncio
async def test_auto_low_risk_routes_through_gate_to_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A low-risk tool in auto mode → gate passes → tools executes, never pauses.

    The tool is registered for the duration of the test: since M8 an *unregistered*
    tool is an ask, so a made-up name would now pause here for the wrong reason.
    """
    from topdown_agent.agent import tool_registry
    monkeypatch.setitem(tool_registry.TOOL_POLICY, "query_job_status",
                        tool_registry.ToolPolicy(risk="low", read_only=True))
    resp = _tool_call_response("query_job_status", {"node_id": "n-1"})
    done = AIMessage(content="done")
    compiled = _build_graph(tmp_path, [resp, done])
    state = {"messages": [HumanMessage(content="status?")], "approval_mode": "auto",
             "pending_approval": None, "approved_call_ids": []}
    _, snap = await _run(compiled, state, "t-low")
    assert snap.next == ()
    assert snap.values.get("pending_approval") is None


@pytest.mark.asyncio
async def test_approved_call_executes_directly_without_reemit(tmp_path: Path) -> None:
    """interactive + file_delete (high, destructive) → pause → approve → gate
    authorizes via approved_call_ids → tools executes the SAME call. The model
    is not asked to re-emit it, and no params_confirmed stub is written.

    file_delete on purpose: approving records destructive:file_delete, but the
    call is still a high-risk ask in interactive mode, so when the gate re-checks
    it only approved_call_ids lets it through. A control_autosearch call would pass
    on its standing grant alone and hide a gate that ignores the call id."""
    victim = tmp_path / "ws" / "victim.txt"
    victim.parent.mkdir(parents=True, exist_ok=True)
    victim.write_text("x")
    seen: list = []
    resp = _tool_call_response("file_delete", {"file_path": "victim.txt"})
    from tests.helpers.state import make_thread_store, seed_thread
    from topdown_agent.workspace import WorkspaceResolver

    store = await make_thread_store(tmp_path)
    await seed_thread(store, "t-direct", victim.parent)
    compiled = _build_graph(tmp_path, [resp, AIMessage(content="已删除。")], seen=seen,
                            resolver=WorkspaceResolver(store))
    cfg = {"configurable": {"thread_id": "t-direct"}}
    await compiled.ainvoke(_interactive("删掉 victim.txt"), cfg)
    snap = await compiled.aget_state(cfg)
    assert snap.next == ("await_approval",)
    assert snap.values["pending_approval"]["tc_id"] == "tc-1"
    assert victim.exists()
    approval_id = snap.values["pending_approval"]["approval_id"]

    await compiled.ainvoke(
        Command(resume={"approved": True, "approval_id": approval_id, "confirmed_params": {}}), cfg)
    snap2 = await compiled.aget_state(cfg)
    assert snap2.next == ()
    assert not victim.exists()
    # The model ran twice: to emit the call and to react to its result — never
    # a third time to re-emit the approved call.
    assert len(seen) == 2
    tool_msgs = [m for m in snap2.values["messages"] if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in tool_msgs] == ["tc-1"]
    assert str(tool_msgs[0].content).startswith("Deleted")
    assert not any("params_confirmed" in str(m.content) for m in tool_msgs)
    await store.close()


@pytest.mark.asyncio
async def test_confirmed_params_applied_to_executed_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """User edits directive in the approval form → the call that runs carries the
    edited value; the keys the user did not touch are kept."""
    sm = _fake_sweep_manager(monkeypatch)
    resp = _tool_call_response(
        "control_autosearch", {"run_id": _RUN_ID, "action": "steer", "directive": "优先扫 mass_error"})
    compiled = _build_graph(tmp_path, [resp, AIMessage(content="ok")])
    cfg = {"configurable": {"thread_id": "t-edit"}}
    await compiled.ainvoke(_interactive("纠偏"), cfg)
    snap = await compiled.aget_state(cfg)
    assert snap.next == ("await_approval",)
    approval_id = snap.values["pending_approval"]["approval_id"]

    await compiled.ainvoke(
        Command(resume={"approved": True, "approval_id": approval_id,
                        "confirmed_params": {"directive": "改扫 PrSM cutoff"}}), cfg)
    snap2 = await compiled.aget_state(cfg)
    assert snap2.next == ()
    ai = next(m for m in reversed(snap2.values["messages"])
              if isinstance(m, AIMessage) and m.tool_calls)
    assert ai.tool_calls[0]["args"] == {
        "run_id": _RUN_ID, "action": "steer", "directive": "改扫 PrSM cutoff"}
    sm.inject_steering.assert_awaited_once_with(_RUN_ID, "改扫 PrSM cutoff")


@pytest.mark.asyncio
async def test_reject_answers_call_and_llm_responds_in_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """User rejection returns a tool result KEYED TO THE ORIGINAL tool_call and
    routes back to reason so the LLM reacts in-turn (not END + next-turn heal).
    The rejected call never runs."""
    sm = _fake_sweep_manager(monkeypatch)
    resp = _tool_call_response("control_autosearch", {"run_id": _RUN_ID, "action": "abort"})
    seen: list = []
    follow = AIMessage(content="好的，已取消中止，sweep 继续运行。", id="rejection-followup")
    compiled = _build_graph(tmp_path, [resp, follow], seen=seen)
    cfg = {"configurable": {"thread_id": "t-rej-react"}}
    await compiled.ainvoke(_interactive("中止 sweep"), cfg)
    snap = await compiled.aget_state(cfg)
    assert snap.next == ("await_approval",)
    approval_id = snap.values["pending_approval"]["approval_id"]

    await compiled.ainvoke(
        Command(resume={"approved": False, "approval_id": approval_id}), cfg)
    snap2 = await compiled.aget_state(cfg)
    msgs = snap2.values["messages"]
    # 1) rejection tool result is keyed to the ORIGINAL tool_call id (tc-1)
    rej = [m for m in msgs if isinstance(m, ToolMessage) and "APPROVAL_REJECTED" in str(m.content)]
    assert [m.tool_call_id for m in rej] == ["tc-1"]
    # 2) The model reacts once to the original rejection receipt, and its reply
    # is delivered as written (ordinary chat no longer rewrites it).
    assert snap2.next == ()
    assert len(seen) == 2
    assert any(isinstance(m, ToolMessage) and m.tool_call_id == "tc-1"
               and "APPROVAL_REJECTED" in str(m.content) for m in seen[-1])
    assert isinstance(msgs[-1], AIMessage) and msgs[-1].id == follow.id
    assert msgs[-1].content == follow.content
    sm.abort.assert_not_awaited()


@pytest.mark.asyncio
async def test_two_gated_calls_in_one_message_are_approved_one_by_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[abort, steer] in one AIMessage → approve abort → gate re-gates steer and
    pauses on it; nothing runs until both are approved. Fixes 'approve one
    unlocks the whole batch'.

    The two calls are different ops on purpose: approving one records a
    standing grant for its category (op:control_autosearch.abort), so a second
    call of the SAME op would be let through by that grant, by design."""
    sm = _fake_sweep_manager(monkeypatch)
    two = AIMessage(content="", tool_calls=[
        {"name": "control_autosearch", "args": {"run_id": _RUN_ID, "action": "abort"},
         "id": "tc-A", "type": "tool_call"},
        {"name": "control_autosearch",
         "args": {"run_id": "autosearch-b2", "action": "steer", "directive": "收窄 mass_error"},
         "id": "tc-B", "type": "tool_call"},
    ])
    compiled = _build_graph(tmp_path, [two, AIMessage(content="都处理了")])
    cfg = {"configurable": {"thread_id": "t-multi"}}
    await compiled.ainvoke(_interactive("中止 A，纠偏 B"), cfg)
    snap = await compiled.aget_state(cfg)
    assert snap.next == ("await_approval",)
    assert snap.values["pending_approval"]["tc_id"] == "tc-A"
    aid_a = snap.values["pending_approval"]["approval_id"]

    await compiled.ainvoke(
        Command(resume={"approved": True, "approval_id": aid_a, "confirmed_params": {}}), cfg)
    snap2 = await compiled.aget_state(cfg)
    assert snap2.next == ("await_approval",)
    assert snap2.values["pending_approval"]["tc_id"] == "tc-B"
    sm.abort.assert_not_awaited()
    sm.inject_steering.assert_not_awaited()
    aid_b = snap2.values["pending_approval"]["approval_id"]

    await compiled.ainvoke(
        Command(resume={"approved": True, "approval_id": aid_b, "confirmed_params": {}}), cfg)
    snap3 = await compiled.aget_state(cfg)
    assert snap3.next == ()
    sm.abort.assert_awaited_once_with(_RUN_ID, reason=None)   # R1: abort carries its directive as reason
    sm.inject_steering.assert_awaited_once_with("autosearch-b2", "收窄 mass_error")


@pytest.mark.asyncio
async def test_reject_then_reemit_same_tool_does_not_reprompt(tmp_path: Path) -> None:
    """Rejecting an approval must NOT loop: if the LLM re-emits the SAME tool+args
    (a new call_id each turn), the gate answers it directly with the prior
    rejection and never re-opens the approval. Guards the deterministic-approval_id
    reject loop (abort_sweep_run kept re-prompting after the user said no)."""
    args = {"run_id": "autosearch-710a4f2870", "action": "abort"}
    first = AIMessage(content="", tool_calls=[
        {"name": "control_autosearch", "args": args, "id": "tc-1", "type": "tool_call"}])
    # The LLM ignores retryable=False and re-emits — NEW call_id, identical args.
    reemit = AIMessage(content="", tool_calls=[
        {"name": "control_autosearch", "args": args, "id": "tc-2", "type": "tool_call"}])
    done = AIMessage(content="好的，不中止了。")
    compiled = _build_graph(tmp_path, [first, reemit, done])
    cfg = {"configurable": {"thread_id": "t-reject-loop"}}
    state = {"messages": [HumanMessage(content="中止 sweep")], "approval_mode": "interactive",
             "pending_approval": None, "approved_call_ids": []}
    await compiled.ainvoke(state, cfg)
    snap = await compiled.aget_state(cfg)
    assert snap.next == ("await_approval",)
    approval_id = snap.values["pending_approval"]["approval_id"]

    # User rejects exactly once.
    await compiled.ainvoke(
        Command(resume={"approved": False, "approval_id": approval_id}), cfg)
    snap2 = await compiled.aget_state(cfg)

    # The re-emitted abort must NOT re-open the approval — graph ran to completion.
    assert snap2.next == ()
    assert snap2.values.get("pending_approval") is None
    # The re-emitted call (tc-2) got answered directly with a rejection error.
    rej_tc2 = [m for m in snap2.values["messages"]
               if isinstance(m, ToolMessage) and m.tool_call_id == "tc-2"
               and "APPROVAL_REJECTED" in str(m.content)]
    assert rej_tc2


@pytest.mark.asyncio
async def test_new_user_turn_clears_denied_approvals(tmp_path: Path) -> None:
    """After a rejection populates denied_approval_ids, a NEW HumanMessage must
    clear it so the same operation CAN be re-approved in the next turn.

    Directly validates the state-level clearing: after reject (denied_approval_ids
    non-empty), a new HumanMessage turn causes reason to reset denied_approval_ids
    to [].  Uses a text-only second-turn reply so call_count sequencing is stable."""
    args = {"run_id": "autosearch-710a4f2870", "action": "abort"}
    first = AIMessage(content="", tool_calls=[
        {"name": "control_autosearch", "args": args, "id": "tc-1", "type": "tool_call"}])
    # After rejection reason re-runs (routes there from await_approval). Provide a
    # text-only reply so that turn completes without another approval round.
    follow_after_reject = AIMessage(content="好的，已取消。")
    # Turn-2 reply: just text — we only care that reason clears the denied set.
    turn2_reply = AIMessage(content="好的，本轮结束。")
    compiled = _build_graph(tmp_path, [first, follow_after_reject, turn2_reply])

    # Turn 1 — reject to populate denied_approval_ids.
    cfg = {"configurable": {"thread_id": "t-clear-denied"}}
    state = {"messages": [HumanMessage(content="中止 sweep")], "approval_mode": "interactive",
             "pending_approval": None, "approved_call_ids": []}
    await compiled.ainvoke(state, cfg)
    snap = await compiled.aget_state(cfg)
    approval_id = snap.values["pending_approval"]["approval_id"]
    await compiled.ainvoke(
        Command(resume={"approved": False, "approval_id": approval_id}), cfg)
    snap_rej = await compiled.aget_state(cfg)
    # Denial must be recorded.
    assert snap_rej.values.get("denied_approval_ids"), (
        "denied_approval_ids should be non-empty after rejection"
    )

    # Turn 2 — NEW HumanMessage: reason must clear denied_approval_ids.
    await compiled.ainvoke({"messages": [HumanMessage(content="好，算了")]}, cfg)
    snap2 = await compiled.aget_state(cfg)
    # Graph ran to completion (text reply, no tool call).
    assert snap2.next == ()
    # The denial memory MUST be cleared so a subsequent approval would start fresh.
    assert not snap2.values.get("denied_approval_ids"), (
        "denied_approval_ids should be cleared after a new user turn"
    )
