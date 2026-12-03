"""The model must be shown what just happened to its own tool call.

`reason` builds its prompt from `llm_input_messages`, the view the compact node
computed — and nothing appends messages that arrived after it. Eight routes go
to `reason` without passing through compact: every place the gate or the
approval step answers a tool call itself (approval rejected, pre-denied,
duplicate, validation error). On those routes the view predates both the
model's own tool call and the answer to it, so the model is prompted as if its
last turn never happened.

Found in production checkpoints first: 7 of 168 entries into `reason` carried a
stale view, each missing exactly `AIMessage + ToolMessage` — twice for
abort_sweep_run, the tool behind the "a rejected approval keeps re-prompting"
report. That loop was patched by de-duplicating approvals in the gate. The model
re-emitting the call was the symptom; it had never seen the rejection.

The existing reject tests could not catch this: their model replies are
scripted, so "the reply mentions 取消" passes whether or not the model was shown
the rejection. These tests assert on the model's INPUT.

All three drive control_autosearch(action="abort"), abort_sweep_run's successor.
submit_topfd does not wait for approval in this
test environment — five existing gate tests already fail on it at baseline — so
a test built on it never reaches the assertions it exists for. Each test states
the pause as its own precondition, so an environment regression fails loudly
instead of as a NoneType deep inside.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command

from tests.agent.test_permission_gating import _build_graph, _tool_call_response


def _shows_call(msgs, tc_id: str) -> bool:
    return any(isinstance(m, AIMessage)
               and any(tc.get("id") == tc_id for tc in (m.tool_calls or []))
               for m in msgs)


def _shows_rejection(msgs, tc_id: str) -> bool:
    return any(isinstance(m, ToolMessage) and m.tool_call_id == tc_id
               and "APPROVAL_REJECTED" in str(m.content)
               for m in msgs)


def _abort_call(tc_id: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{
        "name": "control_autosearch",
        "args": {"run_id": "autosearch-710a4f2870", "action": "abort"},
        "id": tc_id, "type": "tool_call"}])


async def _reject(compiled, cfg) -> None:
    """Run until the approval pause, then say no."""
    snap = await compiled.aget_state(cfg)
    assert snap.next == ("await_approval",), (
        f"precondition: control_autosearch(abort) must wait for approval, got next={snap.next}")
    approval_id = snap.values["pending_approval"]["approval_id"]
    await compiled.ainvoke(Command(resume={"approved": False, "approval_id": approval_id}), cfg)


def _state(text: str) -> dict:
    return {"messages": [HumanMessage(content=text)], "approval_mode": "interactive",
            "pending_approval": None, "approved_call_ids": []}


@pytest.mark.asyncio
async def test_after_a_rejection_the_model_is_shown_it(tmp_path: Path) -> None:
    """await_approval → reason: the path taken every time a user says no."""
    seen: list = []
    compiled = _build_graph(
        tmp_path, [_abort_call("tc-1"), AIMessage(content="好的，不中止了。")], seen=seen)
    cfg = {"configurable": {"thread_id": "t-fresh-reject"}}
    await compiled.ainvoke(_state("中止 sweep"), cfg)
    await _reject(compiled, cfg)

    assert len(seen) >= 2, "the model was not invoked again after the rejection"
    after = seen[1]
    assert _shows_call(after, "tc-1"), "the model was not shown its own tool call"
    assert _shows_rejection(after, "tc-1"), "the model was not shown that the user rejected it"


@pytest.mark.asyncio
async def test_when_the_gate_answers_a_call_the_model_is_shown_it(tmp_path: Path) -> None:
    """gate → reason: the gate answers a re-emitted, already-rejected call itself.
    This is the abort_sweep_run shape seen stale in production."""
    seen: list = []
    args = {"run_id": "autosearch-710a4f2870", "action": "abort"}
    first = AIMessage(content="", tool_calls=[
        {"name": "control_autosearch", "args": args, "id": "tc-1", "type": "tool_call"}])
    reemit = AIMessage(content="", tool_calls=[
        {"name": "control_autosearch", "args": args, "id": "tc-2", "type": "tool_call"}])
    compiled = _build_graph(
        tmp_path, [first, reemit, AIMessage(content="好的，不中止了。")], seen=seen)
    cfg = {"configurable": {"thread_id": "t-fresh-gate"}}
    await compiled.ainvoke(_state("中止 sweep"), cfg)
    approval_id = (await compiled.aget_state(cfg)).values["pending_approval"]["approval_id"]
    await compiled.ainvoke(Command(resume={"approved": False, "approval_id": approval_id}), cfg)

    assert len(seen) >= 3, f"expected 3 model calls, got {len(seen)}"
    assert _shows_rejection(seen[1], "tc-1"), "first rejection not shown to the model"
    assert _shows_call(seen[2], "tc-2"), "the model was not shown its re-emitted call"
    assert _shows_rejection(seen[2], "tc-2"), "the model was not shown the gate's answer to it"


@pytest.mark.asyncio
async def test_the_llm_view_is_not_written_into_checkpoints(tmp_path: Path) -> None:
    """The view is a second copy of the conversation. Persisting it doubled
    every checkpoint (50% of each one, measured in production) and, because
    each checkpoint holds the whole state, made history grow quadratically."""
    compiled = _build_graph(
        tmp_path, [_abort_call("tc-1"), AIMessage(content="好的，不中止了。")])
    cfg = {"configurable": {"thread_id": "t-no-view-in-cp"}}
    await compiled.ainvoke(_state("中止 sweep"), cfg)
    await _reject(compiled, cfg)

    persisted = [s async for s in compiled.aget_state_history(cfg)]
    assert len(persisted) > 3, f"too few checkpoints to mean anything: {len(persisted)}"
    carrying = [s for s in persisted if "llm_input_messages" in (s.values or {})]
    assert not carrying, f"{len(carrying)} of {len(persisted)} checkpoints persisted the LLM view"
