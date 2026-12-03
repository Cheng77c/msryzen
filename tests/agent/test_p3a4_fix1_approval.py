"""P3-A4 fix1 / DEC-093 P4: approving ``exclude_and_continue`` once approves that exclusion of
that run, not the class. Driven through the compiled graph's gate, so a key that is computed but
not passed on (or the other way round) is caught."""
from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from tests.agent.test_permission_gating import _build_graph


def _call(run: str, exclude: list[str], tc: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{
        "name": "run_workflow", "type": "tool_call", "id": tc,
        "args": {"action": "exclude_and_continue", "id": run, "exclude": exclude}}])


def _turn(text: str, prior: dict | None = None) -> dict:
    return {"messages": [HumanMessage(content=text)], "approval_mode": "interactive",
            "pending_approval": None,
            **({"approved_categories": prior["approved_categories"]} if prior else {})}


async def _ask(compiled, cfg, text) -> bool:
    """True when the call stops for an approval."""
    await compiled.ainvoke({"messages": [HumanMessage(content=text)]}, cfg)
    return (await compiled.aget_state(cfg)).next == ("await_approval",)


@pytest.mark.asyncio
async def test_one_approved_exclusion_does_not_approve_another_run_or_another_set(tmp_path: Path) -> None:
    compiled = _build_graph(tmp_path, [
        _call("g1", ["B"], "tc-1"), AIMessage(content="done1"),
        _call("g1", ["B"], "tc-2"), AIMessage(content="done2"),      # the same exclusion again
        _call("g2", ["B"], "tc-3"), AIMessage(content="done3"),      # another run
        _call("g1", ["B", "C"], "tc-4"), AIMessage(content="done4"),  # another set
    ])
    cfg = {"configurable": {"thread_id": "t-p4"}}
    await compiled.ainvoke(_turn("排除 B"), cfg)
    snap = await compiled.aget_state(cfg)
    assert snap.next == ("await_approval",)
    approval_id = snap.values["pending_approval"]["approval_id"]
    await compiled.ainvoke(
        Command(resume={"approved": True, "approval_id": approval_id, "confirmed_params": {}}), cfg)
    assert (await compiled.aget_state(cfg)).next == ()

    assert await _ask(compiled, cfg, "再排除一次 B") is False, "the same run and set stays approved"
    assert await _ask(compiled, cfg, "另一个运行也排除 B") is True, "another run is asked"
    cfg2 = {"configurable": {"thread_id": "t-p4"}}
    snap = await compiled.aget_state(cfg2)
    await compiled.ainvoke(Command(resume={"approved": False,
                                           "approval_id": snap.values["pending_approval"]["approval_id"]}), cfg2)
    assert await _ask(compiled, cfg2, "同一个运行多排除 C") is True, "another set is asked"
