"""A demo session asks the user before registering a tool, like any other session.

The demo rule auto-approves workspace-local operations; registering a tool is the one
operation it no longer covers. Ordinary sessions and the rest of the demo rule are unchanged.
"""
from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest
from langgraph.types import Command

from tests.agent.tools.test_register_toolpack import (
    _auto, _call_msg, _draft, _graph, _installed, _studio, _tool_results)  # noqa: F401
from topdown_agent.agent import goal, permissions
from topdown_agent.service import registry, user_packs
from topdown_agent.workspace import Workspace
from langchain_core.messages import AIMessage
from tests.helpers.state import make_thread_store, state_env

REG_ARGS = {"path": ".msryzen/toolpacks/demo-pack"}


@pytest.fixture
async def demo_thread(tmp_path, monkeypatch, _studio):  # noqa: F811
    _studio.mkdir(parents=True, exist_ok=True)
    state_env(monkeypatch, _studio)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(_studio))
    ws = tmp_path / "ws"
    ws.mkdir()
    store = await make_thread_store(_studio)
    await store.set_workspace("t-demo", str(ws))
    await store.mark_demo("t-demo", str(ws))
    await store.set_workspace("t-plain", str(ws))
    monkeypatch.setattr(user_packs, "startup_probe", lambda *a: {
        "ran": True, "ok": False, "output": "synthetic", "command": ["synthetic"], "exit_code": 1})
    yield ws
    await store.close()


def _review(thread, ws, **kw):
    dec = permissions.decide("register_toolpack", REG_ARGS, {"approval_mode": "auto"},
                             workspace_root=str(ws), thread_id=thread)
    assert dec.behavior == "ask"
    return goal.review_ask(thread, dec.code, unsandboxed=False, tool="register_toolpack",
                           args=REG_ARGS, workspace_root=str(ws), **kw)


async def test_demo_register_is_never_auto_approved(demo_thread):
    ws = demo_thread
    for mode in ("auto", "interactive"):
        assert _review("t-demo", ws, approval_mode=mode) is None
    await asyncio.to_thread(goal.create, "t-demo", "register the tool")  # active goal on a demo session
    for mode in ("auto", "interactive"):
        assert _review("t-demo", ws, approval_mode=mode) is None
    assert goal.auto_approves("t-demo", "needs_approval", unsandboxed=False, tool="register_toolpack",
                              args=REG_ARGS, workspace_root=str(ws)) is False


async def test_other_demo_operations_still_auto_approve(demo_thread):
    ws = demo_thread
    args = {"file_path": "notes/summary.md", "text": "ok"}
    assert goal.review_ask("t-demo", "needs_approval", unsandboxed=False, tool="write_file",
                           args=args, workspace_root=str(ws)) == "approve"


async def test_non_demo_sessions_unchanged(demo_thread):
    ws = demo_thread
    assert _review("t-plain", ws) is None            # no goal: no auto approval
    await asyncio.to_thread(goal.create, "t-plain", "ordinary goal")           # non-demo active goal: baseline decision
    dec = permissions.decide("register_toolpack", REG_ARGS, {"approval_mode": "auto"},
                             workspace_root=str(ws), thread_id="t-plain")
    baseline = "approve" if dec.code in goal._AUTO_APPROVE else "decline"
    assert _review("t-plain", ws) == baseline


async def _paused(tmp_path, monkeypatch, ws, thread):
    import tests.agent.test_permission_gating as gating

    real_build = gating.build_agent_graph

    def build(model, tools, adapter):
        # A demo session rebinds the tool set once more than the stub model allows for;
        # hand every binding the scripted model so the demo path runs the same script.
        scripted = model.bind_tools()
        model.bind_tools = lambda *a, **k: scripted
        # The gate sees the session's workspace, as in a real run.
        adapter.get_workspace_for_thread = AsyncMock(return_value=Workspace(str(ws)))
        return real_build(model, tools, adapter)

    monkeypatch.setattr(gating, "build_agent_graph", build)
    _draft(ws)
    compiled = _graph(tmp_path, monkeypatch, [_call_msg(), AIMessage(content="Registered.")])
    cfg = {"configurable": {"thread_id": thread}}
    await compiled.ainvoke(_auto("register it"), cfg)
    return compiled, cfg


@pytest.mark.parametrize("with_goal", [False, True])
async def test_demo_register_waits_for_the_user_then_registers_session_scoped(
        tmp_path, monkeypatch, demo_thread, with_goal):
    ws = demo_thread
    if with_goal:
        await asyncio.to_thread(goal.create, "t-demo", "register the tool")
    compiled, cfg = await _paused(tmp_path, monkeypatch, ws, "t-demo")
    snap = await compiled.aget_state(cfg)
    # No user action yet: paused on the card, nothing registered, nothing answered.
    assert snap.next == ("await_approval",)
    pending = snap.values["pending_approval"]
    assert pending["action"] == "register_toolpack" and pending["toolpack"]["scope"] == "session"
    assert _installed() == [] and not _tool_results(snap)
    again = await compiled.aget_state(cfg)
    assert again.next == ("await_approval",) and not _tool_results(again)

    await compiled.ainvoke(Command(resume={"approved": True, "approval_id": pending["approval_id"]}), cfg)
    snap = await compiled.aget_state(cfg)
    [result] = _tool_results(snap)
    assert result["ok"] is True
    assert _installed() == []                          # session scope: global registry untouched
    assert (ws / ".msryzen/state/registry").is_dir() and "demo-pack" not in registry.view(None).tools


async def test_demo_register_rejected_does_not_register(tmp_path, monkeypatch, demo_thread):
    ws = demo_thread
    compiled, cfg = await _paused(tmp_path, monkeypatch, ws, "t-demo")
    pending = (await compiled.aget_state(cfg)).values["pending_approval"]
    await compiled.ainvoke(Command(resume={"approved": False, "approval_id": pending["approval_id"]}), cfg)
    snap = await compiled.aget_state(cfg)
    assert _installed() == [] and not (ws / ".msryzen/state/registry").exists()
    assert (ws / ".msryzen" / "toolpacks" / "demo-pack").exists()
