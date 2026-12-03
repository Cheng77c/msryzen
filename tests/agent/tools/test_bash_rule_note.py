from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from tests.agent.test_continuation_review_a2 import ScriptedModel, call, decision, setup_graph, state
from tests.helpers.request_scope import compile_test_graph
from tests.helpers.state import make_thread_store, state_env
from topdown_agent import platform_layer
from topdown_agent.agent import bash_rules
from topdown_agent.agent.graph import build_agent_graph
from topdown_agent.agent.tools import bash_ops, find_tools
from topdown_agent.service import sandbox
from topdown_agent.workspace import Workspace


def _tool_messages(result_state: dict) -> list[ToolMessage]:
    return [m for m in result_state.get("messages", []) if isinstance(m, ToolMessage)]


@pytest.mark.asyncio
async def test_demo_auto_approved_bash_omits_permission_rules_note(setup_graph, tmp_path, monkeypatch):
    """Demo/goal auto-approval executes without prompting a user; `[Permission rules: ...]`
    must not be appended to the tool receipt (trace #133/#134 false-gate reproduction).
    """
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / ".tmp").mkdir()
    (tmp_path / "state").mkdir(parents=True, exist_ok=True)
    state_env(monkeypatch, tmp_path)
    monkeypatch.setenv("STUDIO_SANDBOX_PKG_DIR", str(tmp_path / "shared-pkgs"))
    store = await make_thread_store(tmp_path)
    try:
        await store.set_workspace("demo-auto", str(ws))
        await store.mark_demo("demo-auto", str(ws))

        async def fake_run_sandboxed(command, **kwargs):
            return "ok\n[Command succeeded with exit code 0]"

        monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
        monkeypatch.setattr(bash_ops, "is_desktop", lambda: False)
        monkeypatch.setattr(bash_ops, "run_sandboxed", fake_run_sandboxed)
        monkeypatch.setattr(find_tools, "_search", lambda *args, **kwargs: ([], 0))
        setup_graph.adapter.get_workspace_for_thread = AsyncMock(return_value=Workspace(str(ws)))

        # Trace #133 pattern: `cd <ws> && ...` triggers `default(ask)` in bash_rules,
        # which `goal.review_ask` auto-approves in demo mode without user interaction.
        cmd = f"cd {ws} && echo ok"
        model = ScriptedModel(
            [call("bash", {"commands": cmd}, "sh-auto"), AIMessage(content="Done.")],
            decision("complete", remaining=[], next_step=""),
        )
        compiled = compile_test_graph(
            build_agent_graph(model, bash_ops.build_bash_tools(setup_graph.adapter), setup_graph.adapter),
            checkpointer=MemorySaver()
        )
        cfg = {"configurable": {"thread_id": "demo-auto", "ui_lang": "en"}, "recursion_limit": 100}
        out_state = await compiled.ainvoke(state(approval_mode="auto"), cfg)
        snap = await compiled.aget_state(cfg)
        assert snap.next == ()
        tmsgs = _tool_messages(out_state)
        assert len(tmsgs) == 1
        assert "[Command succeeded with exit code 0]" in tmsgs[0].content
        assert "[Permission rules:" not in tmsgs[0].content
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_human_approved_bash_keeps_permission_rules_note_and_equivalence(setup_graph, tmp_path, monkeypatch):
    """When a human actually approves an interactive ask prompt, `_rule_note` still
    produces the exact same `[Permission rules: ...]` note so the model sees why it paused.
    """
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / ".tmp").mkdir()
    (tmp_path / "state").mkdir(parents=True, exist_ok=True)
    state_env(monkeypatch, tmp_path)
    monkeypatch.setenv("STUDIO_SANDBOX_PKG_DIR", str(tmp_path / "shared-pkgs"))
    store = await make_thread_store(tmp_path)
    try:
        await store.set_workspace("demo-human", str(ws))
        await store.mark_demo("demo-human", str(ws))

        async def fake_run_sandboxed(command, **kwargs):
            return "[Command succeeded with exit code 0]"

        monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
        monkeypatch.setattr(bash_ops, "is_desktop", lambda: False)
        monkeypatch.setattr(bash_ops, "run_sandboxed", fake_run_sandboxed)
        monkeypatch.setattr(find_tools, "_search", lambda *args, **kwargs: ([], 0))
        setup_graph.adapter.get_workspace_for_thread = AsyncMock(return_value=Workspace(str(ws)))

        # Non-read-only command needing ask in interactive mode (rm triggers rule ask).
        cmd = f"rm -f {ws / 'out.txt'}"
        expected_note = bash_ops._rule_note(cmd, str(ws))
        assert expected_note.startswith("\n[Permission rules:")

        model = ScriptedModel(
            [call("bash", {"commands": cmd}, "sh-human"), AIMessage(content="Done.")],
            decision("complete", remaining=[], next_step=""),
        )
        compiled = compile_test_graph(
            build_agent_graph(model, bash_ops.build_bash_tools(setup_graph.adapter), setup_graph.adapter),
            checkpointer=MemorySaver()
        )
        cfg = {"configurable": {"thread_id": "demo-human", "ui_lang": "en"}, "recursion_limit": 100}
        await compiled.ainvoke(state(approval_mode="interactive"), cfg)
        snap = await compiled.aget_state(cfg)
        assert snap.next == ("await_approval",)
        pending = snap.values["pending_approval"]
        out_state = await compiled.ainvoke(
            Command(resume={"approved": True, "approval_id": pending["approval_id"]}),
            cfg,
        )
        tmsgs = _tool_messages(out_state)
        assert len(tmsgs) == 1
        assert tmsgs[0].content == "[Command succeeded with exit code 0]" + expected_note
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_rule_note_windows_consistency(tmp_path, monkeypatch):
    """Windows (`IS_WINDOWS=True`) shares the exact same `human_approved` gate in `bash()`."""
    ws = tmp_path / "ws"
    ws.mkdir()

    class _Adapter:
        _workspace_root = str(ws)

        async def get_workspace_for_thread(self, thread_id: str):
            return Workspace(str(ws))

    async def fake_run_sandboxed(command, **kwargs):
        return "[Command succeeded with exit code 0]"

    monkeypatch.setattr(platform_layer, "IS_WINDOWS", True)
    monkeypatch.setattr(bash_ops, "run_sandboxed", fake_run_sandboxed)

    bash_tool = bash_ops.build_bash_tools(_Adapter())[0]
    cmd = f"rm -f {ws / 'out.txt'}"

    token = sandbox.HUMAN_APPROVED_EXECUTION.set(False)
    try:
        out_auto = await bash_tool.ainvoke({"commands": cmd})
    finally:
        sandbox.HUMAN_APPROVED_EXECUTION.reset(token)
    assert "[Permission rules:" not in out_auto

    token = sandbox.HUMAN_APPROVED_EXECUTION.set(True)
    try:
        out_human = await bash_tool.ainvoke({"commands": cmd})
    finally:
        sandbox.HUMAN_APPROVED_EXECUTION.reset(token)
    assert out_human == "[Command succeeded with exit code 0]" + bash_ops._rule_note(cmd, str(ws))
    assert bash_ops._rule_note(cmd, str(ws), human_approved=False) == ""
