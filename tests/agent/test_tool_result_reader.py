"""The one reader of a tool result (L2 §4.4) and the status the tools node derives from it (§4.1).

Attack list: E2 (a bash command's non-zero exit is not a tool error), E3 (``NEEDS_DECISION`` is not a
failure), E5 (a failed result reaches the model as ``is_error: true``).
"""
from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from tests.helpers.request_scope import invoke_tools_node
from tests.models.conftest import ANTHROPIC_RECORD, activate_records, record_dict, state_dir  # noqa: F401 - fixtures
from topdown_agent.agent import capabilities, compaction, tool_registry, tool_result_storage
from topdown_agent.agent.graph import _apply_l0_to_tool_messages, build_agent_graph
from topdown_agent.agent.tool_result import Outcome, outcome
from topdown_agent.models import factory
from topdown_agent.models.config import ModelRecord

FAILED = json.dumps({"ok": False, "error_code": "FILE_NOT_FOUND", "message": "No file a.txt.",
                     "next_step": "List the directory and use a name it shows."})
NEEDS_DECISION = json.dumps({"ok": False, "kind": "run_preflight", "status": "NEEDS_DECISION",
                             "message": "Pick the database.", "data": {}})
BASH_EXIT_1 = "grep: no match\n[Command failed with exit code 1]"


def _msg(content: Any, *, name: str = "read_file", status: str = "success") -> ToolMessage:
    return ToolMessage(content=content, tool_call_id="c1", name=name, status=status)


@pytest.mark.parametrize(("content", "status", "expected"), [
    ('{"ok": true}', "error", Outcome.FAILED),
    (FAILED, "success", Outcome.FAILED),
    (NEEDS_DECISION, "success", Outcome.PENDING_DECISION),
    ('{"ok": true, "status": "background", "job_id": "j1"}', "success", Outcome.BACKGROUND),
    ('{"ok": true, "kind": "data"}', "success", Outcome.OK),
    ("plain text output", "success", Outcome.OK),
    ("[1, 2]", "success", Outcome.OK),
    ([{"type": "text", "text": "an image block"}], "success", Outcome.OK),
    # Shapes that are no longer produced are not recognised (CLAUDE D12).
    ("Error: file not found", "success", Outcome.OK),
    ("No skill named 'x': it does not exist.", "success", Outcome.OK),
])
def test_outcome(content: Any, status: str, expected: Outcome) -> None:
    assert outcome(_msg(content, status=status)) is expected


def test_needs_decision_not_failed() -> None:
    m = _msg(NEEDS_DECISION, name="run_workflow")
    assert outcome(m) is Outcome.PENDING_DECISION
    assert outcome(m) is not Outcome.FAILED


# ── the tools node ───────────────────────────────────────────────────────────

class _FakeTool:
    def __init__(self, name: str, result: str) -> None:
        self.name = name
        self._result = result

    async def ainvoke(self, args: dict, config: Any = None) -> str:
        return self._result


async def _run_tools(monkeypatch: pytest.MonkeyPatch, tools: list[_FakeTool]) -> list[ToolMessage]:
    for t in tools:
        monkeypatch.setitem(tool_registry.TOOL_POLICY, t.name,
                            tool_registry.ToolPolicy(risk="low", read_only=False))
    adapter = Mock()
    adapter._workspace_root = ""
    adapter.get_workspace_for_thread = AsyncMock(return_value=None)
    model = Mock()
    model.bind_tools = Mock(return_value=Mock())
    node = build_agent_graph(model, tools, adapter).nodes["tools"].runnable
    last_ai = AIMessage(content="", id="ai-1", tool_calls=[
        {"name": t.name, "args": {}, "id": f"toolu_{i}", "type": "tool_call"} for i, t in enumerate(tools)])
    state = {"messages": [last_ai], "elevated_paths": [],
             "batch_verdicts": {tc["id"]: {"action": "execute"} for tc in last_ai.tool_calls}}
    cmd = await invoke_tools_node(node, state, {"configurable": {"thread_id": "t-reader"}})
    return list(cmd.update["messages"])


@pytest.mark.asyncio
async def test_tools_node_sets_error_status_from_the_reader(monkeypatch: pytest.MonkeyPatch) -> None:
    out = await _run_tools(monkeypatch, [
        _FakeTool("t_failed", FAILED), _FakeTool("t_ok", '{"ok": true, "kind": "data"}'),
        _FakeTool("run_workflow", NEEDS_DECISION)])
    assert [m.status for m in out] == ["error", "success", "success"]


@pytest.mark.asyncio
async def test_bash_nonzero_not_error(monkeypatch: pytest.MonkeyPatch) -> None:
    [m] = await _run_tools(monkeypatch, [_FakeTool("bash", BASH_EXIT_1)])
    assert m.status == "success"
    assert outcome(m) is Outcome.OK
    # The exit code still decides whether the command finished cleanly.
    assert tool_result_storage.final_receipt(str(m.content)) == "[Command failed with exit code 1]"
    assert (tool_result_storage.final_receipt("ok\n[Command succeeded with exit code 0]")
            == "[Command succeeded with exit code 0]")


def test_spilled_result_keeps_its_status(tmp_path: Any) -> None:
    big = _msg(json.dumps({"ok": False, "error_code": "X", "message": "m" * 200_000, "next_step": "n"}),
               status="error")
    [out] = _apply_l0_to_tool_messages([big], workspace_root=str(tmp_path), thread_id="t")
    assert out.content != big.content
    assert out.status == "error"


# ── E5: the status reaches the model as is_error ─────────────────────────────

def _request_blocks(results: list[ToolMessage]) -> list[dict[str, Any]]:
    history: list[BaseMessage] = [
        HumanMessage("go"),
        AIMessage(content="", tool_calls=[{"name": m.name, "args": {}, "id": m.tool_call_id} for m in results]),
        *results,
        HumanMessage("next"),
    ]
    payload = factory.get_model("main").bound._get_request_payload(history)
    return [b for b in payload["messages"][-1]["content"] if b["type"] == "tool_result"]


@pytest.mark.asyncio
async def test_failed_result_reaches_the_model_as_is_error(
        monkeypatch: pytest.MonkeyPatch, activate_records: Any) -> None:  # noqa: F811 - the imported fixture, requested by name
    activate_records({"main": ModelRecord.model_validate(record_dict(ANTHROPIC_RECORD))})
    out = await _run_tools(monkeypatch, [_FakeTool("t_failed", FAILED),
                                         _FakeTool("t_ok", '{"ok": true, "kind": "data"}')])
    assert [b["is_error"] for b in _request_blocks(out)] == [True, False]
    # Mutation: without the status the failure is indistinguishable on the wire.
    stripped = [m.model_copy(update={"status": "success"}) for m in out]
    assert [b["is_error"] for b in _request_blocks(stripped)] == [False, False]


# ── the callers read the same outcome ────────────────────────────────────────


@pytest.mark.parametrize(("message", "failed"), [
    (_msg(FAILED), True),
    (_msg("hello", status="error"), True),
    (_msg("Error: text that is no longer a failure shape"), False),
    (_msg("No skill named 'x'", name="load_skill"), False),
    (_msg("This file contains binary data", name="read_file"), True),
])
def test_compaction_reads_the_outcome(message: ToolMessage, failed: bool) -> None:
    assert compaction._call_failed(message) is failed


def test_capability_capture_skips_a_failed_load(monkeypatch: pytest.MonkeyPatch) -> None:
    manifest = Mock()
    manifest.dir = Mock()
    manifest.resources = []
    from topdown_agent.runtime import skills
    monkeypatch.setattr(skills, "discover", lambda: {"s1": manifest})
    calls = [{"id": "c1", "name": "load_skill", "args": {"name": "s1"}}]
    failed = ToolMessage(content="card text", tool_call_id="c1", name="load_skill", status="error")
    assert capabilities.capture(calls, [failed], {}) == {}


@pytest.mark.asyncio
async def test_a_failed_sub_agent_call_reaches_its_model_as_is_error(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Any, activate_records: Any) -> None:  # noqa: F811 - the fixture
    from types import SimpleNamespace

    from topdown_agent.agent.tools import task as task_mod

    activate_records({"main": ModelRecord.model_validate(record_dict(ANTHROPIC_RECORD))})
    seen: list[list[BaseMessage]] = []

    class _Scripted:
        async def ainvoke(self, messages: list[BaseMessage], config: Any = None) -> AIMessage:
            seen.append(list(messages))
            if len(seen) == 1:
                return AIMessage(content="", tool_calls=[
                    {"name": "no_such_tool", "args": {}, "id": "toolu_s1", "type": "tool_call"}])
            return AIMessage(content="done")

    monkeypatch.setattr(task_mod, "_bound_model", lambda subtools: _Scripted())
    adapter = Mock()
    adapter.get_workspace_for_thread = AsyncMock(return_value=SimpleNamespace(root=tmp_path))
    tool = task_mod.build_task_tools(adapter, [])[0]
    await tool.ainvoke({"instruction": "look around"}, {"configurable": {"thread_id": "t-sub"}})
    second = seen[1]
    assert [m.status for m in second if isinstance(m, ToolMessage)] == ["error"]
    payload = factory.get_model("main").bound._get_request_payload(second)
    blocks = [b for b in payload["messages"][-1]["content"] if b["type"] == "tool_result"]
    assert [b["is_error"] for b in blocks] == [True]
