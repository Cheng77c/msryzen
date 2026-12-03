"""Behavior contracts for the default-off features.plan_tool switch and cleanup."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.checkpoint.memory import MemorySaver

from tests.helpers.request_scope import compile_test_graph
from tests.helpers.state import state_env
from topdown_agent.agent import continuation, hooks, prompts, run_wake, wake
from topdown_agent.agent import goal as goal_mode
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.graph import build_agent_graph
from topdown_agent.agent.state import AgentState
from topdown_agent.agent.tools import build_agent_tools
from topdown_agent.agent.tools import plan as plan_mod
from topdown_agent.config import preflight, settings

_PLAN_ITEMS = [{"step": "Convert raw file", "status": "in_progress"}]


class _BoundRecorder:
    def __init__(self, parent: _RecordingModel, tools: list[Any]) -> None:
        self._parent = parent
        self._names = [t.name for t in tools]
        self._schemas = [convert_to_openai_tool(t) for t in tools]

    def bind(self, **_kwargs: Any) -> _BoundRecorder:
        return self

    async def ainvoke(self, messages: list[Any], config: Any = None, **_kwargs: Any) -> AIMessage:
        self._parent.invocations.append({
            "messages": list(messages),
            "names": list(self._names),
            "schemas": self._schemas,
        })
        return next(self._parent._replies, AIMessage(content="Done."))


class _RecordingModel:
    def __init__(self, replies: list[AIMessage]) -> None:
        self._replies = iter(replies)
        self.invocations: list[dict[str, Any]] = []
        self.bound_tool_sets: list[list[str]] = []

    def bind_tools(self, tools: Any, **_kwargs: Any) -> _BoundRecorder:
        tool_list = list(tools)
        self.bound_tool_sets.append([t.name for t in tool_list])
        return _BoundRecorder(self, tool_list)

    def bind(self, **_kwargs: Any) -> _RecordingModel:
        return self

    async def ainvoke(self, messages: list[Any], config: Any = None, **_kwargs: Any) -> AIMessage:
        self.invocations.append({"messages": list(messages), "names": [], "schemas": []})
        return next(self._replies, AIMessage(content="Done."))


def _build_graph(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replies: list[AIMessage]):
    monkeypatch.setattr(hooks, "dispatch_turn_end", lambda *a, **k: None)
    monkeypatch.setattr(hooks, "dispatch_title", lambda *a, **k: None)
    monkeypatch.setattr(run_wake, "pending_for", lambda _tid: False)
    svc = Mock()
    svc.list_tools.return_value = []
    svc.locate.return_value = ("/bin/true", None)
    adapter = AgentAdapter(Mock(), svc, tmp_path / "ws")
    for meth in (
        "build_tree_context_cached",
        "build_recent_user_ops_block",
        "build_canvas_summary",
        "build_unresolved_failures_block",
        "build_active_sweeps_block",
    ):
        setattr(adapter, meth, AsyncMock(return_value=""))
    adapter.get_workspace_for_thread = AsyncMock(return_value=None)
    model = _RecordingModel(replies)
    tools = build_agent_tools(adapter)
    compiled = compile_test_graph(build_agent_graph(model, tools, adapter), checkpointer=MemorySaver())
    return compiled, model


def _write_app_yaml(state_dir: Path, text: str) -> Path:
    cfg = state_dir / "config" / "app.yaml"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(text, encoding="utf-8")
    return cfg


def _prep_preflight(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    state_dir = state_env(monkeypatch, tmp_path)
    settings.get_settings.cache_clear()
    monkeypatch.setenv("LLM_API_KEY", "sk-main")
    monkeypatch.setenv("LLM_PREFLIGHT_PROBE", "0")
    return state_dir


def _cfg(thread_id: str, lang: str = "en") -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id, "ui_lang": lang}, "recursion_limit": 60}


def test_plan_tool_default_false_when_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state_dir = _prep_preflight(monkeypatch, tmp_path)
    try:
        assert settings.plan_tool_enabled() is False
        report = preflight.build_report(probe=False)
        assert not report.has_fatal()
        item = next(i for i in report.items if i.domain == "features.plan_tool")
        assert item.level is preflight.Level.INFO
        assert item.fields == {"value": False, "source": "default"}

        for content in ("", "other_key: 1\n", "features: {}\n"):
            _write_app_yaml(state_dir, content)
            assert settings.plan_tool_enabled() is False

        _write_app_yaml(state_dir, "features:\n  plan_tool: true\n")
        assert settings.plan_tool_enabled() is True
        enabled_item = next(i for i in preflight.build_report(probe=False).items if i.domain == "features.plan_tool")
        assert enabled_item.fields == {"value": True, "source": "file"}
    finally:
        settings.get_settings.cache_clear()


@pytest.mark.parametrize(
    "yaml_text",
    [
        'features:\n  plan_tool: "true"\n',
        "features:\n  plan_tool: 1\n",
        "features:\n  plan_tool: 0\n",
        "features:\n  plan_tool: null\n",
        "features:\n  plan_tool: []\n",
        "features: true\n",
        "- invalid_root\n",
        "features: [\n",
    ],
)
def test_plan_tool_non_bool_rejected_with_file_and_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, yaml_text: str
) -> None:
    state_dir = _prep_preflight(monkeypatch, tmp_path)
    try:
        cfg_path = _write_app_yaml(state_dir, yaml_text)
        with pytest.raises(ValueError, match="features.plan_tool") as exc_info:
            settings.plan_tool_enabled()
        assert cfg_path.name in str(exc_info.value)

        report = preflight.build_report(probe=False)
        assert report.has_fatal()
        fatals = [i for i in report.items if i.level is preflight.Level.FATAL and i.domain == "features.plan_tool"]
        assert fatals and cfg_path.name in fatals[0].message and "features.plan_tool" in fatals[0].message
        with pytest.raises(SystemExit):
            preflight.run_preflight(probe=False)
    finally:
        settings.get_settings.cache_clear()


async def test_off_update_plan_not_bound(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state_env(monkeypatch, tmp_path)
    monkeypatch.setattr(goal_mode, "load", lambda _tid: None)
    compiled, model = _build_graph(tmp_path, monkeypatch, [AIMessage(content="Done.")])
    await compiled.ainvoke({"messages": [HumanMessage(content="Analyze.", id="u1")]}, _cfg("t-off-ord"))
    assert "update_plan" not in model.invocations[0]["names"]

    monkeypatch.setattr(
        goal_mode,
        "load",
        lambda _tid: {"goal_id": "g-1", "objective": "Analyze proteomics", "status": "active", "budget": {}},
    )
    compiled_goal, model_goal = _build_graph(tmp_path, monkeypatch, [AIMessage(content="Done.")])
    await compiled_goal.ainvoke({"messages": [HumanMessage(content="Start goal.", id="u2")]}, _cfg("t-off-goal"))
    assert "update_goal" in model_goal.invocations[0]["names"]
    assert "update_plan" not in model_goal.invocations[0]["names"]


async def test_off_update_plan_call_returns_tool_not_found_and_no_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_env(monkeypatch, tmp_path)
    events: list[str] = []
    monkeypatch.setattr(plan_mod, "_emit", lambda name, **_kw: events.append(name))
    call_msg = AIMessage(
        content="",
        tool_calls=[{"name": "update_plan", "args": {"items": _PLAN_ITEMS}, "id": "tc-off"}],
    )
    compiled, _ = _build_graph(tmp_path, monkeypatch, [call_msg, AIMessage(content="Handled.")])
    cfg = _cfg("t-off-call")
    result = await compiled.ainvoke({"messages": [HumanMessage(content="Plan it.", id="u1")]}, cfg)
    receipts = [m for m in result["messages"] if isinstance(m, ToolMessage) and m.tool_call_id == "tc-off"]
    assert len(receipts) == 1
    body = json.loads(receipts[0].content)
    assert body["ok"] is False and body["error_code"] == "TOOL_NOT_FOUND"
    snap = await compiled.aget_state(cfg)
    assert not snap.values.get("plan")
    assert snap.values.get("plan_tool_enabled") is False
    assert "plan_updated" not in events


async def test_off_no_plan_text_in_any_view(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state_env(monkeypatch, tmp_path)
    monkeypatch.setattr(goal_mode, "load", lambda _tid: None)
    plan_tool_desc = plan_mod.build_plan_tools(None)[0].description
    first_desc_line = plan_tool_desc.splitlines()[0]

    goal_text = goal_mode.prompt_block({"objective": "Quantify proteins", "budget": {}})
    wake_rendered = wake.render_wake_message(
        wake.WakePlan(deliver="run", mode="continue", objective=True),
        {"job_id": "j-1", "status": "COMPLETED", "name": "toppic"},
        lang="en",
        objective="Quantify proteins",
    )["content"]
    run_wake_text = run_wake.notice_text('{"ok": true}', lang="en")

    for label, text in (
        ("system_prompt", prompts.SYSTEM_PROMPT),
        ("goal_block", goal_text),
        ("wake_msg", wake_rendered),
        ("run_wake_notice", run_wake_text),
    ):
        assert "update_plan" not in text, label
        assert first_desc_line not in text, label

    compiled, model = _build_graph(tmp_path, monkeypatch, [AIMessage(content="Ok.")])
    await compiled.ainvoke({"messages": [HumanMessage(content="Inspect.", id="u1")]}, _cfg("t-x13"))
    sent_text = "\n".join(str(m.content) for m in model.invocations[0]["messages"] if isinstance(m, SystemMessage))
    schema_dump = json.dumps(model.invocations[0]["schemas"], ensure_ascii=False)
    assert "update_plan" not in sent_text
    assert first_desc_line not in sent_text
    assert "update_plan" not in schema_dump
    assert first_desc_line not in schema_dump


async def test_on_update_plan_bound_and_text_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, plan_tool_on: Path
) -> None:
    assert plan_tool_on.exists()
    state_env(monkeypatch, tmp_path)
    events: list[str] = []
    monkeypatch.setattr(plan_mod, "_emit", lambda name, **_kw: events.append(name))
    plan_tool_desc = plan_mod.build_plan_tools(None)[0].description.splitlines()[0]

    call_msg = AIMessage(
        content="",
        tool_calls=[{"name": "update_plan", "args": {"items": _PLAN_ITEMS}, "id": "tc-on"}],
    )
    compiled, model = _build_graph(tmp_path, monkeypatch, [call_msg, AIMessage(content="Updated.")])
    cfg = _cfg("t-on")
    result = await compiled.ainvoke({"messages": [HumanMessage(content="Plan it.", id="u1")]}, cfg)
    assert "update_plan" in model.invocations[0]["names"]
    assert plan_tool_desc in json.dumps(model.invocations[0]["schemas"], ensure_ascii=False)
    assert result.get("plan") == _PLAN_ITEMS
    assert result.get("plan_tool_enabled") is True
    assert "plan_updated" in events


async def test_plan_tool_on_ignores_external_state_dir(
    tmp_path: Path,
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    external_state = tmp_path_factory.mktemp("external-state")
    monkeypatch.setenv("STUDIO_STATE_DIR", str(external_state))
    cfg = request.getfixturevalue("plan_tool_on")
    assert cfg == tmp_path / "state" / "config" / "app.yaml"
    assert list(external_state.iterdir()) == []
    await test_on_update_plan_bound_and_text_present(tmp_path, monkeypatch, cfg)


async def test_switch_change_affects_only_new_threads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state_dir = state_env(monkeypatch, tmp_path)
    replies = [AIMessage(content="Reply 1."), AIMessage(content="Reply 2."), AIMessage(content="Reply 3.")]
    compiled, model = _build_graph(tmp_path, monkeypatch, replies)

    # Thread A starts with plan_tool off; mid-run switch enable must not mutate Thread A.
    await compiled.ainvoke({"messages": [HumanMessage(content="T1.", id="a1")]}, _cfg("thread-a"))
    _write_app_yaml(state_dir, "features:\n  plan_tool: true\n")
    await compiled.ainvoke({"messages": [HumanMessage(content="T2.", id="a2")]}, _cfg("thread-a"))
    await compiled.ainvoke({"messages": [HumanMessage(content="T1 new.", id="b1")]}, _cfg("thread-b"))

    t1_schemas = json.dumps(model.invocations[0]["schemas"], sort_keys=True, ensure_ascii=False)
    t2_schemas = json.dumps(model.invocations[1]["schemas"], sort_keys=True, ensure_ascii=False)
    assert t1_schemas == t2_schemas
    assert "update_plan" not in model.invocations[1]["names"]
    assert "update_plan" in model.invocations[2]["names"]

    # Thread C starts with plan_tool on; deleting app.yaml keeps Thread C enabled, new Thread D off.
    replies_on = [AIMessage(content="R1."), AIMessage(content="R2."), AIMessage(content="R3.")]
    compiled_on, model_on = _build_graph(tmp_path, monkeypatch, replies_on)
    await compiled_on.ainvoke({"messages": [HumanMessage(content="T1.", id="c1")]}, _cfg("thread-c"))
    (state_dir / "config" / "app.yaml").unlink()
    await compiled_on.ainvoke({"messages": [HumanMessage(content="T2.", id="c2")]}, _cfg("thread-c"))
    await compiled_on.ainvoke({"messages": [HumanMessage(content="T1 new.", id="d1")]}, _cfg("thread-d"))

    c1_schemas = json.dumps(model_on.invocations[0]["schemas"], sort_keys=True, ensure_ascii=False)
    c2_schemas = json.dumps(model_on.invocations[1]["schemas"], sort_keys=True, ensure_ascii=False)
    assert c1_schemas == c2_schemas
    assert "update_plan" in model_on.invocations[1]["names"]
    assert "update_plan" not in model_on.invocations[2]["names"]


async def test_plan_check_and_plan_origin_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, plan_tool_on: Path
) -> None:
    assert plan_tool_on.exists()
    assert not hasattr(continuation, "plan_check")
    assert "plan_origin" not in AgentState.__annotations__

    state_env(monkeypatch, tmp_path)
    replies = [
        AIMessage(content="", tool_calls=[{"name": "update_plan", "args": {"items": _PLAN_ITEMS}, "id": "p1"}]),
        AIMessage(content="", tool_calls=[{
            "name": "write_file", "args": {"file_path": "out.txt", "text": "ok"}, "id": "w1",
        }]),
        AIMessage(content="Work finished."),
    ]
    compiled, model = _build_graph(tmp_path, monkeypatch, replies)
    result = await compiled.ainvoke({"messages": [HumanMessage(content="Run.", id="u1")]}, _cfg("t-no-plan-check"))
    assert len(model.invocations) == 3
    assert "plan_origin" not in result
    assert not any(continuation.is_notice(m) for m in result["messages"])
