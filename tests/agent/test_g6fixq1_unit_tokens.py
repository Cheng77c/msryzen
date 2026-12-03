"""Token-per-unit-of-progress fixes (g6fixQ1): closing-style receipts,
first-segment repeated observation, and the sub-task closing summary."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import StructuredTool

from tests.agent import test_continuation_review_a2 as _cr
from tests.agent.test_continuation_review_a2 import CFG, ScriptedModel, call, decision, state
from tests.helpers.request_scope import compile_test_graph
from tests.helpers.state import state_env
from topdown_agent.agent.tools import find_tools as find_tools_mod
from topdown_agent.agent.tools import knowledge as knowledge_mod
from topdown_agent.agent.tools import plan as plan_mod
from topdown_agent.agent.tools import task as task_mod

globals()["setup_graph"] = _cr.setup_graph


# ── 2a. load_skill receipts ────────────────────────────────────────────────────────────


def _load_skill():
    from topdown_agent.agent.tools.knowledge import build_knowledge_tools
    adapter = MagicMock()
    adapter.get_workspace_for_thread = AsyncMock(return_value=None)
    return next(t for t in build_knowledge_tools(adapter) if t.name == "load_skill")


def _cfg(tid: str) -> dict:
    return {"configurable": {"thread_id": tid}}


@pytest.fixture
def skills_dir(tmp_path, monkeypatch):
    from topdown_agent.runtime import skills
    state_env(monkeypatch, tmp_path)
    d = tmp_path / "skills"
    for name in ("result-analysis", "result-report", "quality-control", "plotting"):
        (d / name).mkdir(parents=True)
        (d / name / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: d {name}\n---\n# {name}\nbody of {name}\n")
    monkeypatch.setattr(skills, "_DEFAULT_DIR", d)
    getattr(knowledge_mod, "_MISSING_SKILLS", {}).clear()
    return d


@pytest.mark.asyncio
async def test_a_missing_skill_is_said_not_to_exist_with_close_names(skills_dir) -> None:
    receipt = json.loads(await _load_skill().ainvoke({"name": "result-analyzis"}, _cfg("q1-a")))
    assert receipt["error_code"] == "SKILL_NOT_FOUND"
    out = receipt["message"]
    assert "result-analysis" in out
    assert out.count("Closest existing skills:") == 1
    listed = out.split("Closest existing skills:")[1].split(".")[0].split(",")
    assert 1 <= len(listed) <= 3
    assert "plotting" not in out


@pytest.mark.asyncio
async def test_a_second_call_for_the_same_missing_name_says_stop(skills_dir) -> None:
    tool = _load_skill()
    first = await tool.ainvoke({"name": "no-such"}, _cfg("q1-b"))
    second = await tool.ainvoke({"name": "no-such"}, _cfg("q1-b"))
    repeat = json.loads(second)
    assert repeat["error_code"] == "SKILL_NOT_FOUND" and "already reported" in repeat["message"]
    assert "Do not call load_skill with this name again" in repeat["next_step"]
    assert len(second) <= len(first) + 80 and "already reported" not in first
    other = await tool.ainvoke({"name": "no-such"}, _cfg("q1-b-other-thread"))
    assert "already reported" not in other


@pytest.mark.asyncio
async def test_the_repeat_receipt_counts_loads_of_that_skill(skills_dir) -> None:
    tool = _load_skill()
    cfg = _cfg("q1-c")
    await tool.ainvoke({"name": "plotting"}, cfg)
    await tool.ainvoke({"name": "quality-control"}, cfg)
    await tool.ainvoke({"name": "result-report"}, cfg)
    again = await tool.ainvoke({"name": "result-report"}, cfg)
    assert "第 1 次整份加载时返回" in again, again
    assert "第 3 次" not in again
    reloaded = await tool.ainvoke({"name": "result-report", "reload": True}, cfg)
    assert "body of result-report" in reloaded
    again2 = await tool.ainvoke({"name": "result-report"}, cfg)
    assert "第 2 次整份加载时返回" in again2, again2


# ── 2b. find_tools empty search ────────────────────────────────────────────────────────


def _find_tools(tmp_path: Path):
    adapter = MagicMock()
    adapter.get_workspace_for_thread = AsyncMock(return_value=SimpleNamespace(root=tmp_path))
    return find_tools_mod.build_find_tools(adapter)[0]


@pytest.mark.asyncio
async def test_an_empty_search_ends_the_search_and_a_repeat_is_shorter(tmp_path, monkeypatch) -> None:
    state_env(monkeypatch, tmp_path / "s")
    getattr(find_tools_mod, "_EMPTY_SEARCHES", {}).clear()
    monkeypatch.setattr(find_tools_mod, "_search", lambda *a, **k: ([], 0))
    monkeypatch.setattr(find_tools_mod, "_filtered_out", lambda *a, **k: [])
    tool = _find_tools(tmp_path)
    cfg = _cfg("q1-ft")
    first = json.loads(await tool.ainvoke(
        {"op": "search", "query": "zzz-nothing", "family": "bottom-up"}, cfg))
    second = json.loads(await tool.ainvoke(
        {"op": "search", "query": "zzz-nothing", "family": "bottom-up"}, cfg))
    assert "换说法重搜不会改变结果" in first["message"] and "choose" not in first["message"]
    assert "不要再搜" in second["message"] and "choose" not in second["message"]
    assert len(second["message"]) < len(first["message"])
    # Tools left out only by the family filter: removing the filter does help, keep that advice.
    monkeypatch.setattr(find_tools_mod, "_filtered_out", lambda *a, **k: ["hidden-tool"])
    held = json.loads(await tool.ainvoke({"op": "search", "query": "x", "family": "td"}, _cfg("q1-ft-2")))
    assert "去掉 family" in held["message"] and "hidden-tool" in held["message"]
    # A pack that failed to load can be repaired: the search is how the repair is confirmed.
    monkeypatch.setattr(find_tools_mod, "_filtered_out", lambda *a, **k: [])
    monkeypatch.setattr(find_tools_mod.registry, "view", lambda root: SimpleNamespace(
        tools={}, disabled={}, invalid={"broken-pack": "bad manifest"}), raising=False)
    broken = json.loads(await tool.ainvoke({"op": "search", "query": "y"}, _cfg("q1-ft-3")))
    assert "不要再搜" not in broken["message"] and "换说法重搜不会改变结果" not in broken["message"]


# ── 2c. update_plan unchanged ──────────────────────────────────────────────────────────

_PLAN = [{"step": "a", "status": "completed"}, {"step": "b", "status": "pending"}]


def test_an_unchanged_plan_gets_a_one_line_reply() -> None:
    out = json.loads(plan_mod.plan_unchanged_reply(list(map(dict, _PLAN)), list(map(dict, _PLAN)), ""))
    assert out["message"] == "计划未变化，状态变化时再更新。"
    assert "plan" not in json.dumps(out["data"])


def test_a_note_only_change_echoes_only_the_note() -> None:
    out = json.loads(plan_mod.plan_unchanged_reply(list(map(dict, _PLAN)), list(map(dict, _PLAN)), "第 2 步改了说明"))
    assert out["data"] == {"note": "第 2 步改了说明"} and "step" not in json.dumps(out)


def test_a_changed_plan_gets_the_full_reply() -> None:
    changed = [{"step": "a", "status": "completed"}, {"step": "b", "status": "completed"}]
    assert plan_mod.plan_unchanged_reply(list(map(dict, _PLAN)), changed, "") is None
    assert plan_mod.plan_unchanged_reply(None, changed, "") is None


async def test_the_graph_keeps_the_plan_and_shortens_the_reply(setup_graph, plan_tool_on) -> None:
    items = [{"step": "inspect", "status": "in_progress"}, {"step": "write", "status": "pending"}]
    graph, model = setup_graph([
        call("update_plan", {"items": items}, "p1"),
        call("update_plan", {"items": items}, "p2"),
        AIMessage(content="Done planning."),
    ], decision("complete", remaining=[], next_step=""))
    result = await graph.ainvoke(state(), {**CFG, "configurable": {**CFG["configurable"], "thread_id": "q1-plan"}})
    receipts = {m.tool_call_id: m.content for m in result["messages"] if isinstance(m, ToolMessage)}
    assert "inspect" in receipts["p1"]
    second = json.loads(receipts["p2"])
    assert "计划未变化" in second["message"] and "inspect" not in receipts["p2"]
    assert result["plan"] == items


# ── 2d. repeated observation in the first segment ──────────────────────────────────────


def _graph_with(setup_graph, tools_extra, replies, review):
    from langgraph.checkpoint.memory import MemorySaver

    from topdown_agent.agent.graph import build_agent_graph
    from topdown_agent.agent.tools.file_ops import build_file_tools
    model = ScriptedModel(replies, review)
    tools = build_file_tools(setup_graph.adapter) + tools_extra
    return compile_test_graph(build_agent_graph(model, tools, setup_graph.adapter), checkpointer=MemorySaver()), model


def _fake_load_skill() -> StructuredTool:
    async def load_skill(name: str) -> str:
        return f"skill '{name}': content unchanged"
    return StructuredTool.from_function(coroutine=load_skill, name="load_skill", description="fake")


async def test_seventy_rounds_with_a_new_write_each_are_not_repeats(
    setup_graph, monkeypatch, tmp_path, file_workspace,
) -> None:
    monkeypatch.setenv("STUDIO_CHAT_CONTINUATION_MAX_RESUMES", "3")
    replies = [call("write_file", {"file_path": f"out/{i}.txt", "text": f"v{i}"}, f"w{i}") for i in range(70)]
    replies.append(AIMessage(content="All seventy files are written."))
    graph, model = _graph_with(setup_graph, [], replies, decision("complete", remaining=[], next_step=""))
    await file_workspace(setup_graph.adapter, "q1-70")
    cfg = {**CFG, "recursion_limit": 2000, "configurable": {**CFG["configurable"], "thread_id": "q1-70"}}
    await graph.ainvoke(state(), cfg)
    assert len(model.calls) == 71
    assert (tmp_path / "out" / "69.txt").exists()
    assert model.reviews <= 1  # only the closing check of the candidate ending, never a loop stop


BASELINE_RESUMED = (4, 2)  # measured on 5c88c876


# ── 3. sub-task closing summary ────────────────────────────────────────────────────────


class _Scripted:
    def __init__(self, script):
        self.script = list(script)
        self.seen: list[list] = []

    async def ainvoke(self, messages, config=None):
        self.seen.append(list(messages))
        return self.script[min(len(self.seen) - 1, len(self.script) - 1)]


class _Reader:
    name = "read_file"

    async def ainvoke(self, args, config=None):
        return json.dumps({"ok": True, "kind": "data", "data": "line about X"})


def _task(monkeypatch, root: Path, sub: _Scripted, closing: _Scripted):
    monkeypatch.setattr(task_mod, "_bound_model", lambda subtools: sub)
    monkeypatch.setattr(task_mod, "_summary_model", lambda: closing, raising=False)
    adapter = MagicMock()
    adapter.get_workspace_for_thread = AsyncMock(return_value=SimpleNamespace(root=root))
    return task_mod.build_task_tools(adapter, [_Reader()])[0]


async def _run_task(tool) -> dict:
    return json.loads(await tool.ainvoke({"instruction": "find X"}, {"configurable": {"thread_id": "q1-t"}}))


@pytest.mark.asyncio
async def test_a_used_up_budget_still_hands_back_a_summary(tmp_path, monkeypatch) -> None:
    sub = _Scripted([AIMessage(content="", tool_calls=[
        {"name": "read_file", "args": {"file_path": "a"}, "id": "r1", "type": "tool_call"}])])
    closing = _Scripted([AIMessage(content="X appears in a; nothing else was found.")])
    result = await _run_task(_task(monkeypatch, tmp_path, sub, closing))
    assert result["data"]["stopped_by"] == "budget"
    assert result["data"]["summary"] == "X appears in a; nothing else was found."
    assert len(closing.seen) == 1
    sent = "\n".join(str(m.content) for m in closing.seen[0])
    assert "line about X" in sent
    assert not any(getattr(m, "tool_calls", None) for m in closing.seen[0])


@pytest.mark.asyncio
async def test_the_closing_summary_is_capped(tmp_path, monkeypatch) -> None:
    sub = _Scripted([AIMessage(content="", tool_calls=[
        {"name": "read_file", "args": {"file_path": "a"}, "id": "r1", "type": "tool_call"}])])
    closing = _Scripted([AIMessage(content="y" * 9000)])
    result = await _run_task(_task(monkeypatch, tmp_path, sub, closing))
    assert len(result["data"]["summary"]) == task_mod.TASK_SUMMARY_MAX_CHARS


@pytest.mark.asyncio
async def test_a_finished_task_makes_no_closing_call(tmp_path, monkeypatch) -> None:
    sub = _Scripted([AIMessage(content="found it")])
    closing = _Scripted([AIMessage(content="should not be used")])
    result = await _run_task(_task(monkeypatch, tmp_path, sub, closing))
    assert result["data"]["stopped_by"] == "done" and result["data"]["summary"] == "found it"
    assert closing.seen == []
