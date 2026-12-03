"""P5-W3: the agent follows the window that sent the message, and edit_workflow
is conditional on its target tab only.

Message hint shape (the carrier W2 fills in): ``HumanMessage.additional_kwargs["window_hint"]
= {"panel": str, "tab_id": str, "selection": [step_id, ...]}``. A message without it
(an old client, a script) falls back to the document's shared active tab.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from tests.helpers.request_scope import compile_test_graph
from tests.helpers.state import make_job_store
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.canvas_summary import pick_active_tab, window_hint_from_messages
from topdown_agent.agent.graph import build_agent_graph
from topdown_agent.agent.tools import build_agent_tools
from topdown_agent.agent.tools.run_workflow import _pick_tab
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore

TID = "t-w3"
CFG = {"configurable": {"thread_id": TID}}


class _FakeService:
    def list_tools(self) -> list[str]:
        return []

    def locate(self, spec: Any) -> tuple[str, str | None]:
        return "/bin/true", None


def _tab(tab_id: str, step: str, **extra: Any) -> dict:
    return {"tab_id": tab_id, "panel": "bottom-up", "title": tab_id, "origin": "user",
            "steps": [{"step_id": step, "tool": "msconvert", "params": {}}],
            "edges": [], "positions": {}, "runs": [], "selection": [], **extra}


def _doc(*tabs: dict, active: str = "tab-A") -> dict:
    return {"schema_version": 3, "active_tab_id": active,
            "panel_active": {"top-down": None, "bottom-up": active}, "tabs": list(tabs),
            "updated_at": "2026-10-03T00:00:00+00:00"}


@pytest_asyncio.fixture
async def adapter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AgentAdapter:  # type: ignore[misc]
    monkeypatch.setenv("TOPDOWN_TEMPLATES_DIR", str(tmp_path / "tpl"))
    store = await make_job_store(tmp_path)
    jm = JobManager(service=_FakeService(), workspace_root=tmp_path,
                    store=store, lineage_store=LineageStore())
    yield AgentAdapter(jm, _FakeService(), tmp_path)
    await store.close()


async def _seed(adapter: AgentAdapter, doc: dict | None = None) -> None:
    await adapter._jm._store.save_graph_doc(
        TID, doc or _doc(_tab("tab-A", "a1"), _tab("tab-B", "b1"), active="tab-A"))


def _hint(tab_id: str, **extra: Any) -> dict:
    return {"panel": "bottom-up", "tab_id": tab_id, "selection": [], **extra}


# ── 2. the three readers follow the message's hint ───────────────────────────

def test_pick_active_tab_follows_the_hint_and_falls_back_without_one() -> None:
    snap = {"tabs": [{"tab_id": "tab-A"}, {"tab_id": "tab-B"}], "active_tab_id": "tab-A"}
    assert pick_active_tab(snap, _hint("tab-B"))["tab_id"] == "tab-B"
    assert pick_active_tab(snap)["tab_id"] == "tab-A"            # old client: the shared pointer
    assert pick_active_tab(snap, _hint("tab-gone"))["tab_id"] == "tab-A"   # not open: fall back


def test_the_hint_is_read_from_the_last_human_message_only() -> None:
    old = HumanMessage(content="x", additional_kwargs={"window_hint": _hint("tab-A")})
    new = HumanMessage(content="y", additional_kwargs={"window_hint": _hint("tab-B", selection=["b1"])})
    assert window_hint_from_messages([old, AIMessage(content="ok"), new])["tab_id"] == "tab-B"
    assert window_hint_from_messages([HumanMessage(content="z")]) is None
    assert window_hint_from_messages([HumanMessage(content="z", additional_kwargs={"window_hint": "junk"})]) is None


def test_system_injected_turns_keep_the_latest_hint_of_a_real_message() -> None:
    # REVIEW-B P1-1: a run_wake / goal turn carries no hint; the window that started it still counts
    sent = HumanMessage(content="x", additional_kwargs={"window_hint": _hint("tab-B")})
    notice = HumanMessage(content="run finished")
    assert window_hint_from_messages([sent, AIMessage(content="ok"), notice])["tab_id"] == "tab-B"
    newer = HumanMessage(content="y", additional_kwargs={"window_hint": _hint("tab-C")})
    assert window_hint_from_messages([sent, notice, newer, notice])["tab_id"] == "tab-C"


@pytest.mark.asyncio
async def test_two_windows_with_different_active_tabs_each_get_their_own_tab(adapter: AgentAdapter) -> None:
    await _seed(adapter)                                          # the document points at tab-A
    win_b = await adapter.build_canvas_summary(TID, hint=_hint("tab-B", selection=["b1"]))
    win_a = await adapter.build_canvas_summary(TID, hint=_hint("tab-A"))
    old = await adapter.build_canvas_summary(TID)
    assert "[tab_id=tab-B]" in win_b and "selected: b1" in win_b and "tab-A" not in win_b
    assert "[tab_id=tab-A]" in win_a
    assert "[tab_id=tab-A]" in old                                # no hint: the shared active tab


@pytest.mark.asyncio
async def test_a_hint_naming_a_closed_tab_falls_back_and_says_so(adapter: AgentAdapter) -> None:
    await _seed(adapter, _doc(_tab("tab-A", "a1"), _tab("tab-B", "b1", closed_at="2026-10-03T08:00:00+00:00")))
    out = await adapter.build_canvas_summary(TID, hint=_hint("tab-B"))
    assert "[tab_id=tab-A]" in out
    assert "tab-B" in out and "not open" in out                   # the note names the tab it could not use
    gone = await adapter.build_canvas_summary(TID, hint=_hint("tab-nowhere"))
    assert "[tab_id=tab-A]" in gone and "tab-nowhere" in gone and "not open" in gone


@pytest.mark.asyncio
async def test_run_dag_without_tab_id_targets_the_hinted_tab(adapter: AgentAdapter) -> None:
    await _seed(adapter)
    assert await adapter.default_run_tab_id(TID, "bottom-up") == "tab-A"          # no hint
    adapter.set_window_hint(TID, _hint("tab-B"))
    assert await adapter.default_run_tab_id(TID, "bottom-up") == "tab-B"
    adapter.set_window_hint(TID, _hint("tab-gone"))
    assert await adapter.default_run_tab_id(TID, "bottom-up") == "tab-A"          # not open: fall back
    adapter.set_window_hint(TID, None)
    assert await adapter.default_run_tab_id(TID, "bottom-up") == "tab-A"


def test_run_workflow_picks_the_hinted_tab_when_the_agent_has_none() -> None:
    doc = _doc(_tab("tab-A", "a1"), _tab("tab-B", "b1"), active="tab-A")
    assert _pick_tab(doc, None, _hint("tab-B"))["tab_id"] == "tab-B"
    assert _pick_tab(doc, None)["tab_id"] == "tab-A"
    assert _pick_tab(doc, None, _hint("tab-gone"))["tab_id"] == "tab-A"
    assert _pick_tab(doc, "tab-A", _hint("tab-B"))["tab_id"] == "tab-A"            # an explicit id wins
    doc["agent_tab_id"] = "tab-A"
    assert _pick_tab(doc, None, _hint("tab-B"))["tab_id"] == "tab-A"               # the agent's own tab first


@pytest.mark.asyncio
async def test_the_reason_node_hands_the_message_hint_to_the_summary_and_the_tools(tmp_path: Path) -> None:
    jm = MagicMock()
    jm._store = MagicMock()
    adapter = AgentAdapter(jm, MagicMock(), tmp_path / "ws")
    for name in ("build_tree_context_cached", "build_recent_user_ops_block",
                 "build_unresolved_failures_block", "build_active_sweeps_block"):
        setattr(adapter, name, AsyncMock(return_value=""))
    adapter.build_canvas_summary = AsyncMock(return_value="")
    adapter.get_workspace_for_thread = AsyncMock(return_value=None)
    bound = MagicMock()
    bound.ainvoke = AsyncMock(return_value=AIMessage(content="done."))
    side = MagicMock()
    side.ainvoke = AsyncMock(return_value=AIMessage(content=""))
    binds = iter([bound])
    model = MagicMock()
    model.bind_tools = MagicMock(side_effect=lambda *a, **k: next(binds, side))
    model.ainvoke = AsyncMock(return_value=AIMessage(content="summary"))
    compiled = compile_test_graph(
        build_agent_graph(model, build_agent_tools(adapter), adapter),
        checkpointer=MemorySaver(),
    )

    msg = HumanMessage(content="hi", additional_kwargs={"window_hint": _hint("tab-B", selection=["b1"])})
    await compiled.ainvoke({"messages": [msg], "approval_mode": "auto",
                            "pending_approval": None}, CFG)

    assert adapter.build_canvas_summary.await_args.kwargs["hint"]["tab_id"] == "tab-B"
    assert adapter.window_hint(TID)["tab_id"] == "tab-B"          # what the run tools read


# ── 3. edit_workflow: the premise is the target tab's rev ────────────────────

async def _edit(adapter: AgentAdapter, ops: list[dict], **extra: Any) -> dict:
    tool = next(t for t in build_agent_tools(adapter) if t.name == "edit_workflow")
    return json.loads(await tool.ainvoke({"ops": ops, **extra}, CFG))


def _race(adapter: AgentAdapter, mutate, *, every_time: bool) -> list[str]:
    store = adapter._jm._store
    real = store.save_graph_doc
    log: list[str] = []
    state = {"n": 0}

    async def wrapped(thread_id: str, doc: dict, **kw: Any):
        if every_time or state["n"] == 0:
            current = await store.get_graph_doc(thread_id)
            mutate(current, state["n"])
            await real(thread_id, current)                       # another window's write
        state["n"] += 1
        try:
            out = await real(thread_id, doc, **kw)
        except Exception as exc:
            log.append(f"failed {type(exc).__name__}")
            raise
        log.append("ok")
        return out

    store.save_graph_doc = wrapped  # type: ignore[method-assign]
    return log


def _touch_other_tab(d: dict, n: int) -> None:
    next(t for t in d["tabs"] if t["tab_id"] == "tab-B")["steps"].append(
        {"step_id": f"b-extra{n}", "tool": "msconvert", "params": {}})


@pytest.mark.asyncio
async def test_a_change_to_another_tab_does_not_make_the_edit_conflict(adapter: AgentAdapter) -> None:
    await _seed(adapter)
    log = _race(adapter, _touch_other_tab, every_time=False)
    env = await _edit(adapter, [{"op": "add_step", "step_id": "z", "tool": "msconvert"}], tab_id="tab-A")
    assert env["ok"] is True, env
    assert log == ["ok"], log                                     # written once, no 409 and no replay
    doc = await adapter._jm._store.get_graph_doc(TID)
    tabs = {t["tab_id"]: t for t in doc["tabs"]}
    assert [s["step_id"] for s in tabs["tab-A"]["steps"]] == ["a1", "z"]
    assert [s["step_id"] for s in tabs["tab-B"]["steps"]] == ["b1", "b-extra0"]   # the other write survived


@pytest.mark.asyncio
async def test_other_tabs_changing_on_every_write_never_make_it_workflow_busy(adapter: AgentAdapter) -> None:
    await _seed(adapter)
    _race(adapter, _touch_other_tab, every_time=True)
    env = await _edit(adapter, [{"op": "add_step", "step_id": "z", "tool": "msconvert"}], tab_id="tab-A")
    assert env["ok"] is True, env
    assert env.get("error_code") != "WORKFLOW_BUSY"


@pytest.mark.asyncio
async def test_a_change_to_the_target_tab_still_conflicts_and_replays(adapter: AgentAdapter) -> None:
    await _seed(adapter)

    def touch_target(d: dict, n: int) -> None:
        next(t for t in d["tabs"] if t["tab_id"] == "tab-A")["title"] = "renamed"

    log = _race(adapter, touch_target, every_time=False)
    env = await _edit(adapter, [{"op": "add_step", "step_id": "z", "tool": "msconvert"}], tab_id="tab-A")
    assert env["ok"] is True, env
    assert log == ["failed GraphDocConflict", "ok"], log
    tab = next(t for t in (await adapter._jm._store.get_graph_doc(TID))["tabs"] if t["tab_id"] == "tab-A")
    assert tab["title"] == "renamed" and [s["step_id"] for s in tab["steps"]] == ["a1", "z"]


# ── 1. set_tab_raw_paths goes through the write point (rev is stamped) ───────

@pytest.mark.asyncio
async def test_set_tab_raw_paths_stamps_the_tab_rev_and_only_the_inputs_group(adapter: AgentAdapter) -> None:
    await _seed(adapter)
    before = next(t for t in (await adapter._jm._store.get_graph_doc(TID))["tabs"] if t["tab_id"] == "tab-A")
    assert await adapter.set_tab_raw_paths(thread_id=TID, panel="bottom-up", tab_id="tab-A",
                                           raw_paths=["/x/a.mzML"])
    doc = await adapter._jm._store.get_graph_doc(TID)
    after = next(t for t in doc["tabs"] if t["tab_id"] == "tab-A")
    other = next(t for t in doc["tabs"] if t["tab_id"] == "tab-B")
    assert after["rev"] == before["rev"] + 1
    assert after["group_rev"]["inputs"] == after["rev"] and after["group_rev"]["graph"] == before["group_rev"]["graph"]
    assert other["rev"] == 1
