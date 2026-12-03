"""DEC-112: an approval is for what its card showed (single tab).

The real graph (gate -> await_approval -> tools) over a real adapter, store and graph document;
the model is scripted and only submit_dag_oneshot is replaced, by a stand-in that reads the tab
from the store at the moment of submission. Two shapes from the opus deep review (e3): a low-risk
edit_workflow in the same message as the run_workflow start, and a remembered grant followed by
an edit-then-run in the next turn.
"""
from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, Mock

import pytest
import pytest_asyncio
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from topdown_agent.agent.approval import graph_fingerprint
from topdown_agent.agent.graph import build_agent_graph
from topdown_agent.agent.tools import build_agent_tools
from tests.agent.test_run_workflow import TID, _edit, _tab, adapter  # noqa: F401
from tests.helpers.request_scope import compile_test_graph


@pytest_asyncio.fixture(autouse=True)
async def _own_state(tmp_path, monkeypatch):
    from topdown_agent.runtime.state_db import aclose_stores
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "studio"))
    await aclose_stores()
    yield
    await aclose_stores()


@pytest.fixture
def raw(tmp_path) -> str:
    p = tmp_path / "a.raw"
    p.write_text("x")
    return str(p)


def _graph(adapter, responses):
    for name in ("build_tree_context_cached", "build_recent_user_ops_block", "build_canvas_summary",
                 "build_unresolved_failures_block", "build_active_sweeps_block"):
        setattr(adapter, name, AsyncMock(return_value=""))
    adapter.get_workspace_for_thread = AsyncMock(return_value=None)
    n = {"i": 0}

    async def fake_ainvoke(msgs, cfg=None):
        r = responses[min(n["i"], len(responses) - 1)]
        n["i"] += 1
        return r
    bound = Mock()
    bound.ainvoke = fake_ainvoke
    side = Mock()
    side.ainvoke = AsyncMock(return_value=AIMessage(content=""))
    binds = iter([bound])
    model = Mock()
    model.bind_tools = Mock(side_effect=lambda *a, **k: next(binds, side))
    model.ainvoke = AsyncMock(return_value=AIMessage(content="summary"))
    return compile_test_graph(
        build_agent_graph(model, build_agent_tools(adapter), adapter),
        checkpointer=MemorySaver(),
    )


def _record_submits(adapter, monkeypatch) -> list:
    seen: list = []

    async def submit(**kw):
        from tests.helpers.state import seed_thread
        doc = await adapter._jm._store.get_graph_doc(TID)
        tab = next(t for t in doc["tabs"] if t["tab_id"] == kw["tab_id"])
        deconv = next(s for s in tab["steps"] if s["step_id"] == "deconv")
        seen.append((deconv.get("params") or {}).get("max_charge"))
        fut = asyncio.get_running_loop().create_future()
        i = len(seen)
        store = adapter._jm._store
        await seed_thread(store, kw["thread_id"], adapter._workspace_root)
        await store.create_run(
            run_id=f"r-ab-{i}", thread_id=kw["thread_id"], panel=kw.get("panel") or "bottom-up",
            tab_id=kw.get("tab_id"), job_group_id=f"g{i}", plan={},
        )
        return ({"job_group_id": f"g{i}", "node_id": f"g{i}", "root_id": "", "output_dir": f"/o/{i}"}, fut)
    monkeypatch.setattr(adapter, "submit_dag_oneshot", submit)
    monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "0.01")
    return seen


def _calls(*calls) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": n, "args": a, "id": i, "type": "tool_call"}
                                             for n, a, i in calls])


def _set_charge(tab_id, v):
    return {"tab_id": tab_id, "ops": [{"op": "set_params", "step_id": "deconv",
                                       "params": {"max_charge": v}}]}


def _card_charge(pending: dict):
    return next(s for s in pending["runner"]["steps"]
                if s["id"] == "deconv")["display_params"].get("max_charge")


async def _tab30(adapter) -> str:
    tab = await _tab(adapter)
    env = await _edit(adapter, [{"op": "set_params", "step_id": "deconv", "params": {"max_charge": 30}}], tab)
    assert env["ok"] is True, env
    return tab


def _tool_results(snap) -> list[dict]:
    return [json.loads(m.content) for m in snap.values["messages"] if isinstance(m, ToolMessage)]


@pytest.mark.asyncio
async def test_a_same_message_edit_after_the_card_is_not_run_unseen(adapter, monkeypatch, raw) -> None:
    mode = "interactive"
    tab = await _tab30(adapter)
    seen = _record_submits(adapter, monkeypatch)
    run_args = {"action": "start", "tab_id": tab, "datasets": [raw]}
    compiled = _graph(adapter, [
        _calls(("edit_workflow", _set_charge(tab, 99), "tc-e"), ("run_workflow", run_args, "tc-r")),
        _calls(("run_workflow", run_args, "tc-r2")),
        AIMessage(content="ok")])
    cfg = {"configurable": {"thread_id": TID}}
    await compiled.ainvoke({"messages": [HumanMessage(content="run")], "approval_mode": mode,
                            "pending_approval": None}, cfg)
    snap = await compiled.aget_state(cfg)
    assert snap.next == ("await_approval",), snap.next
    pending = snap.values["pending_approval"]
    assert _card_charge(pending) == 30
    await compiled.ainvoke(Command(resume={"approved": True, "approval_id": pending["approval_id"]}), cfg)
    assert 99 not in seen, f"ran content the card did not show: {seen}"
    snap = await compiled.aget_state(cfg)
    results = _tool_results(snap)
    assert any(r.get("error_code") == "APPROVAL_STALE" for r in results), results
    # the retried run is a new operation: it gets its own card, showing the new content
    assert snap.next == ("await_approval",), snap.next
    assert _card_charge(snap.values["pending_approval"]) == 99


@pytest.mark.asyncio
async def test_b_a_remembered_grant_does_not_cover_an_edit_then_run(adapter, monkeypatch, raw) -> None:
    tab = await _tab30(adapter)
    seen = _record_submits(adapter, monkeypatch)
    run_args = {"action": "start", "tab_id": tab, "datasets": [raw]}
    compiled = _graph(adapter, [
        _calls(("run_workflow", run_args, "tc-r1")), AIMessage(content="started"),
        _calls(("edit_workflow", _set_charge(tab, 55), "tc-e2"), ("run_workflow", run_args, "tc-r2")),
        AIMessage(content="again")])
    cfg = {"configurable": {"thread_id": TID}}
    await compiled.ainvoke({"messages": [HumanMessage(content="run")], "approval_mode": "interactive",
                            "pending_approval": None}, cfg)
    snap = await compiled.aget_state(cfg)
    pending = snap.values["pending_approval"]
    await compiled.ainvoke(Command(resume={"approved": True, "approval_id": pending["approval_id"]}), cfg)
    assert seen == [30]
    await compiled.ainvoke({"messages": [HumanMessage(content="again")]}, cfg)
    snap = await compiled.aget_state(cfg)
    assert 55 not in seen, f"the old grant ran an edited tab: {seen}"
    assert any(r.get("error_code") == "APPROVAL_STALE" for r in _tool_results(snap))


def _tab_doc(**over) -> dict:
    tab = {"steps": [{"step_id": "s", "tool": "topfd", "params": {}, "inputs": {}}], "edges": []}
    tab.update(over)
    return tab


def test_fingerprint_follows_pinned_run() -> None:
    a = _tab_doc()
    b = _tab_doc()
    b["steps"][0]["pinned_run"] = {"node_id": "n1", "output_files": ["/o/x.mzML"]}
    c = _tab_doc()
    c["steps"][0]["pinned_run"] = {"node_id": "n2", "output_files": ["/o/x.mzML"]}
    assert len({graph_fingerprint(a), graph_fingerprint(b), graph_fingerprint(c)}) == 3


def test_fingerprint_follows_samples_version_and_exclusion_set() -> None:
    base = {"manifest_id": "m1", "version": 1, "excluded": ["k1"]}
    fps = {
        graph_fingerprint(_tab_doc()),
        graph_fingerprint(_tab_doc(samples=base)),
        graph_fingerprint(_tab_doc(samples={**base, "version": 2})),
        graph_fingerprint(_tab_doc(samples={**base, "excluded": ["k1", "k2"]})),
    }
    assert len(fps) == 4
    # the exclusion set is a set: order is not a change
    assert graph_fingerprint(_tab_doc(samples={**base, "excluded": ["k2", "k1"]})) == \
        graph_fingerprint(_tab_doc(samples={**base, "excluded": ["k1", "k2"]}))
