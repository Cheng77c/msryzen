"""Shared helpers for the DEC-112 approval-binding tests (from the opus deep review of APPROVAL-FP).

The real graph (gate -> await_approval -> tools) over a real adapter, store and graph document,
as tests/agent/test_approval_binding.py builds it. The model is scripted. Only
``submit_dag_oneshot`` is replaced, by a stand-in that does the one read the real submission
does to decide what runs (adapter.py:1753 -> plan_run.py:271, here with submitting=False because
the input files are fake) and records the plan it gets: deconv.max_charge, the protein library,
the reused nodes, plan errors.
"""
from __future__ import annotations

import asyncio
import copy
import json
from unittest.mock import AsyncMock, Mock

import pytest
import pytest_asyncio
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver

from topdown_agent.agent.graph import build_agent_graph
from topdown_agent.agent.tools import build_agent_tools
from topdown_agent.runtime.plan_run import RunRequest, plan_run
from tests.agent.test_run_workflow import TID, _edit, _tab  # noqa: F401
from tests.helpers.request_scope import compile_test_graph

CFG = {"configurable": {"thread_id": TID}}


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


def build_graph(adapter, responses, *, real_workspace: bool = False):
    for name in ("build_tree_context_cached", "build_recent_user_ops_block", "build_canvas_summary",
                 "build_unresolved_failures_block", "build_active_sweeps_block"):
        setattr(adapter, name, AsyncMock(return_value=""))
    if not real_workspace:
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


def calls(*cs) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": n, "args": a, "id": i, "type": "tool_call"}
                                             for n, a, i in cs])


def init(mode: str, text: str = "run") -> dict:
    return {"messages": [HumanMessage(content=text)], "approval_mode": mode,
            "pending_approval": None}


def set_charge(tab_id, v):
    return {"tab_id": tab_id, "ops": [{"op": "set_params", "step_id": "deconv", "params": {"max_charge": v}}]}


async def tab30(adapter) -> str:
    tab = await _tab(adapter)
    env = await _edit(adapter, [{"op": "set_params", "step_id": "deconv", "params": {"max_charge": 30}}], tab)
    assert env["ok"] is True, env
    return tab


def card_charge(pending: dict):
    return next(s for s in pending["runner"]["steps"] if s["id"] == "deconv")["display_params"].get("max_charge")


def tool_results(snap) -> list[dict]:
    out = []
    for m in snap.values["messages"]:
        if isinstance(m, ToolMessage):
            try:
                out.append({"tool": m.name, **json.loads(m.content)})
            except ValueError:
                out.append({"tool": m.name, "raw": str(m.content)[:200]})
    return out


def codes(snap) -> list:
    return [(r.get("tool"), r.get("error_code")) for r in tool_results(snap)]


def pick(doc: dict, tab_id: str) -> dict:
    return next(t for t in doc["tabs"] if t["tab_id"] == tab_id)


async def ui_write(adapter, tab_id: str, mutate) -> int:
    """A write the workbench makes: the whole document through save_graph_doc (api/dag.py:291),
    base_version None (merged per tab, last writer wins). Returns the new document version."""
    store = adapter._jm._store
    doc = copy.deepcopy(await store.get_graph_doc(TID))
    mutate(pick(doc, tab_id))
    _, version = await store.save_graph_doc(TID, doc)
    return version


def set_deconv(tab: dict, **params) -> None:
    step = next(s for s in tab["steps"] if s["step_id"] == "deconv")
    step["params"] = {**(step.get("params") or {}), **params}


async def plan_now(adapter, kw: dict, **over):
    return await plan_run(adapter, RunRequest(
        thread_id=kw.get("thread_id", ""), panel=kw.get("panel", "bottom-up"), tab_id=kw.get("tab_id"),
        tab_version=over.get("tab_version", kw.get("tab_version")),
        steps=list(kw.get("steps") or []), edges=list(kw.get("edges") or []),
        raw_paths=list(kw.get("raw_paths") or []), fasta_path=kw.get("fasta_path"),
        annotation_path=kw.get("annotation_path"), dataset_context=kw.get("dataset_context"),
        target_step_id=kw.get("target_step_id"), scope=kw.get("scope") or "forward",
        expected_fp=kw.get("expected_fp")),
        submitting=False)


def record_plans(adapter, monkeypatch, on_submit=None) -> list[dict]:
    seen: list[dict] = []

    async def submit(**kw):
        # a multi-tab start hands over the plan it already made and checked (frozen_plan): that is
        # the real path, nothing is planned again here
        plan = kw.get("frozen_plan") or await plan_now(adapter, kw)
        g = plan.graph
        deconv = next((s for s in (g.steps if g else []) if s.get("step_id") == "deconv"), {})
        rec = {"tab_id": kw.get("tab_id"), "max_charge": (deconv.get("params") or {}).get("max_charge"),
               "fasta": g.fasta_path if g else None,
               "reused": {k: v.get("node_id") for k, v in (g.reused or {}).items()} if g else None,
               "plan_errors": [e["code"] for e in plan.errors], "doc_version": plan.tab_version}
        if on_submit is not None:
            await on_submit(kw, rec)
        seen.append(rec)
        plan.raise_for_errors()            # as the real submission does
        fut = asyncio.get_running_loop().create_future()
        i = len(seen)
        from tests.helpers.state import seed_thread
        store = adapter._jm._store
        await seed_thread(store, kw["thread_id"], adapter._workspace_root)
        await store.create_run(
            run_id=f"r-ac-{i}-{kw.get('batch_id') or 'single'}", thread_id=kw["thread_id"],
            panel=kw.get("panel") or "bottom-up", tab_id=kw.get("tab_id"),
            job_group_id=f"g{i}", plan={},
        )
        return ({"job_group_id": f"g{i}", "node_id": f"g{i}", "root_id": "", "output_dir": f"/o/{i}"}, fut)
    monkeypatch.setattr(adapter, "submit_dag_oneshot", submit)
    monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "0.01")
    return seen
