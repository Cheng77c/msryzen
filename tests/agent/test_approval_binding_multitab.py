"""APPROVAL-FP (DEC-112) x B3 tab_ids (P4-INTEGRATE, MERGE.md point 1): the e3, E1 and E2 shapes of
tests/agent/test_approval_binding_fix1.py, again with one start over several tabs.

The rule: the gate fingerprints every planned tab; before anything is submitted each tab is
re-read and compared; each tab's plan_run is given its own expected fingerprint; one tab off
refuses the whole batch with APPROVAL_STALE naming the tab(s) that changed.
"""
from __future__ import annotations

import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from topdown_agent.agent import approval as AP
from topdown_agent.agent import graph as G
from topdown_agent.agent import hooks
from topdown_agent.workspace import WorkspaceResolver
from tests.agent._approval_common import (  # noqa: F401
    CFG, TID, _own_state, build_graph, calls, codes, init, raw, record_plans, set_deconv,
    tool_results, ui_write,
)
from tests.agent.test_run_workflow import _tool, adapter  # noqa: F401
from tests.agent.test_run_workflow_multitab import _variants
from tests.helpers.state import make_thread_store

STALE = ("run_workflow", "APPROVAL_STALE")


async def _approve(g, snap):
    p = snap.values["pending_approval"]
    await g.ainvoke(Command(resume={"approved": True, "approval_id": p["approval_id"]}), CFG)
    return await g.aget_state(CFG)


def _stale_result(snap) -> dict:
    return next(r for r in tool_results(snap) if r.get("error_code") == "APPROVAL_STALE")


@pytest.fixture
def libs(tmp_path):
    a, b = tmp_path / "lib1.fasta", tmp_path / "lib2_other_species.fasta"
    a.write_text(">p\nAAA\n")
    b.write_text(">q\nCCC\n")
    return str(a), str(b)


async def _batch(adapter, raw, libs, n=2):
    ids = await _variants(adapter, n)
    for tid in ids:
        await adapter.set_tab_raw_paths(thread_id=TID, panel="bottom-up", tab_id=tid,
                                        raw_paths=None, fasta_path=libs[0])
    return ids, {"action": "start", "tab_ids": ids, "datasets": [raw]}


# ── the gate fingerprints every tab ─────────────────────────────────────────────

@pytest.mark.asyncio
async def test_core_fingerprints_has_one_entry_per_tab_and_moves_only_for_the_edited_tab(
        adapter, raw, libs) -> None:
    ids, args = await _batch(adapter, raw, libs, n=3)
    before = await AP.run_core_fingerprints(adapter, TID, args)
    assert sorted(before) == sorted(ids) and len(set(before.values())) == 3
    await ui_write(adapter, ids[1], lambda t: set_deconv(t, max_charge=77))
    after = await AP.run_core_fingerprints(adapter, TID, args)
    assert AP.stale_tabs(before, after) == [ids[1]]
    assert {k: v for k, v in after.items() if k != ids[1]} == {k: v for k, v in before.items() if k != ids[1]}


@pytest.mark.asyncio
async def test_a_tab_deleted_or_unknown_is_its_own_entry_not_a_crash(adapter, raw, libs) -> None:
    ids, args = await _batch(adapter, raw, libs)
    now = await AP.run_core_fingerprints(adapter, TID, {**args, "tab_ids": [ids[0], "no-such-tab"]})
    assert now["no-such-tab"] == "no-tab" and now[ids[0]] != "no-tab"


# ── E1 shape: inputs changed after the card ─────────────────────────────────────

@pytest.mark.asyncio
@pytest.mark.parametrize("which", [0, 1])
async def test_e1_multi_one_tabs_library_swapped_refuses_the_whole_batch(
        adapter, monkeypatch, raw, libs, which) -> None:
    mode = "interactive"
    ids, args = await _batch(adapter, raw, libs)
    seen = record_plans(adapter, monkeypatch)
    g = build_graph(adapter, [calls(("run_workflow", args, "tc-r")), AIMessage(content="ok")])
    await g.ainvoke(init(mode), CFG)
    snap = await g.aget_state(CFG)
    assert snap.next == ("await_approval",)
    await ui_write(adapter, ids[which], lambda t: t.update(fasta_path=libs[1]))
    snap = await _approve(g, snap)
    assert STALE in codes(snap) and not seen, (codes(snap), seen)       # nothing submitted
    res = _stale_result(snap)
    assert res["data"]["stale_tabs"] == [ids[which]]
    assert ids[which] in res["message"] and ids[1 - which] not in res["message"]


@pytest.mark.asyncio
async def test_e1_multi_a_remembered_grant_does_not_cover_a_swapped_library(
        adapter, monkeypatch, raw, libs) -> None:
    ids, args = await _batch(adapter, raw, libs)
    seen = record_plans(adapter, monkeypatch)
    g = build_graph(adapter, [calls(("run_workflow", args, "tc-r1")), AIMessage(content="started"),
                              calls(("run_workflow", args, "tc-r2")), AIMessage(content="again")])
    await g.ainvoke(init("interactive"), CFG)
    await _approve(g, await g.aget_state(CFG))
    first = list(seen)
    assert [r["tab_id"] for r in first] == ids                         # the approved batch ran
    await ui_write(adapter, ids[1], lambda t: t.update(fasta_path=libs[1]))
    await g.ainvoke({"messages": [HumanMessage(content="again")]}, CFG)
    snap = await g.aget_state(CFG)
    assert snap.next == ("await_approval",), snap.next                 # a new card, not a silent run
    assert seen == first


# ── the same, for a change to the graph (the batch runs nothing of it) ──────────

@pytest.mark.asyncio
async def test_param_edit_on_one_tab_after_the_card_names_that_tab(adapter, monkeypatch, raw, libs) -> None:
    ids, args = await _batch(adapter, raw, libs, n=3)
    seen = record_plans(adapter, monkeypatch)
    g = build_graph(adapter, [calls(("run_workflow", args, "tc-r")), AIMessage(content="ok")])
    await g.ainvoke(init("interactive"), CFG)
    snap = await g.aget_state(CFG)
    await ui_write(adapter, ids[2], lambda t: set_deconv(t, max_charge=99))
    snap = await _approve(g, snap)
    assert not seen and _stale_result(snap)["data"]["stale_tabs"] == [ids[2]]


# ── E2 shape: a write after the recheck ─────────────────────────────────────────

@pytest.mark.asyncio
async def test_batch_card_plans_carry_reused(adapter, monkeypatch, raw, libs) -> None:
    """The multi-tab card's plans[] say where each reused step's products come from, like a single
    tab's card does (reused: [{step_id, source, node_id}])."""
    from topdown_agent.agent.approval import build_run_workflow_approval
    ids, args = await _batch(adapter, raw, libs)
    real = adapter.preview_scoped_run

    async def preview(*a, **k):
        out = await real(*a, **k)
        return {**out, "reused_nodes": {"convert": ["pinned", "node-" + k["tab_id"]]}}
    monkeypatch.setattr(adapter, "preview_scoped_run", preview)
    pending, err = await build_run_workflow_approval(adapter, args, TID, "tc-1")
    assert err is None, err
    plans = pending["runner"]["plans"]
    assert [p["tab_id"] for p in plans] == ids
    assert all(p["reused"] == [{"step_id": "convert", "source": "pinned", "node_id": "node-" + p["tab_id"]}]
               for p in plans), plans


@pytest.mark.asyncio
async def test_e2_multi_write_before_the_first_submit_refuses_the_whole_batch(
        adapter, monkeypatch, raw, libs) -> None:
    """After the gate's recheck, while the tool is preflighting: the tool's own recheck, made before
    any tab is submitted, catches it. Nothing starts; the changed tab is named."""
    ids, args = await _batch(adapter, raw, libs)
    injected: list = []
    real_preview = adapter.preview_scoped_run

    async def preview(*a, **k):
        if AP.EXPECTED_RUN_FPS.get() is not None and not injected:
            injected.append(await ui_write(adapter, ids[1], lambda t: set_deconv(t, max_charge=99)))
        return await real_preview(*a, **k)
    monkeypatch.setattr(adapter, "preview_scoped_run", preview)
    seen = record_plans(adapter, monkeypatch)
    g = build_graph(adapter, [calls(("run_workflow", args, "tc-r")), AIMessage(content="ok")])
    await g.ainvoke(init("interactive"), CFG)
    snap = await _approve(g, await g.aget_state(CFG))
    assert injected and not seen, (injected, seen)
    assert _stale_result(snap)["data"]["stale_tabs"] == [ids[1]]


@pytest.mark.asyncio
async def test_e2_multi_write_between_two_tabs_plans_refuses_the_whole_batch(
        adapter, monkeypatch, raw, libs) -> None:
    """Every tab is planned before any is submitted: a tab edited after the first tab was planned is
    caught by its own plan (its approval), and nothing is submitted, the changed tab named."""
    import topdown_agent.runtime.plan_run as PR
    ids, args = await _batch(adapter, raw, libs)
    state: dict = {}
    real_plan = PR.plan_run

    async def plan(adapter_, req, **kw):
        out = await real_plan(adapter_, req, **kw)
        if req.expected_fp is not None and not state:
            state["v"] = await ui_write(adapter, ids[1], lambda t: set_deconv(t, max_charge=99))
        return out
    monkeypatch.setattr(PR, "plan_run", plan)
    seen = record_plans(adapter, monkeypatch)
    g = build_graph(adapter, [calls(("run_workflow", args, "tc-r")), AIMessage(content="ok")])
    await g.ainvoke(init("interactive"), CFG)
    snap = await _approve(g, await g.aget_state(CFG))
    assert state and not seen, (state, seen)
    res = _stale_result(snap)
    assert res["data"]["stale_tabs"] == [ids[1]] and ids[1] in res["message"]


@pytest.mark.asyncio
async def test_e2_multi_write_after_every_plan_is_made_runs_the_approved_content_in_every_tab(
        adapter, monkeypatch, raw, libs) -> None:
    """The submissions run the frozen plans and do not read the tabs again: an edit made once all
    plans exist (here, while the first tab is being submitted) changes nothing that runs."""
    ids, args = await _batch(adapter, raw, libs)
    state: dict = {}

    async def on_submit(kw, rec):
        if not state:
            state["v"] = await ui_write(adapter, ids[1], lambda t: set_deconv(t, max_charge=99))
    seen = record_plans(adapter, monkeypatch, on_submit=on_submit)
    g = build_graph(adapter, [calls(("run_workflow", args, "tc-r")), AIMessage(content="ok")])
    await g.ainvoke(init("interactive"), CFG)
    snap = await _approve(g, await g.aget_state(CFG))
    assert state and STALE not in codes(snap)
    assert [r["tab_id"] for r in seen] == ids and not any(r["plan_errors"] for r in seen), seen
    assert 99 not in [r["max_charge"] for r in seen], seen          # the approved content, both tabs


# ── e3 shape: the batch's own first run is not a change for the second tab ──

@pytest.mark.asyncio
async def test_e3_multi_the_batchs_own_first_run_is_not_stale_for_the_second_tab(
        adapter, monkeypatch, tmp_path) -> None:
    ws_root = tmp_path / "proj"
    ws_root.mkdir()
    spectra = ws_root / "a.raw"
    spectra.write_text("x")
    ts = await make_thread_store(tmp_path)
    await ts.set_workspace(TID, str(ws_root))
    adapter._resolver = WorkspaceResolver(ts)
    try:
        ids = await _variants(adapter, 2)

        seen = record_plans(adapter, monkeypatch)
        args = {"action": "start", "tab_ids": ids, "datasets": [str(spectra)]}
        g = build_graph(adapter, [calls(("run_workflow", args, "tc-r")), AIMessage(content="ok")],
                        real_workspace=True)
        await g.ainvoke(init("interactive"), CFG)
        snap = await g.aget_state(CFG)
        assert snap.next == ("await_approval",)
        await _approve(g, snap)
        snap = await g.aget_state(CFG)
        assert STALE not in codes(snap), codes(snap)
        assert [r["tab_id"] for r in seen] == ids and not any(r["plan_errors"] for r in seen)
    finally:
        await ts.close()


# ── a failed read still refuses (E5 shape) ──────────────────────────────────────

@pytest.mark.asyncio
async def test_e5_multi_a_failed_fingerprint_read_at_the_recheck_refuses(
        adapter, monkeypatch, raw, libs) -> None:
    ids, args = await _batch(adapter, raw, libs)
    seen = record_plans(adapter, monkeypatch)
    g = build_graph(adapter, [calls(("run_workflow", args, "tc-r")), AIMessage(content="ok")])
    await g.ainvoke(init("interactive"), CFG)
    snap = await g.aget_state(CFG)
    real = G.run_core_fingerprints

    async def boom(*a, **k):
        raise RuntimeError("store unreadable")
    monkeypatch.setattr(G, "run_core_fingerprints", boom)
    snap = await _approve(g, snap)
    monkeypatch.setattr(G, "run_core_fingerprints", real)
    assert STALE in codes(snap) and not seen
    assert _stale_result(snap)["data"]["stale_tabs"] == sorted(ids)
