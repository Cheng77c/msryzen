"""DEC-112 round 2: what the opus deep review (E1-E5) found in the first fix.

E1 the protein library / spectra the call does not name, taken from the tab as plan_run takes them;
E2 a write between the recheck and the read that decides what runs; E3b the first run of a batch
seen by the second tab's approval; E4 a "latest run" reuse that moves; E5 a failed fingerprint read.
"""
from __future__ import annotations

import json
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from topdown_agent.agent import approval as AP
from topdown_agent.agent import graph as G
from topdown_agent.agent import hooks
from topdown_agent.agent.approval import run_fingerprint
from topdown_agent.workspace import WorkspaceResolver
from tests.agent._approval_common import (  # noqa: F401
    CFG, TID, _edit, _own_state, build_graph, calls, card_charge, codes, init, raw, record_plans,
    set_charge, set_deconv, tab30, ui_write,
)
from tests.agent.test_run_workflow import _complete, _tool, adapter  # noqa: F401
from tests.helpers.state import make_thread_store

STALE = ("run_workflow", "APPROVAL_STALE")
LIB1, LIB2 = "/d/lib1.fasta", "/d/lib2_other_species.fasta"


async def _approve(g, snap):
    p = snap.values["pending_approval"]
    await g.ainvoke(Command(resume={"approved": True, "approval_id": p["approval_id"]}), CFG)
    return await g.aget_state(CFG)


# ── E1: inputs the call does not name ───────────────────────────────────────────

async def _lib_tab(adapter, raw, *, raws_on_tab=False):
    tab = await tab30(adapter)
    await adapter.set_tab_raw_paths(thread_id=TID, panel="bottom-up", tab_id=tab,
                                    raw_paths=[raw] if raws_on_tab else None, fasta_path=LIB1)
    return tab


@pytest.mark.asyncio
async def test_e1a_library_swapped_after_the_card_is_refused(adapter, monkeypatch, raw) -> None:
    mode = "interactive"
    tab = await _lib_tab(adapter, raw)
    seen = record_plans(adapter, monkeypatch)
    run_args = {"action": "start", "tab_id": tab, "datasets": [raw]}
    g = build_graph(adapter, [calls(("run_workflow", run_args, "tc-r")), AIMessage(content="ok")])
    await g.ainvoke(init(mode), CFG)
    snap = await g.aget_state(CFG)
    assert snap.next == ("await_approval",)
    await ui_write(adapter, tab, lambda t: t.update(fasta_path=LIB2))
    snap = await _approve(g, snap)
    assert STALE in codes(snap) and not seen, (codes(snap), seen)


@pytest.mark.asyncio
async def test_e1b_a_remembered_grant_does_not_cover_a_swapped_library(adapter, monkeypatch, raw) -> None:
    tab = await _lib_tab(adapter, raw)
    seen = record_plans(adapter, monkeypatch)
    run_args = {"action": "start", "tab_id": tab, "datasets": [raw]}
    g = build_graph(adapter, [calls(("run_workflow", run_args, "tc-r1")), AIMessage(content="started"),
                              calls(("run_workflow", run_args, "tc-r2")), AIMessage(content="again")])
    await g.ainvoke(init("interactive"), CFG)
    await _approve(g, await g.aget_state(CFG))
    first = list(seen)
    assert first and first[-1]["fasta"] == LIB1
    await ui_write(adapter, tab, lambda t: t.update(fasta_path=LIB2))
    await g.ainvoke({"messages": [HumanMessage(content="again")]}, CFG)
    snap = await g.aget_state(CFG)
    assert snap.next == ("await_approval",), snap.next       # a new card, not a silent run
    assert seen == first


@pytest.mark.asyncio
async def test_e1c_tab_inputs_are_covered(adapter, monkeypatch, raw) -> None:
    tab = await _lib_tab(adapter, raw, raws_on_tab=True)
    seen = record_plans(adapter, monkeypatch)
    g = build_graph(adapter, [calls(("run_workflow", {"action": "start", "tab_id": tab}, "tc-r")),
                              AIMessage(content="ok")])
    await g.ainvoke(init("interactive"), CFG)
    snap = await g.aget_state(CFG)
    await ui_write(adapter, tab, lambda t: t.update(fasta_path=LIB2))
    snap = await _approve(g, snap)
    assert STALE in codes(snap) and not seen


@pytest.mark.asyncio
async def test_e1_spectra_swapped_when_the_call_names_only_a_library(adapter, monkeypatch, raw, tmp_path) -> None:
    other = tmp_path / "b.raw"
    other.write_text("y")
    tab = await _lib_tab(adapter, raw, raws_on_tab=True)
    seen = record_plans(adapter, monkeypatch)
    run_args = {"action": "start", "tab_id": tab, "datasets": [LIB1]}
    g = build_graph(adapter, [calls(("run_workflow", run_args, "tc-r")), AIMessage(content="ok")])
    await g.ainvoke(init("interactive"), CFG)
    snap = await g.aget_state(CFG)
    await ui_write(adapter, tab, lambda t: t.update(raw_paths=[str(other)]))
    snap = await _approve(g, snap)
    assert STALE in codes(snap) and not seen


# ── E2: a write between the recheck and plan_run's read ─────────────────────────

@pytest.mark.asyncio
@pytest.mark.parametrize("mode,point,write", [
    ("interactive", "pre_hook", "param"),
    ("interactive", "in_tool", "param"), ("interactive", "pre_hook", "layout"),
])
async def test_e2_write_between_recheck_and_run(adapter, monkeypatch, raw, mode, point, write) -> None:
    tab = await tab30(adapter)
    injected: dict = {}

    async def inject() -> None:
        if injected:
            return
        mutate = ((lambda t: set_deconv(t, max_charge=99)) if write == "param" else
                  (lambda t: t.update(positions={"deconv": {"x": 5, "y": 7}}, selection=["deconv"])))
        injected["version"] = await ui_write(adapter, tab, mutate)

    if point == "pre_hook":
        real_dispatch = hooks.dispatch_gate

        async def dispatch(event, ctx):
            if event == hooks.PRE_TOOL_USE and ctx.tool_name == "run_workflow":
                await inject()
            return await real_dispatch(event, ctx)
        monkeypatch.setattr(hooks, "dispatch_gate", dispatch)
    else:
        real_preview = adapter.preview_scoped_run

        async def preview(*a, **k):
            if AP.EXPECTED_RUN_FPS.get() is not None:       # the tool's own call, after the recheck
                await inject()
            return await real_preview(*a, **k)
        monkeypatch.setattr(adapter, "preview_scoped_run", preview)

    seen = record_plans(adapter, monkeypatch)
    run_args = {"action": "start", "tab_id": tab, "datasets": [raw]}
    g = build_graph(adapter, [calls(("run_workflow", run_args, "tc-r")), AIMessage(content="ok")])
    await g.ainvoke(init(mode), CFG)
    snap = await g.aget_state(CFG)
    assert card_charge(snap.values["pending_approval"]) == 30
    snap = await _approve(g, snap)
    assert injected
    if write == "param":
        assert STALE in codes(snap) and 99 not in [r["max_charge"] for r in seen], (codes(snap), seen)
        assert [r["plan_errors"] for r in seen] == [["APPROVAL_STALE"]]
    else:                                                  # layout only: runs, no false refusal
        assert STALE not in codes(snap) and seen[-1]["max_charge"] == 30


# ── E3b: the first run of a batch does not make the second tab's approval stale ──

@pytest.mark.asyncio
async def test_e3b_two_tabs_one_dataset_in_one_message_is_not_stale(adapter, monkeypatch, tmp_path) -> None:
    ws_root = tmp_path / "proj"
    ws_root.mkdir()
    spectra = ws_root / "a.raw"
    spectra.write_text("x")
    ts = await make_thread_store(tmp_path)
    await ts.set_workspace(TID, str(ws_root))
    adapter._resolver = WorkspaceResolver(ts)
    try:
        tab_a = await tab30(adapter)
        env = json.loads(await _tool(adapter, "edit_workflow").ainvoke({"new_tab": True, "ops": [
            {"op": "add_step", "step_id": "convert", "tool": "msconvert"},
            {"op": "add_step", "step_id": "deconv", "tool": "topfd", "params": {"max_charge": 30}},
            {"op": "connect", "from": "convert", "to": "deconv"}]}, CFG))
        tab_b = env["data"]["tab_id"]

        seen = record_plans(adapter, monkeypatch)
        a_args = {"action": "start", "tab_id": tab_a, "datasets": [str(spectra)]}
        b_args = {"action": "start", "tab_id": tab_b, "datasets": [str(spectra)]}
        g = build_graph(adapter, [calls(("run_workflow", a_args, "tc-a"), ("run_workflow", b_args, "tc-b")),
                                  AIMessage(content="ok")], real_workspace=True)
        await g.ainvoke(init("interactive"), CFG)
        cards = []
        for _ in range(3):
            snap = await g.aget_state(CFG)
            if snap.next != ("await_approval",):
                break
            cards.append(snap.values["pending_approval"]["tc_id"])
            await _approve(g, snap)
        snap = await g.aget_state(CFG)
        assert STALE not in codes(snap), codes(snap)
        assert cards == ["tc-a", "tc-b"] and len(seen) == 2
    finally:
        await ts.close()


# ── E4: "latest" reuse moves after the card ─────────────────────────────────────

@pytest.mark.asyncio
@pytest.mark.parametrize("pinned", [False, True])
async def test_e4_latest_reuse_moving_after_the_card(adapter, monkeypatch, raw, pinned) -> None:
    tab = await tab30(adapter)
    await _complete(adapter, tab, "convert", "n1", ("/o/n1/a.mzML",))
    if pinned:
        env = await _edit(adapter, [{"op": "pin_run", "step_id": "convert", "node_id": "n1"}], tab)
        assert env["ok"] is True, env
    seen = record_plans(adapter, monkeypatch)
    run_args = {"action": "start", "tab_id": tab, "scope": "from", "step_id": "deconv", "datasets": [raw]}
    g = build_graph(adapter, [calls(("run_workflow", run_args, "tc-r")),
                              calls(("run_workflow", run_args, "tc-r2")), AIMessage(content="ok")])
    await g.ainvoke(init("interactive"), CFG)
    snap = await g.aget_state(CFG)
    first_card = json.dumps(snap.values["pending_approval"], ensure_ascii=False)
    assert "n1" in first_card
    await _complete(adapter, tab, "convert", "n2", ("/o/n2/a.mzML",))
    snap = await _approve(g, snap)
    if pinned:                                              # a pinned run does not move
        assert STALE not in codes(snap) and seen[-1]["reused"]["convert"] == "n1"
    else:
        assert STALE in codes(snap) and not seen
        assert snap.next == ("await_approval",)             # the new card names where it now reuses from
        assert "n2" in json.dumps(snap.values["pending_approval"], ensure_ascii=False)


# ── E5: a failed fingerprint read ───────────────────────────────────────────────

@pytest.mark.asyncio
@pytest.mark.parametrize("where", ["gate", "recheck"])
async def test_e5_a_failed_fingerprint_read_still_refuses(adapter, monkeypatch, raw, where) -> None:
    tab = await tab30(adapter)
    seen = record_plans(adapter, monkeypatch)
    real = G.run_core_fingerprints
    n = {"i": 0}

    async def flaky(a, thread_id, args):
        n["i"] += 1
        if (where == "gate" and n["i"] == 1) or (where == "recheck" and n["i"] == 2):
            raise RuntimeError("database is locked")
        return await real(a, thread_id, args)
    monkeypatch.setattr(G, "run_core_fingerprints", flaky)
    run_args = {"action": "start", "tab_id": tab, "datasets": [raw]}
    g = build_graph(adapter, [
        calls(("edit_workflow", set_charge(tab, 99), "tc-e"), ("run_workflow", run_args, "tc-r")),
        AIMessage(content="ok")])
    await g.ainvoke(init("interactive"), CFG)
    snap = await g.aget_state(CFG)
    assert card_charge(snap.values["pending_approval"]) == 30
    snap = await _approve(g, snap)
    assert STALE in codes(snap) and not seen, (codes(snap), seen)
