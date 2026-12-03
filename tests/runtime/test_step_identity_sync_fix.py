"""P2-M2 sync fix: reuse_drift survives an approval-frozen graph."""
from __future__ import annotations

import json
from dataclasses import replace
from unittest.mock import AsyncMock, MagicMock

import pytest

from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.runtime import identity as ident
from topdown_agent.runtime.models import NodeFact
from topdown_agent.service.specs import TOOL_SPECS
from tests.runtime.test_dag_runner import store  # noqa: F401  (fixture)


_ORIGINAL = TOOL_SPECS["msconvert"]


async def _drifted_tab(store, monkeypatch, tid="thr-sf", tab="tab-sf"):
    from tests.agent.test_dag_oneshot_and_sync import TestOneshotForwardResume as H
    spec = TOOL_SPECS["msconvert"]
    old = ident.build_identity(spec, {}, [], ident.Runtime("msconvert", None, spec.version))
    await H._setup_tab_with_completed_A(store, tid, tab)
    async with store.transaction() as db:
        await db.execute("UPDATE nodes SET identity = ? WHERE node_id = 'nodeA'", (json.dumps(old),))
    defs = dict(spec.param_defs)
    name = next(n for n, d in defs.items() if d.default is not None and d.type == "bool")
    defs[name] = replace(defs[name], default=not defs[name].default)
    monkeypatch.setitem(TOOL_SPECS, "msconvert", replace(spec, param_defs=defs))
    jm = MagicMock(); jm._store = store
    svc = MagicMock(); svc.locate = lambda s: ("/bin/true", None); svc.config.binaries = {}
    adapter = AgentAdapter(jm, svc, store._path.parent / "ws" if hasattr(store, "_path") else None)
    H._patch_capture(monkeypatch)
    adapter._alloc_output_dir = AsyncMock(return_value="/tmp/out")  # type: ignore[method-assign]
    return adapter, tid, tab


@pytest.mark.asyncio
async def test_the_reason_is_marked_on_the_reused_node_and_cleared_by_a_clean_reuse(store, monkeypatch):
    adapter, tid, tab = await _drifted_tab(store, monkeypatch)

    async def run():
        ref, task = await adapter.submit_dag_oneshot(
            steps=[], edges=[], raw_paths=[], fasta_path=None, overrides=None, idempotency_key=None,
            thread_id=tid, panel="bottom-up", tab_id=tab, target_step_id="B", scope="forward")
        await task
        return ref

    async def mark():
        n = await store.get_node("nodeA")
        return (n.metadata or {}).get("stale_reasons")

    ref = await run()
    row = await store.get_run(job_group_id=ref["job_group_id"])
    got = await mark()
    assert [(r["code"], r["run_id"]) for r in got] == [("defaults_changed", row["run_id"])]
    # the spec goes back to what the node was made with: the next run reuses it without drift
    monkeypatch.setitem(TOOL_SPECS, "msconvert", _ORIGINAL)
    await run()
    assert await mark() is None
