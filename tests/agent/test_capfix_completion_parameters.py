"""Finished receipts carry recorded search settings without another tool call."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from tests.agent.test_run_workflow import (
    _edit, _run, _submit_returning, adapter,  # noqa: F401
)
from tests.helpers.state import seed_thread
from topdown_agent.agent import run_wake
from topdown_agent.runtime import param_record
from topdown_agent.runtime.models import NodeFact
from topdown_agent.service.specs import TOOL_SPECS


async def _finished(adapter, monkeypatch, tmp_path, *, reused=False):
    env = await _edit(adapter, [{"op": "load_template", "template_id": "bottomup-closed"}])
    assert env["ok"], env
    tab_id = env["data"]["tab_id"]
    store = adapter._jm._store
    root = "capfix-root"
    await seed_thread(store, "t-run")
    await store.ensure_lineage_root(root, str(tmp_path / "sample.mzML"), thread_id="t-run")
    for step, tool, overrides in [
        ("search", "msfragger-closed", {"precursor_tolerance_ppm": 20, "fragment_tolerance_ppm": 20}),
        ("rescore", "percolator", {"test_fdr": 0.01, "train_fdr": 0.01}),
    ]:
        rec = param_record.effective(TOOL_SPECS[tool], graph=overrides, params=overrides, total=8).record()
        meta = {"workflow_step_id": step, "param_record": rec,
                "execution": {"params_effective": {"test_fdr": 0.02} if step == "rescore" else {}}}
        if reused:
            await store.insert_node(NodeFact(
                node_id=f"old-{step}", root_id=root, parent_node_id=None,
                job_group_id="old", tool=tool, status="COMPLETED",
                output_dir=str(tmp_path / step), metadata=meta,
            ))
            meta = {"workflow_step_id": step, "reused_from": f"old-{step}",
                    "param_record": {"effective": {"enzyme_name": "different-plan"}}}
        await store.insert_node(NodeFact(
            node_id=step, root_id=root, parent_node_id=None, job_group_id="grp-1",
            tool=tool, status="COMPLETED", metadata=meta,
        ))
    nodes = await store.list_nodes_by_job_group("grp-1")
    ref = SimpleNamespace(failed_at=None, steps=[SimpleNamespace(
        step_id=n.metadata["workflow_step_id"], tool=n.tool, node_id=n.node_id,
        status=n.status, output_files=(), error=None) for n in nodes])
    _submit_returning(adapter, monkeypatch, ref, output_dir=str(tmp_path))
    return tab_id, store


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["receipt", "restart"])
@pytest.mark.parametrize("reused", [False, True])
async def test_finished_run_exposes_effective_search_and_fdr_settings(
    adapter, monkeypatch, tmp_path, route, reused,
):
    tab_id, store = await _finished(adapter, monkeypatch, tmp_path, reused=reused)
    if route == "receipt":
        env = await _run(adapter, action="start", tab_id=tab_id, wait=True)
    else:
        env = await run_wake._envelope_from_store(lambda: store, {"job_id": "grp-1"})
    assert env["status"] == "COMPLETED", env
    settings = {r["step_id"]: r["parameters"] for r in env["data"].get("key_parameters", [])}
    assert settings.get("search", {}).get("enzyme_name") == "stricttrypsin", env
    assert settings["search"]["precursor_tolerance_ppm"] == 20
    assert settings["search"]["fragment_tolerance_ppm"] == 20
    assert settings["rescore"]["test_fdr"] == 0.02
    assert settings["rescore"]["train_fdr"] == 0.01
    assert "database_path" not in settings["search"]


@pytest.mark.asyncio
async def test_batch_notice_keeps_each_runs_settings():
    settings = [{"step_id": "search", "node_id": "n", "tool": "msfragger-closed",
                 "parameters": {"enzyme_name": "stricttrypsin", "precursor_tolerance_ppm": 20}}]
    env = await run_wake.batch_envelope(
        batch_id="b", thread_id="t", store=None, not_started=[], submitted="Submitted",
        runs=[{"tab_id": "tab", "job_group_id": "g", "envelope": {
            "status": "COMPLETED", "data": {"key_parameters": settings}}}],
    )
    assert env["data"]["runs"][0].get("key_parameters") == settings
