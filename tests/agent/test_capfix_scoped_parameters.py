"""Scoped completion reports retain the search settings actually reused."""
from __future__ import annotations

import json

import pytest

from tests.agent.test_run_workflow import _edit, _run, _submit_returning, adapter  # noqa: F401
from tests.runtime.test_dag_runner import (
    _Edge, _Step, _Template, _result, _isolated_out, fake_svc, manager, store,  # noqa: F401
)
from topdown_agent.agent import run_wake
from topdown_agent.runtime import param_record
from topdown_agent.runtime.dag_runner import submit_workflow
from topdown_agent.runtime.models import NodeFact
from topdown_agent.service.specs import TOOL_SPECS
from tests.helpers.state import seed_thread


@pytest.mark.parametrize("route", ["receipt", "restart"])
async def test_scoped_rerun_reports_search_source_and_new_fdr(
    adapter, manager, fake_svc, tmp_path, monkeypatch, route,
):
    await seed_thread(manager.job_store, "t-run")
    tab = await _edit(adapter, [{"op": "load_template", "template_id": "bottomup-closed"}])
    assert tab["ok"], tab
    adapter._jm = manager
    raw = tmp_path / "sample.mzML"
    raw.write_text("<mzML></mzML>")
    db = tmp_path / "db.fasta"
    db.write_text(">sample\nMSEQ\n")
    pin = tmp_path / "sample.pin"
    pin.write_text("SpecId\tLabel\tScanNr\tExpMass\tCalcMass\tPeptide\tProteins\n"
                   "s1\t1\t1\t1\t1\tMSEQ\tp1\n")
    target = tmp_path / "target.tsv"
    target.write_text("PSMId\tq-value\ns1\t0.001\n")
    fake_svc.set("msfragger-closed", _result("msfragger-closed", outs=(str(pin),)))
    fake_svc.set("percolator", _result("percolator", outs=(str(target),)))
    template = _Template("review", [
        _Step("search", "msfragger-closed", {"precursor_tolerance_ppm": 10}),
        _Step("rescore", "percolator", {"test_fdr": 0.01}),
    ], [_Edge("search", "rescore")])
    first = await submit_workflow(
        manager, template=template, raw_files=[str(raw)], fasta_path=str(db),
        output_root=tmp_path / "first", thread_id="t-run", reuse=False,
    )
    assert first.ok, first
    search = next(s for s in first.steps if s.step_id == "search")
    # The current plan differs; the pinned search record still describes 10 ppm.
    template.steps[0].params["precursor_tolerance_ppm"] = 99
    second = await submit_workflow(
        manager, template=template, raw_files=[str(raw)], fasta_path=str(db),
        output_root=tmp_path / "second", thread_id="t-run", reuse=False,
        job_group_id="grp-1", overrides={"rescore": {"test_fdr": 0.02}},
        reused={"search": {"node_id": search.node_id,
                            "output_files": list(search.output_files), "source": "latest"}},
    )
    assert second.ok, second
    nodes = await manager._store.list_nodes_by_job_group(second.job_group_id)
    assert [n.tool for n in nodes] == ["percolator"]
    if route == "receipt":
        _submit_returning(adapter, monkeypatch, second, output_dir=str(tmp_path / "second"))
        env = await _run(adapter, action="start", tab_id=tab["data"]["tab_id"], wait=True)
    else:
        env = await run_wake._envelope_from_store(lambda: manager._store, {
            "job_id": second.job_group_id, "data": {"output_dir": str(tmp_path / "second")},
        })
    assert env["status"] == "COMPLETED", env
    rows = {r["step_id"]: r for r in env["data"].get("key_parameters", [])}
    assert "search" in rows, rows
    assert rows["search"]["parameters"]["enzyme_name"] == "stricttrypsin"
    assert rows["search"]["parameters"]["precursor_tolerance_ppm"] == 10
    assert rows["rescore"]["parameters"]["test_fdr"] == 0.02
    assert rows["search"]["source"] == {
        "job_group_id": first.job_group_id, "step_id": "search", "reused": True,
    }
    assert search.node_id not in json.dumps(list(rows.values()))


async def test_scoped_notice_reads_all_reused_shards_from_its_saved_plan(store, tmp_path):
    await seed_thread(store, "t-run")
    await store.ensure_lineage_root("root", str(tmp_path / "sample.mzML"), thread_id="t-run")
    for label, group, tool, params in [
        ("search[A]", "earlier", "msfragger-closed", {"precursor_tolerance_ppm": 10}),
        ("search[B]", "earlier", "msfragger-closed", {"precursor_tolerance_ppm": 15}),
        ("rescore", "current", "percolator", {"test_fdr": 0.02}),
    ]:
        record = param_record.effective(TOOL_SPECS[tool], graph=params, params=params, total=8).record()
        await store.insert_node(NodeFact(
            node_id=label, root_id="root", parent_node_id=None, job_group_id=group,
            tool=tool, status="COMPLETED", metadata={"workflow_step_id": label, "param_record": record},
        ))
    await store.create_run(
        run_id="saved", job_group_id="current", thread_id="t-run", panel="bottom-up", tab_id=None,
        plan={"reused": {"search": {"node_id": "search[A]", "source": "latest", "shards": {
            "A": {"node_id": "search[A]"}, "B": {"node_id": "search[B]"},
        }}}},
    )
    env = await run_wake._envelope_from_store(lambda: store, {"job_id": "current"})
    searches = [r for r in env["data"].get("key_parameters", []) if r["step_id"] == "search"]
    assert len(searches) == 2, searches
    assert {r["parameters"]["precursor_tolerance_ppm"] for r in searches} == {10, 15}
    assert all(r["source"] == {"job_group_id": "earlier", "step_id": "search", "reused": True}
               for r in searches)
