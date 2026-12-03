"""Completion summaries count each reused sample once across saved records."""
from __future__ import annotations

import pytest

from tests.helpers.state import seed_thread
from tests.runtime.test_dag_runner import (
    _Edge, _Step, _Template, _isolated_out, _result, fake_svc, manager, store,  # noqa: F401
)
from topdown_agent.agent import run_wake
from topdown_agent.runtime.dag_runner import submit_workflow
from topdown_agent.runtime.samples import SampleSet


@pytest.mark.asyncio
async def test_manifest_and_plan_count_each_reused_sample_once(manager, fake_svc, tmp_path):
    await seed_thread(manager.job_store, "rc23")
    raws = []
    for name in ("A", "B"):
        raw = tmp_path / (name + ".mzML")
        raw.write_text("<mzML></mzML>")
        raws.append(str(raw))
    db = tmp_path / "db.fasta"
    db.write_text(">sample\nMSEQ\n")
    pin = tmp_path / "sample.pin"
    pin.write_text("SpecId\tLabel\tScanNr\tExpMass\tCalcMass\tPeptide\tProteins\n"
                   "s1\t1\t1\t1\t1\tMSEQ\tp1\n")
    target = tmp_path / "target.tsv"
    target.write_text("PSMId\tq-value\ns1\t0.001\n")
    fake_svc.set("msfragger-closed", _result("msfragger-closed", outs=(str(pin),)))
    fake_svc.set("percolator", _result("percolator", outs=(str(target),)))
    template = _Template("rc23", [
        _Step("search", "msfragger-closed", {"precursor_tolerance_ppm": 10}, map_over="samples"),
        _Step("rescore", "percolator", {"test_fdr": 0.01}),
    ], [_Edge("search", "rescore")])
    samples = SampleSet.build(("A", "B"), raws)
    first = await submit_workflow(
        manager, template=template, raw_files=raws, samples=samples, fasta_path=str(db),
        output_root=tmp_path / "first", thread_id="rc23", reuse=False,
    )
    assert first.ok, first
    searches = [s for s in first.steps if s.step_id.startswith("search[")]
    assert len(searches) == 2, first
    shards = {s.step_id.split("[", 1)[1][:-1]: {
        "node_id": s.node_id, "output_files": list(s.output_files),
    } for s in searches}
    reused = {"search": {
        "node_id": searches[-1].node_id, "output_files": list(searches[-1].output_files),
        "source": "latest", "shards": shards,
    }}
    await manager._store.create_run(
        run_id="saved", job_group_id="current", thread_id="rc23", panel="bottom-up",
        tab_id=None, plan={"reused": reused},
    )
    second = await submit_workflow(
        manager, template=template, raw_files=raws, samples=samples, fasta_path=str(db),
        output_root=tmp_path / "second", thread_id="rc23", job_group_id="current",
        reused=reused, overrides={"rescore": {"test_fdr": 0.02}}, reuse=False,
    )
    assert second.ok, second
    envelope = await run_wake._envelope_from_store(
        lambda: manager._store,
        {"job_id": second.job_group_id, "data": {"output_dir": str(tmp_path / "second")}},
    )
    rows = [r for r in envelope["data"]["key_parameters"] if r.get("tool") == "msfragger-closed"]
    assert sum(r["sample_count"] for r in rows) == 2, rows
