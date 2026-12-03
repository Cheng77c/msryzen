"""The workflow entry point preserves every submitted role for execution."""
from pathlib import Path

import pytest

from tests.agent.test_run_workflow import _capture_submit, _edit, _run, adapter  # noqa: F401
from tests.agent.test_edit_workflow_map_over_samples import _manifest
from tests.runtime.test_g6fix11c_mixed_inputs import mixed_spec, paths  # noqa: F401
from topdown_agent.runtime.plan_run import RunRequest, plan_run


def checked_capture(adapter, monkeypatch):
    seen = _capture_submit(adapter, monkeypatch)
    fake_submit = adapter.submit_dag_oneshot

    async def checked_submit(**kwargs):
        request = RunRequest(**{key: kwargs[key] for key in (
            "thread_id", "panel", "tab_id", "steps", "edges", "raw_paths", "fasta_path",
            "annotation_path", "target_step_id", "scope", "dataset_context", "overrides")})
        plan = await plan_run(adapter, request, submitting=True)
        plan.raise_for_errors()
        seen["planned_raws"] = list(plan.graph.abs_raws)
        seen["planned_samples"] = dict(plan.graph.samples.files) if plan.graph.samples else None
        return await fake_submit(**kwargs)

    monkeypatch.setattr(adapter, "submit_dag_oneshot", checked_submit)
    return seen


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit", [False, True], ids=["automatic", "explicit"])
async def test_start_submits_the_same_three_role_inputs(
        adapter, mixed_spec, explicit, monkeypatch, tmp_path):
    mzml, psms, fasta = paths(tmp_path, "run.mzML", "result.pep.xml", "shared.fasta")
    Path(mzml).write_text("<mzML></mzML>\n")
    Path(psms).write_text("<msms_pipeline_analysis></msms_pipeline_analysis>\n")
    Path(fasta).write_text(">sequence\nACDEFG\n")
    ops = [{"op": "add_step", "step_id": "read", "tool": "sage"}]
    if explicit:
        ops.extend([
            {"op": "bind_input", "step_id": "read", "role": "spectra", "source": "workflow.raw"},
            {"op": "bind_input", "step_id": "read", "role": "psms", "source": "workflow.raw"},
            {"op": "bind_input", "step_id": "read", "role": "database", "source": "workflow.fasta"},
        ])
    edited = await _edit(adapter, ops)
    assert edited["ok"], edited
    seen = checked_capture(adapter, monkeypatch)
    result = await _run(adapter, action="start", tab_id=edited["data"]["tab_id"],
                        datasets=[mzml, psms, fasta])
    assert result["ok"], result
    assert seen["raw_paths"] == [mzml, psms]
    assert seen["fasta_path"] == fasta


@pytest.mark.asyncio
async def test_manifest_keeps_companions_in_the_frozen_plan(
        adapter, mixed_spec, monkeypatch, tmp_path):
    a, b, ap, bp, fasta = paths(tmp_path, "A.mzML", "B.mzML", "A.pep.xml",
                                "B.pep.xml", "shared.fasta")
    for path in (a, b):
        Path(path).write_text("<mzML></mzML>\n")
    Path(fasta).write_text(">sequence\nACDEFG\n")
    manifest = await _manifest(adapter, {"A": a, "B": b}, confirm=True)
    edited = await _edit(adapter, [
        {"op": "add_step", "step_id": "read", "tool": "sage"},
        {"op": "set_samples", "manifest_id": manifest["manifest_id"], "version": manifest["version"]},
        {"op": "set_map_over", "step_id": "read", "map_over": "samples"},
    ])
    assert edited["ok"], edited
    seen = checked_capture(adapter, monkeypatch)
    result = await _run(adapter, action="start", tab_id=edited["data"]["tab_id"],
                        datasets=[a, b, ap, bp, fasta])
    assert result["ok"], result
    assert seen["planned_samples"] == {"A": a, "B": b}
    assert set(seen["planned_raws"]) == {a, b, ap, bp}


@pytest.mark.asyncio
async def test_snapshot_restores_the_manifest_separately_from_companions(adapter, mixed_spec, tmp_path):
    a, b, ap, bp, fasta = paths(tmp_path, "A.mzML", "B.mzML", "A.pep.xml",
                                "B.pep.xml", "shared.fasta")
    snapshot = {"steps": [{"step_id": "read", "tool": "sage", "map_over": "samples"}],
                "edges": [], "raw_paths": [a, b, ap, bp], "abs_raws": [a, b, ap, bp],
                "fasta_path": fasta, "abs_fasta": fasta,
                "samples": {"enabled": ["A", "B"], "manifest_id": "m",
                            "version": 1, "content_hash": "hash"}}
    graph = await adapter._graph_from_snapshot({"thread_id": "t-run", "job_group_id": "g"},
                                               snapshot, {})
    assert graph.samples.files == {"A": a, "B": b}
    assert graph.abs_raws == [a, b, ap, bp]
