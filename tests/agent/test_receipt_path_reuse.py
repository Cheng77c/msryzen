from __future__ import annotations

import json
from dataclasses import replace
from itertools import count
from pathlib import Path

import pytest

from tests.agent import test_edit_workflow
from tests.agent.test_edit_workflow import CFG, TID, _edit, _tool
from tests.ptm_fixtures import DICTIONARY, FASTA, MSALIGN
from tests.runtime.test_dag_runner import _FakeRunHandle, _result
from tests.service.test_transition_streaming import source_table
from topdown_agent.runtime import ptm_loader
from topdown_agent.service.specs import TOOL_SPECS, InputRole, ToolSpec

adapter = test_edit_workflow.adapter


async def _ptm_receipt(adapter, workspace, monkeypatch):
    monkeypatch.setattr(ptm_loader, "load_dictionary", lambda: DICTIONARY)
    receipt = json.loads(await _tool(adapter, "ptm_lookup").ainvoke(
        {"op": "protocol", "scenario": "neutral", "output_path": "protocol/mods.txt"}, CFG))
    assert receipt["ok"], receipt
    params = {**receipt["data"]["workflow_params"], "fixed_mod": "C57", "no_topfd_feature": True}
    (workspace / "seq.fasta").write_text(FASTA)
    return params, ["ions.mzML", "seq.fasta"]


async def _library_receipt(adapter, workspace):
    source = source_table(workspace)
    receipt = json.loads(await _tool(adapter, "convert_library").ainvoke(
        {"source_path": source.name, "output_path": "converted.tsv", "wait": True}, CFG))
    assert receipt["status"] == "converted", receipt
    assert repr(receipt["output_path"]) in receipt["next_action"]
    return {"library_path": receipt["output_path"]}, ["ions.mzML"]


@pytest.mark.asyncio
@pytest.mark.parametrize("search,param,product,output_type", [
    ("toppic", "variable_ptm_file_name", "ions_toppic_prsm.tsv", "prsm_tsv"),
    ("diann", "library_path", "report.tsv", "diann_report"),
], ids=["ptm", "library"])
@pytest.mark.parametrize("reuse", ["latest", "pinned"])
async def test_receipt_file_param_allows_single_step_reuse(
    adapter, tmp_path, monkeypatch, search, param, product, output_type, reuse,
):
    (tmp_path / "ions.mzML").write_text("<mzML></mzML>")
    ops = [{"op": "add_step", "step_id": "search", "tool": search}]
    if search == "toppic":
        params, datasets = await _ptm_receipt(adapter, tmp_path, monkeypatch)
        ops += [{"op": "add_step", "step_id": "deconvolve", "tool": "topfd"},
                {"op": "connect", "from": "deconvolve", "to": "search"}]
    else:
        params, datasets = await _library_receipt(adapter, tmp_path)
    assert not Path(params[param]).is_absolute()
    monkeypatch.setitem(TOOL_SPECS, "summarize-test", ToolSpec(
        name="summarize-test", default_binary="/bin/true", version="1",
        supported_input_extensions=(".tsv",), param_defs={}, expected_output_patterns=(),
        build_command=lambda *_: ["/bin/true"],
        inputs=(InputRole("report", extensions=(".tsv",), type=output_type),),
    ))
    calls = []
    run_ids = count()

    async def submit(tool, inputs, output_dir, params=None):
        calls.append(tool)
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        outs = ()
        if tool == "topfd":
            (out_dir / "ions_ms2.msalign").write_text(MSALIGN)
            outs = (str(out_dir / "ions_ms2.msalign"),)
        elif tool == search:
            assert Path(params[param]).is_file()
            (out_dir / product).write_text("column\nvalue\n")
            outs = (str(out_dir / product),)
        else:
            assert [Path(item.path).name for item in inputs] == [product]
        result = replace(_result(tool, outs=outs), run_id=f"run-{next(run_ids)}", output_dir=str(out_dir))
        return _FakeRunHandle(result)

    monkeypatch.setattr(adapter._jm._service, "submit", submit)
    edited = await _edit(adapter, ops + [
        {"op": "set_params", "step_id": "search", "params": params},
        {"op": "add_step", "step_id": "summary", "tool": "summarize-test"},
        {"op": "connect", "from": "search", "to": "summary"},
    ])
    assert edited["ok"], edited
    tab_id = edited["data"]["tab_id"]
    run = _tool(adapter, "run_workflow")
    args = {"action": "start", "tab_id": tab_id, "datasets": datasets, "wait": True}
    first = json.loads(await run.ainvoke(args, CFG))
    assert first.get("status") == "COMPLETED", first
    assert search in calls and "summarize-test" in calls

    if reuse == "pinned":
        node_id = next(s["node_id"] for s in first["data"]["steps"] if s["step_id"] == "search")
        pin = await _edit(adapter, [{"op": "pin_run", "step_id": "search", "node_id": node_id}], tab_id)
        assert pin["ok"], pin
    calls.clear()
    rerun = json.loads(await run.ainvoke({**args, "scope": "single", "step_id": "summary"}, CFG))
    assert rerun.get("status") == "COMPLETED", rerun
    report = await adapter.preview_dag_execution(
        [], [], thread_id=TID, tab_id=tab_id, scope="single", target_step_id="summary")
    assert report["valid"], report
    assert not any(d["code"] == "params_changed" for d in report["reuse_drift"]), report
    assert not any(w["code"] == "REUSE_MISMATCH" for w in report["warnings"]), report
    assert calls == ["summarize-test"]
