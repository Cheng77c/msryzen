from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from tests.agent import test_edit_workflow
from tests.agent.test_edit_workflow import CFG, TID, _edit, _tool
from tests.ptm_fixtures import DICTIONARY, FASTA, MODIFICATIONS, MSALIGN
from tests.runtime.test_dag_runner import _FakeRunHandle, _result
from topdown_agent.runtime import ptm_format, ptm_loader
from topdown_agent.service import checks
from topdown_agent.service.specs import TOOL_SPECS

adapter = test_edit_workflow.adapter


@pytest.mark.asyncio
@pytest.mark.parametrize("parameter_source", ["receipt", "override"])
async def test_ptm_receipt_path_is_readable_by_submitted_workflow(adapter, tmp_path, monkeypatch, parameter_source):
    monkeypatch.setattr(ptm_loader, "load_dictionary", lambda: DICTIONARY)
    receipt = json.loads(await _tool(adapter, "ptm_lookup").ainvoke(
        {"op": "protocol", "scenario": "neutral", "output_path": "protocol/mods.txt"}, CFG))
    assert receipt["ok"], receipt
    params = {**receipt["data"]["workflow_params"], "fixed_mod": "C57", "no_topfd_feature": True}
    (tmp_path / "seq.fasta").write_text(FASTA)
    (tmp_path / "ions.mzML").write_text("<mzML></mzML>")
    loaded = []

    async def read_as_engine(tool, input_specs, output_dir, params=None):
        if tool == "topfd":
            spectra = Path(output_dir) / "ions_ms2.msalign"
            spectra.parent.mkdir(parents=True, exist_ok=True)
            spectra.write_text(MSALIGN)
            return _FakeRunHandle(replace(_result(tool, outs=(str(spectra),)), output_dir=str(output_dir)))
        assert tool == "toppic"
        spec = TOOL_SPECS["toppic"]
        inputs = tuple(Path(spec.path) for spec in input_specs)
        checks.validate_inputs(spec, inputs, params)
        command = spec.build_command(params, inputs, Path(output_dir))
        path = Path(output_dir) / command[command.index("-b") + 1]
        loaded.extend(ptm_format.parse_modifications(path.read_text()))
        return _FakeRunHandle(replace(_result(tool), output_dir=str(output_dir)))

    monkeypatch.setattr(adapter._jm._service, "submit", read_as_engine)
    deconvolve = {"step_id": "deconvolve", "tool": "topfd"}
    step = {"step_id": "search", "tool": "toppic", "params": params}
    edge = {"from": "deconvolve", "to": "search"}
    if parameter_source == "receipt":
        edited = await _edit(adapter, [{"op": "add_step", **deconvolve}, {"op": "add_step", **step},
                                       {"op": "connect", **edge}])
        assert edited["ok"], edited
        result = json.loads(await _tool(adapter, "run_workflow").ainvoke({
            "action": "start", "tab_id": edited["data"]["tab_id"],
            "datasets": ["ions.mzML", "seq.fasta"], "wait": True,
        }, CFG))
        assert result["ok"], result
    else:
        _, task = await adapter.submit_dag_oneshot(
            [deconvolve, step], [edge], ["ions.mzML"], "seq.fasta",
            {"search": {"variable_ptm_file_name": "protocol/mods.txt"}}, None, thread_id=TID,
        )
        result = await task
        assert result.ok, result
    assert loaded == MODIFICATIONS
    assert params["variable_ptm_file_name"] == "protocol/mods.txt"


@pytest.mark.asyncio
async def test_recommend_materialize_edit_and_engine_read(adapter, tmp_path, monkeypatch):
    monkeypatch.setattr(ptm_loader, "load_dictionary", lambda: DICTIONARY)
    tool = _tool(adapter, "ptm_lookup")
    result = json.loads(await tool.ainvoke({"op": "protocol", "scenario": "neutral", "output_path": "mods.txt"},
                                         {"configurable": {"thread_id": "t-edit"}}))
    assert result["ok"], result
    data = result["data"]
    assert data.get("variable_modifications") == MODIFICATIONS
    assert data["variable_ptm_file_name"] == "mods.txt"
    mod_file = tmp_path / data["variable_ptm_file_name"]
    assert mod_file.read_text() == data["variable_ptm_file_content"]
    assert data["validation"]["valid"] is True
    params = data["workflow_params"]
    assert params["variable_ptm_file_name"] == "mods.txt"
    edited = await _edit(adapter, [
        {"op": "add_step", "step_id": "search", "tool": "toppic"},
        {"op": "set_params", "step_id": "search", "params": params},
    ])
    assert edited["ok"], edited
    assert not any(w["code"] == "MODIFICATION_SEARCH_INACTIVE"
                   for w in edited["data"]["preflight"]["warnings"])
    binary = shutil.which("toppic")
    if not binary:
        pytest.skip("TopPIC binary unavailable; equivalent reader checked separately")
    fasta, spectra = tmp_path / "seq.fasta", tmp_path / "ions.msalign"
    fasta.write_text(FASTA)
    spectra.write_text(MSALIGN)
    completed = subprocess.run([binary, "-x", "-g", "-u", "1", "-s", "0", "-S", "1",
                                "-b", str(mod_file), str(fasta), str(spectra)],
                               cwd=tmp_path, capture_output=True, text=True, timeout=90)
    log = completed.stdout + completed.stderr
    assert completed.returncode == 0, log
    assert "Version:" in log and "1.8.1" in log
    assert "Neutral shift" in log and "Terminal shift" in log
    assert "Variable PTM search - finished." in log
    from topdown_agent.service.modification_contract import modification_configuration, observe_modifications
    from topdown_agent.service.specs import TOOL_SPECS
    log_path = tmp_path / "engine.log"
    log_path.write_text(log)
    engine_params = {**params, "variable_ptm_file_name": str(mod_file)}
    record = observe_modifications(modification_configuration(TOOL_SPECS["toppic"], engine_params), log_path)
    assert record["loaded_variable_modifications"] == MODIFICATIONS
    assert record["variable_search_executed"] is True
    assert "variable_ptm" in record["observed_search_stages"]
    print(log)
    print(json.dumps(record, ensure_ascii=False))


@pytest.mark.asyncio
async def test_edit_receipt_explains_missing_set(adapter):
    result = await _edit(adapter, [{"op": "add_step", "tool": "toppic",
                                   "params": {"variable_ptm_num": 2}}])
    assert result["ok"], result
    warnings = result["data"]["preflight"]["warnings"]
    assert any(w["code"] == "MODIFICATION_SEARCH_INACTIVE"
               and "the variable modification search will not run" in w["message"] for w in warnings)


@pytest.mark.asyncio
async def test_completion_notice_carries_observed_modifications():
    from types import SimpleNamespace

    from topdown_agent.agent.tools._shared import key_run_parameters
    record = {"loaded_variable_modifications": [], "variable_search_executed": False,
              "observed_search_stages": ["zero_shift"]}
    node = SimpleNamespace(node_id="neutral", tool="toppic", status="COMPLETED",
                           job_group_id="", metadata={"execution": {"modifications": record}})
    notice = await key_run_parameters([node], None)
    assert notice and notice[0]["modifications"] == record
