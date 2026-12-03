"""G5FIX-P4: soft hint when several spectra files have no sample list; Percolator
training fallback and the effective philosopher filter are told in the facts."""
from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from tests.agent.test_r1_prod_refusal_and_edit import CFG, _call, adapter  # noqa: F401

FILES = ["/data/HeLa.rep1.mzML", "/data/HeLa.rep2.mzML", "/data/HeLa.rep3.mzML"]
HINT = "no sample list"


async def _tab_with_files(adapter, files: list[str]) -> str:
    env = await _call(adapter, "edit_workflow", ops=[
        {"op": "add_step", "step_id": "convert", "tool": "msconvert"}])
    tab_id = env["data"]["tab_id"]
    ok = await adapter.set_tab_raw_paths(
        thread_id=CFG["configurable"]["thread_id"], panel=env["data"]["panel"],
        tab_id=tab_id, raw_paths=files)
    assert ok
    return tab_id


# ① several spectra files, no sample list: edit receipt says so and no longer says "do not ask"
@pytest.mark.asyncio
async def test_edit_receipt_flags_missing_sample_list(adapter) -> None:  # noqa: F811
    tab_id = await _tab_with_files(adapter, FILES)
    env = await _call(adapter, "edit_workflow", tab_id=tab_id, ops=[
        {"op": "set_params", "step_id": "convert", "params": {}}])
    msg = env["message"]
    assert HINT in msg and "propose_samples" in msg, msg
    assert "do not ask the user to run it" not in msg, msg
    assert env["data"]["ready_to_run"] is True          # soft: the gate is unchanged


@pytest.mark.asyncio
async def test_single_file_or_listed_samples_get_no_hint(adapter) -> None:  # noqa: F811
    tab_id = await _tab_with_files(adapter, FILES[:1])
    env = await _call(adapter, "edit_workflow", tab_id=tab_id, ops=[
        {"op": "set_params", "step_id": "convert", "params": {}}])
    assert HINT not in env["message"] and "do not ask the user to run it" in env["message"]


@pytest.mark.asyncio
async def test_a_batch_that_proposes_a_list_gets_no_hint(adapter) -> None:  # noqa: F811
    tab_id = await _tab_with_files(adapter, FILES)
    env = await _call(adapter, "edit_workflow", tab_id=tab_id, ops=[
        {"op": "propose_samples", "name": "s", "files": FILES}])
    assert HINT not in env["message"], env["message"]


@pytest.mark.asyncio
async def test_run_receipt_flags_missing_sample_list(adapter, monkeypatch) -> None:  # noqa: F811
    tab_id = await _tab_with_files(adapter, [])

    async def _submit(**kw: Any):
        return ({"job_group_id": "g1", "node_id": "n1", "output_dir": ""},
                asyncio.ensure_future(asyncio.sleep(30)))

    monkeypatch.setattr(adapter, "submit_dag_oneshot", _submit)
    env = await _call(adapter, "run_workflow", action="start", tab_id=tab_id, datasets=FILES)
    assert HINT in env["message"] and "propose_samples" in env["message"], env["message"]


# ② Percolator fell back to its default weights: the fact and the note say so
LOG_FALLBACK = (
    "Found 121 PSMs\n"
    "Train/test set contains 105 positives and 16 negatives, size ratio=6.5625 and pi0=1\n"
    "Warning : the number of positive samples read is too small to perform a correct classification.\n"
    "Found 0 test set PSMs with q<0.01.\nNo targets found with q<0.01\n"
    "Resetting score vector, using default vector. Use --override flag to prevent this.\n")
LOG_FINE = "Found 5000 PSMs\nTrain/test set contains 4000 positives and 1000 negatives\nIteration 10:\tEstimated 900 PSMs with q<0.01\n"


def _perc_facts(tmp_path, text: str) -> dict:
    from topdown_agent.service.facts import compute_facts
    from topdown_agent.service.specs import TOOL_SPECS

    log = tmp_path / "percolator.log"
    log.write_text(text)
    return compute_facts(TOOL_SPECS["percolator"], output_files=(), input_paths=(), params={},
                         log_file=log)


def test_percolator_training_fallback_is_a_fact(tmp_path) -> None:
    f = _perc_facts(tmp_path, LOG_FALLBACK)["percolator"]
    assert f["training_fallback"] is True
    assert "trainFDR" in f["reason"] and "default weights" in f["reason"] and f["positives"] == 105 and f["negatives"] == 16, f


def test_a_normal_percolator_log_has_no_fallback_fact(tmp_path) -> None:
    assert "percolator" not in _perc_facts(tmp_path, LOG_FINE)


@pytest.mark.asyncio
async def test_the_finish_note_tells_the_fallback(tmp_path) -> None:
    from types import SimpleNamespace

    from topdown_agent.agent.tools._shared import input_changes_note

    d = tmp_path / "p"
    (d / ".run").mkdir(parents=True)
    (d / ".run" / "facts.json").write_text(json.dumps(_perc_facts(tmp_path, LOG_FALLBACK)))
    node = SimpleNamespace(node_id="p", tool="percolator", status="COMPLETED", output_dir=str(d),
                           parent_node_ids=[])
    note = await input_changes_note([node])
    assert "default weights" in note and "trainFDR" in note and "105 positive" in note, note


@pytest.mark.asyncio
async def test_the_runner_puts_the_log_fact_into_the_run_record(tmp_path) -> None:
    from dataclasses import replace

    from topdown_agent.service.models import ToolServiceConfig
    from topdown_agent.service.runner import run_tool_process
    from topdown_agent.service.specs import TOOL_SPECS

    spec = replace(TOOL_SPECS["percolator"], expected_output_patterns=(),
                   hooks={**TOOL_SPECS["percolator"].hooks, "validate_inputs": lambda inputs, params: None},
                   build_command=lambda params, inputs, out: [
                       "python3", "-c", f"print({LOG_FALLBACK!r})\n"
                       "for n in ('target_psms.tsv', 'decoy_psms.tsv', 'psm_level_target.tsv', "
                       "'psm_level_decoy.tsv'): open(n, 'w').write('PSMId\\tq-value\\n')"])
    result = await run_tool_process(spec, (), tmp_path, {"binary_path": "/usr/bin/python3"},
                                    ToolServiceConfig())
    assert result.status == "completed", (result.error_code, result.error_message)
    assert result.metadata["execution"]["facts"]["percolator"]["training_fallback"] is True


# ③ philosopher-report: the thresholds that really cut psm.tsv, and what report_decoys does
def _report_facts(tmp_path, **params) -> dict:
    from topdown_agent.service.facts import compute_facts
    from topdown_agent.service.specs import TOOL_SPECS

    log = tmp_path / "philosopher-report_stdout.log"
    log.write_text("")
    return compute_facts(TOOL_SPECS["philosopher-report"], output_files=(), input_paths=(),
                         params=params, log_file=log)


def test_report_facts_state_every_threshold_that_cuts_the_psm_table(tmp_path) -> None:
    f = _report_facts(tmp_path, psm_fdr=0.05)["effective_filters"]
    assert f["psm_fdr"] == 0.05 and f["peptide_fdr"] == 0.01 and f["ion_fdr"] == 0.01
    assert f["protein_fdr"] == 0.01
    assert "psm.tsv" in f["note"] and "all" in f["note"]
    assert "decoy" not in f["note"].lower()


def test_without_inference_the_protein_threshold_is_not_in_force(tmp_path) -> None:
    f = _report_facts(tmp_path, inference=False)["effective_filters"]
    assert f["protein_fdr"] is None


def test_report_decoys_true_says_decoys_may_still_be_absent(tmp_path) -> None:
    f = _report_facts(tmp_path, report_decoys=True)["effective_filters"]
    assert f["report_decoys"] is True and "decoy" in f["note"].lower() and "may" in f["note"]


@pytest.mark.asyncio
async def test_the_finish_note_tells_a_psm_fdr_the_other_thresholds_override(tmp_path) -> None:
    from types import SimpleNamespace

    from topdown_agent.agent.tools._shared import input_changes_note

    def node(name: str, **params):
        d = tmp_path / name
        (d / ".run").mkdir(parents=True)
        (d / ".run" / "facts.json").write_text(json.dumps(_report_facts(tmp_path, **params)))
        return SimpleNamespace(node_id=name, tool="philosopher-report", status="COMPLETED",
                               output_dir=str(d), parent_node_ids=[])

    loose = await input_changes_note([node("a", psm_fdr=0.05)])
    assert "psm_fdr" in loose and "0.05" in loose and "does not loosen" in loose, loose
    decoys = await input_changes_note([node("b", report_decoys=True)])
    assert "decoy" in decoys.lower() and "may" in decoys, decoys
    assert "psm.tsv" in await input_changes_note([node("c")])
