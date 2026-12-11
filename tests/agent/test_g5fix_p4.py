"""G5FIX-P4: soft hint when several spectra files have no sample list; Percolator
training fallback and the effective philosopher filter are told in the facts."""
from __future__ import annotations

import asyncio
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


# ③ philosopher-report: the thresholds that really cut psm.tsv, and what report_decoys does
def _report_facts(tmp_path, **params) -> dict:
    from topdown_agent.service.facts import compute_facts
    from topdown_agent.service.specs import TOOL_SPECS

    log = tmp_path / "philosopher-report_stdout.log"
    log.write_text("")
    return compute_facts(TOOL_SPECS["philosopher-report"], output_files=(), input_paths=(),
                         params=params, log_file=log)
