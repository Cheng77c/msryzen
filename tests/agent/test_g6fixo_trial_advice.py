"""The sizing advice for a first multi-input submission is given when the workflow is edited,
before anything is submitted, and only once (G6 batch O, item 2)."""
from __future__ import annotations

import pytest

from tests.agent.test_g6fixh_trial_run_note import MARK, _completed_run
from tests.agent.test_run_workflow import TID, _capture_submit, _edit, _run, _tab, adapter  # noqa: F401
from topdown_agent.agent.tools import run_workflow as rw


async def _attach(adapter, tab_id: str, paths: list[str]) -> None:
    """Spectra attached to the tab the way the canvas holds them."""
    store = adapter._jm._store
    doc = await store.get_graph_doc(TID)
    for t in doc["tabs"]:
        if t["tab_id"] == tab_id:
            t["raw_paths"] = paths
    await store.save_graph_doc(TID, doc)


FILES = ["/d/st_1.raw", "/d/st_2.raw", "/d/st_3.raw"]


@pytest.mark.asyncio
async def test_edit_receipt_advises_a_trial_run_for_several_inputs(adapter) -> None:
    tab_id = await _tab(adapter)
    await _attach(adapter, tab_id, FILES)
    env = await _edit(adapter, [{"op": "set_params", "step_id": "deconv", "params": {}}], tab_id)
    assert env["ok"] is True, env
    assert env["data"]["ready_to_run"] is True
    assert MARK in env["message"] and rw.TRIAL_RUN_ADVICE in env["message"]


@pytest.mark.asyncio
async def test_the_advice_comes_once_and_the_submission_receipt_does_not_repeat_it(adapter, monkeypatch) -> None:
    tab_id = await _tab(adapter)
    await _attach(adapter, tab_id, FILES)
    first = await _edit(adapter, [{"op": "set_params", "step_id": "deconv", "params": {}}], tab_id)
    assert MARK in first["message"]
    again = await _edit(adapter, [{"op": "set_params", "step_id": "deconv", "params": {}}], tab_id)
    assert MARK not in again["message"]
    seen = _capture_submit(adapter, monkeypatch)
    env = await _run(adapter, action="start", tab_id=tab_id, scope="all", datasets=FILES)
    assert env["ok"] is True and env["status"] == "background", env
    assert seen["raw_paths"] == FILES, "the submission was changed"
    assert MARK not in env["message"]


@pytest.mark.asyncio
async def test_no_advice_for_one_input_or_after_a_completed_run(adapter) -> None:
    tab_id = await _tab(adapter)
    await _attach(adapter, tab_id, FILES[:1])
    one = await _edit(adapter, [{"op": "set_params", "step_id": "deconv", "params": {}}], tab_id)
    assert MARK not in one["message"]
    await _attach(adapter, tab_id, FILES)
    await _completed_run(adapter, tab_id)
    done = await _edit(adapter, [{"op": "set_params", "step_id": "deconv", "params": {}}], tab_id)
    assert MARK not in done["message"]


@pytest.mark.asyncio
async def test_without_an_edit_hint_the_submission_receipt_still_gives_it(adapter, monkeypatch) -> None:
    tab_id = await _tab(adapter)
    _capture_submit(adapter, monkeypatch)
    env = await _run(adapter, action="start", tab_id=tab_id, scope="all", datasets=FILES)
    assert env["message"].count(MARK) == 1
