"""The receipt of a first multi-input submission suggests sizing the batch with one representative
input first (DEC-343 item 3). It is a note on the receipt: nothing is held back or changed."""
from __future__ import annotations

import pytest

from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import run_workflow as rw
from topdown_agent.runtime import run_table
from tests.agent.test_run_workflow import TID, _capture_submit, _run, _tab, adapter  # noqa: F401
from tests.agent.test_run_workflow_multitab import _Submits, _variants  # noqa: F401
from tests.helpers.state import seed_thread

MARK = "one representative input"


async def _completed_run(adapter: AgentAdapter, tab_id: str) -> None:
    """A run of the tab that reached COMPLETED earlier in this conversation."""
    store = adapter._jm._store
    doc = await store.get_graph_doc(TID)
    panel = next(t["panel"] for t in doc["tabs"] if t["tab_id"] == tab_id)
    run_id = f"earlier-{tab_id}"
    await seed_thread(store, TID)
    await store.create_run(run_id=run_id, thread_id=TID, panel=panel, tab_id=tab_id,
                           job_group_id=f"grp-{run_id}", plan={})
    await store.transition_run(run_id=run_id, to=run_table.RUNNING)
    await store.transition_run(run_id=run_id, to=run_table.COMPLETED)


@pytest.mark.asyncio
async def test_first_multi_input_submission_carries_the_note(adapter, monkeypatch) -> None:
    tab_id = await _tab(adapter)
    seen = _capture_submit(adapter, monkeypatch)
    env = await _run(adapter, action="start", tab_id=tab_id, scope="all",
                     datasets=["/d/st_1.raw", "/d/st_2.raw", "/d/st_3.raw"])
    assert env["ok"] is True and env["status"] == "background", env
    assert seen["raw_paths"] == ["/d/st_1.raw", "/d/st_2.raw", "/d/st_3.raw"], "the submission was changed"
    assert MARK in env["message"]
    assert rw.TRIAL_RUN_NOTE in env["message"]


@pytest.mark.asyncio
async def test_a_single_input_gets_no_note(adapter, monkeypatch) -> None:
    tab_id = await _tab(adapter)
    _capture_submit(adapter, monkeypatch)
    env = await _run(adapter, action="start", tab_id=tab_id, scope="all", datasets=["/d/st_1.raw"])
    assert env["ok"] is True and env["status"] == "background", env
    assert MARK not in env["message"]


@pytest.mark.asyncio
async def test_after_a_completed_run_on_the_tab_the_note_is_gone(adapter, monkeypatch) -> None:
    tab_id = await _tab(adapter)
    await _completed_run(adapter, tab_id)
    _capture_submit(adapter, monkeypatch)
    env = await _run(adapter, action="start", tab_id=tab_id, scope="all",
                     datasets=["/d/st_1.raw", "/d/st_2.raw", "/d/st_3.raw"])
    assert env["ok"] is True and env["status"] == "background", env
    assert MARK not in env["message"]


@pytest.mark.asyncio
async def test_a_first_multi_input_batch_carries_the_note_once(adapter, monkeypatch, tmp_path) -> None:
    raws = []
    for name in ("a.raw", "b.raw"):
        p = tmp_path / name
        p.write_text("x")
        raws.append(str(p))
    ids = await _variants(adapter, 2)
    _Submits(adapter, monkeypatch)
    env = await _run(adapter, action="start", tab_ids=ids, datasets=raws)
    assert env["ok"] is True and env["status"] == "background", env
    assert env["message"].count(MARK) == 1
    for tid in ids:
        await _completed_run(adapter, tid)
    env = await _run(adapter, action="start", tab_ids=ids, datasets=raws)
    assert env["ok"] is True and env["status"] == "background", env
    assert MARK not in env["message"]

