"""rvH2 P1-3: the sizing note judges the inputs this call submits. Explicit datasets replace the
tab's attached files for the run, so they decide; the plan's count applies only when none are passed."""
from __future__ import annotations

import pytest

from tests.agent.test_run_workflow import TID, _capture_submit, _run, _tab, adapter  # noqa: F401

MARK = "one representative input"


async def _attach(adapter, tab_id: str, raws: list[str]) -> None:
    ok = await adapter._jm._store.update_graph_tab(TID, "bottom-up", tab_id, {"raw_paths": raws})
    assert ok, "could not attach raw_paths to the tab"


@pytest.mark.asyncio
async def test_three_attached_but_one_explicit_dataset_is_a_single_input_submission(adapter, monkeypatch) -> None:
    tab_id = await _tab(adapter)
    await _attach(adapter, tab_id, ["/d/x1.raw", "/d/x2.raw", "/d/x3.raw"])
    seen = _capture_submit(adapter, monkeypatch)
    env = await _run(adapter, action="start", tab_id=tab_id, scope="all", datasets=["/d/one.raw"])
    assert env["ok"] is True and seen["raw_paths"] == ["/d/one.raw"]
    assert MARK not in env["message"], "a one-file trial run on a tab with three attached files got the note"


@pytest.mark.asyncio
async def test_one_attached_but_three_explicit_datasets_is_a_multi_input_submission(adapter, monkeypatch) -> None:
    tab_id = await _tab(adapter)
    await _attach(adapter, tab_id, ["/d/x1.raw"])
    seen = _capture_submit(adapter, monkeypatch)
    env = await _run(adapter, action="start", tab_id=tab_id, scope="all", datasets=["/d/a.raw", "/d/b.raw", "/d/c.raw"])
    assert env["ok"] is True and seen["raw_paths"] == ["/d/a.raw", "/d/b.raw", "/d/c.raw"]
    assert MARK in env["message"], "three explicit files on a tab with one attached file: no note"


@pytest.mark.asyncio
async def test_three_attached_and_no_datasets_gets_the_note(adapter, monkeypatch) -> None:
    tab_id = await _tab(adapter)
    await _attach(adapter, tab_id, ["/d/x1.raw", "/d/x2.raw", "/d/x3.raw"])
    seen = _capture_submit(adapter, monkeypatch)
    env = await _run(adapter, action="start", tab_id=tab_id, scope="all")
    assert env["ok"] is True and seen["raw_paths"] == []
    assert MARK in env["message"]
