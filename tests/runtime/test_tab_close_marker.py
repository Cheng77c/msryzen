"""P0-6a T1-T4: closing a tab only marks it (DEC-027 §1, D10).

Written against names that exist before and after the change (JobStore,
``save_graph_doc`` / ``save_draft_dag_snapshot`` / ``get_draft_dag_snapshot``,
``dag_tab_runs``), so on the old code they fail on the assertion, not on a
missing import. ``closed_at`` is just a field on the tab dict.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store, record_tab_run
from topdown_agent.runtime.graph_doc import empty_doc
from topdown_agent.runtime.store import JobStore

CLOSED = "2026-10-03T08:00:00+00:00"


def _tab(tab_id: str, panel: str = "bottom-up", **extra) -> dict:
    return {
        "tab_id": tab_id, "panel": panel, "title": tab_id, "origin": "user",
        "steps": [{"step_id": "a", "tool": "msfragger-closed", "params": {"k": tab_id}}],
        "edges": [], "positions": {"a": {"x": 1, "y": 2}}, "runs": [], "selection": [],
        **extra,
    }


def _doc(*tabs: dict) -> dict:
    live = [t for t in tabs if not t.get("closed_at")]
    return {
        **empty_doc(),
        "active_tab_id": live[0]["tab_id"] if live else None,
        "panel_active": {"top-down": None,
                         "bottom-up": live[0]["tab_id"] if live else None},
        "tabs": list(tabs),
    }


@pytest_asyncio.fixture
async def store(tmp_path: Path):  # type: ignore[no-untyped-def]
    s = await make_job_store(tmp_path)
    yield s
    await s.close()


async def _seed_run(s: JobStore, tab_id: str) -> None:
    await record_tab_run(s, run_id=f"run-{tab_id}", thread_id="t1", panel="bottom-up", tab_id=tab_id,
        job_group_id=f"jg-{tab_id}", dag_snapshot={"steps": [], "edges": []},
    )
    await s.finish_run(f"run-{tab_id}", aggregate_status="COMPLETED")


async def _runs(s: JobStore, tab_id: str) -> list[dict]:
    return await s.list_tab_runs(thread_id="t1", panel="bottom-up", tab_id=tab_id)


@pytest.mark.asyncio
async def test_t1_closing_a_tab_keeps_its_runs_whole_doc_write(store: JobStore) -> None:
    await store.save_graph_doc("t1", _doc(_tab("tab-1"), _tab("tab-2")))
    await _seed_run(store, "tab-2")

    # the way the new client closes: the tab stays, carrying the mark
    await store.save_graph_doc("t1", _doc(_tab("tab-1"), _tab("tab-2", closed_at=CLOSED)))
    assert [r["run_id"] for r in await _runs(store, "tab-2")] == ["run-tab-2"]

    # an older client that simply omits the tab: its runs still stand
    await store.save_graph_doc("t1", _doc(_tab("tab-1")))
    assert [r["run_id"] for r in await _runs(store, "tab-2")] == ["run-tab-2"]


@pytest.mark.asyncio
async def test_t2_reopen_restores_nodes_runs_and_products_even_across_a_restart(
    tmp_path: Path,
) -> None:
    """G1-9: close, restart the backend while it is closed, reopen: the tab, its
    runs and its recorded products are what they were before the close."""
    s = await make_job_store(tmp_path)
    original = _tab("tab-2", steps=[{"step_id": "a", "tool": "toppic",
                                      "params": {"k": 1}, "pinned_run": {"node_id": "n9",
                                      "output_files": ["/o/x.tsv"]}}])
    await s.save_graph_doc("t1", _doc(_tab("tab-1"), original))
    await _seed_run(s, "tab-2")
    runs_before = await _runs(s, "tab-2")

    await s.save_graph_doc("t1", _doc(_tab("tab-1"), {**original, "closed_at": CLOSED}))
    await s.close()

    s2 = await make_job_store(tmp_path)  # the backend restarted while the tab was closed
    try:
        doc, version = await s2.get_graph_doc_with_version("t1")
        closed = next(t for t in doc["tabs"] if t["tab_id"] == "tab-2")
        assert closed["closed_at"] == CLOSED
        reopened = {k: v for k, v in closed.items() if k != "closed_at"}
        # reopening is only possible with a version (DEC-054: an unversioned write keeps the mark)
        await s2.save_graph_doc("t1", {**doc, "tabs": [
            next(t for t in doc["tabs"] if t["tab_id"] == "tab-1"), reopened]}, base_version=version)
        doc2 = await s2.get_graph_doc("t1")
        tab2 = next(t for t in doc2["tabs"] if t["tab_id"] == "tab-2")
        server_owned = ("rev", "group_rev", "epoch")      # P5-W1: revisions move with every content change
        assert {k: v for k, v in tab2.items() if k not in server_owned} == \
            {k: v for k, v in original.items() if k not in server_owned}
        assert await _runs(s2, "tab-2") == runs_before
        view = await s2.get_draft_dag_snapshot("t1", "bottom-up")
        assert [t["tab_id"] for t in view["tabs"]] == ["tab-1", "tab-2"]
    finally:
        await s2.close()


@pytest.mark.asyncio
async def test_t3_the_legacy_writer_does_not_wipe_the_close_mark(store: JobStore) -> None:
    """`replace_panel` (POST /dag-snapshots[/v2], the agent's draft builders) used to
    replace the panel's whole tab list, so a closed tab — which the legacy view
    does not show — vanished from the document with its mark."""
    await store.save_graph_doc("t1", _doc(_tab("tab-1"), _tab("tab-2", closed_at=CLOSED)))
    view = await store.get_draft_dag_snapshot("t1", "bottom-up")
    assert [t["tab_id"] for t in view["tabs"]] == ["tab-1"]
    view["tabs"][0]["title"] = "renamed by an old client"

    await store.save_draft_dag_snapshot("t1", "bottom-up", view)

    doc = await store.get_graph_doc("t1")
    by_id = {t["tab_id"]: t for t in doc["tabs"]}
    assert by_id["tab-1"]["title"] == "renamed by an old client"
    assert by_id["tab-2"].get("closed_at") == CLOSED
    assert by_id["tab-2"]["steps"] == _tab("tab-2")["steps"]


@pytest.mark.asyncio
async def test_t4_rollback_view_shows_a_closed_tab_as_deleted_but_the_data_is_there(
    store: JobStore,
) -> None:
    await store.save_graph_doc("t1", _doc(_tab("tab-1"), _tab("tab-2", closed_at=CLOSED)))
    await _seed_run(store, "tab-2")

    # the per-panel view hides the closed tab
    view = await store.get_draft_dag_snapshot("t1", "bottom-up")
    assert [t["tab_id"] for t in view["tabs"]] == ["tab-1"]
    # the new tables hold everything
    doc = await store.get_graph_doc("t1")
    assert {t["tab_id"] for t in doc["tabs"]} == {"tab-1", "tab-2"}
    assert len(await _runs(store, "tab-2")) == 1

    # a panel whose every tab is closed has no view at all
    await store.save_graph_doc("t1", _doc(_tab("tab-1", closed_at=CLOSED),
                                          _tab("tab-2", closed_at=CLOSED)))
    assert await store.get_draft_dag_snapshot("t1", "bottom-up") is None
    assert len((await store.get_graph_doc("t1"))["tabs"]) == 2


@pytest.mark.asyncio
async def test_closed_tab_active_in_the_legacy_view_falls_back_to_an_open_one(
    store: JobStore,
) -> None:
    doc = _doc(_tab("tab-1"), _tab("tab-2", closed_at=CLOSED))
    doc["panel_active"]["bottom-up"] = "tab-2"
    await store.save_graph_doc("t1", doc)
    view = await store.get_draft_dag_snapshot("t1", "bottom-up")
    assert view["active_tab_id"] == "tab-1"


@pytest.mark.asyncio
async def test_a_closed_at_that_is_not_a_string_is_rejected(store: JobStore) -> None:
    from topdown_agent.runtime.graph_doc import GraphDocError
    with pytest.raises(GraphDocError):
        await store.save_graph_doc("t1", _doc(_tab("tab-1", closed_at=123)))
