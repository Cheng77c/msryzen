"""JobStore graph-doc v3 methods + the per-panel compat layer (track A5, Task 3)."""
from __future__ import annotations

from pathlib import Path

import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store, record_tab_run
from topdown_agent.runtime.graph_doc import GraphDocError, empty_doc, replace_panel
from topdown_agent.runtime.store import JobStore

BU_V2 = {
    "schema_version": 2,
    "active_tab_id": "tab-1",
    "tabs": [{
        "tab_id": "tab-1", "title": "BU", "origin": "user",
        "steps": [{"step_id": "a", "tool": "msfragger-closed"}], "edges": [],
        "positions": {"a": {"x": 1, "y": 2}}, "runs": [], "selection": [],
    }],
    "source": "user",
}
TD_V1 = {
    "panel": "top-down",
    "steps": [{"step_id": "c", "tool": "msconvert"}],
    "edges": [], "selection": [], "source": "agent",
}


@pytest_asyncio.fixture
async def store(tmp_path: Path):  # type: ignore[no-untyped-def]
    s = await make_job_store(tmp_path)
    yield s
    await s.close()


def _bare(tabs: list) -> list:
    """Tabs without the revisions the store stamps on every write (P5-W1)."""
    return [{k: v for k, v in t.items() if k not in ("rev", "group_rev", "epoch")} for t in tabs]


async def _save_both(s: JobStore) -> tuple[str, str]:
    bu_at = await s.save_draft_dag_snapshot("t1", "bottom-up", BU_V2)
    td_at = await s.save_draft_dag_snapshot("t1", "top-down", TD_V1)
    return bu_at, td_at


@pytest.mark.asyncio
async def test_compat_saves_land_in_one_doc_tagged_by_panel(store: JobStore) -> None:
    await _save_both(store)
    doc = await store.get_graph_doc("t1")
    assert doc["schema_version"] == 3
    by_panel = {t["panel"]: t for t in doc["tabs"]}
    assert len(doc["tabs"]) == 2
    assert by_panel["bottom-up"]["tab_id"] == "tab-1"
    assert by_panel["bottom-up"]["positions"] == {"a": {"x": 1, "y": 2}}
    assert by_panel["top-down"]["steps"] == TD_V1["steps"]


@pytest.mark.asyncio
async def test_compat_reads_return_the_shape_each_panel_was_written_in(
    store: JobStore,
) -> None:
    bu_at, td_at = await _save_both(store)
    # Saving top-down after bottom-up must not move bottom-up's updated_at.
    bu = await store.get_draft_dag_snapshot("t1", "bottom-up")
    assert {**bu, "tabs": _bare(bu["tabs"])} == {**BU_V2, "updated_at": bu_at}
    assert await store.get_draft_dag_snapshot("t1", "top-down") == {**TD_V1, "updated_at": td_at}


@pytest.mark.asyncio
async def test_deleting_one_panel_keeps_the_other(store: JobStore) -> None:
    await _save_both(store)
    assert await store.delete_draft_dag_snapshot("t1", "top-down") is True
    assert await store.get_draft_dag_snapshot("t1", "top-down") is None
    assert [t["panel"] for t in (await store.get_graph_doc("t1"))["tabs"]] == ["bottom-up"]
    assert (await store.get_draft_dag_snapshot("t1", "bottom-up"))["active_tab_id"] == "tab-1"


@pytest.mark.asyncio
async def test_save_graph_doc_rejects_an_invalid_doc(store: JobStore) -> None:
    bad = {**empty_doc(), "tabs": [{"tab_id": "x", "panel": "middle"}]}
    with pytest.raises(GraphDocError):
        await store.save_graph_doc("t1", bad)
    assert await store.get_graph_doc("t1") is None


@pytest.mark.asyncio
async def test_save_graph_doc_feeds_panel_views(store: JobStore) -> None:
    await store.save_draft_dag_snapshot("t1", "top-down", TD_V1)
    _, base = await store.get_graph_doc_with_version("t1")
    updated_at, version = await store.save_graph_doc(      # versioned: replaces the whole doc
        "t1", replace_panel(empty_doc(), "bottom-up", BU_V2), base_version=base,
    )
    assert (await store.get_graph_doc("t1"))["updated_at"] == updated_at
    # The per-panel write above already made version 1 (every write bumps).
    assert version == 2
    bu = await store.get_draft_dag_snapshot("t1", "bottom-up")
    assert _bare(bu["tabs"]) == BU_V2["tabs"] and bu["updated_at"] == updated_at
    # The doc is the whole thread: top-down had no tab in it, so it is gone.
    assert await store.get_draft_dag_snapshot("t1", "top-down") is None


def _doc_with(*tab_ids: str, panel: str = "bottom-up") -> dict:
    """A v3 doc holding one tab per id, all in `panel`."""
    return {
        **empty_doc(),
        "active_tab_id": tab_ids[0] if tab_ids else None,
        "panel_active": {
            "top-down": None, "bottom-up": None,
            panel: tab_ids[0] if tab_ids else None,
        },
        "tabs": [
            {**BU_V2["tabs"][0], "tab_id": t, "panel": panel} for t in tab_ids
        ],
    }


async def _seed_run(s: JobStore, tab_id: str, panel: str = "bottom-up") -> None:
    await record_tab_run(s, run_id=f"run-{panel}-{tab_id}", thread_id="t1", panel=panel, tab_id=tab_id,
        job_group_id=f"jg-{panel}-{tab_id}", dag_snapshot={},
    )


async def _run_ids(s: JobStore, tab_id: str, panel: str = "bottom-up") -> list[str]:
    rows = await s.list_tab_runs(thread_id="t1", panel=panel, tab_id=tab_id)
    return [r["run_id"] for r in rows]


@pytest.mark.asyncio
async def test_save_graph_doc_keeps_the_runs_of_tabs_it_no_longer_holds(
    store: JobStore,
) -> None:
    """FLIPPED by P0-6a (DEC-027 §1, D10): this used to assert that a whole-doc
    write deleted the run records of every tab it omitted. Closing a tab now only
    marks it, and nothing a save does may delete run records — only deleting the
    session does — so the omitted tab's runs stay."""
    await store.save_graph_doc("t1", _doc_with("tab-1", "tab-2"))
    await _seed_run(store, "tab-1")
    await _seed_run(store, "tab-2")

    await store.save_graph_doc("t1", _doc_with("tab-1"))

    assert await _run_ids(store, "tab-2") == ["run-bottom-up-tab-2"]
    assert await _run_ids(store, "tab-1") == ["run-bottom-up-tab-1"]


@pytest.mark.asyncio
async def test_save_graph_doc_keeps_every_run_when_the_tabs_are_unchanged(
    store: JobStore,
) -> None:
    await store.save_graph_doc("t1", _doc_with("tab-1", "tab-2"))
    await _seed_run(store, "tab-1")
    await _seed_run(store, "tab-2")

    await store.save_graph_doc("t1", _doc_with("tab-1", "tab-2"))

    assert await _run_ids(store, "tab-1") == ["run-bottom-up-tab-1"]
    assert await _run_ids(store, "tab-2") == ["run-bottom-up-tab-2"]


@pytest.mark.asyncio
async def test_save_graph_doc_never_deletes_runs_in_either_panel(
    store: JobStore,
) -> None:
    """FLIPPED by P0-6a: it used to prove the delete was keyed `(panel, tab_id)`
    (dropping bottom-up's `tab-1` left top-down's alone). With no delete at all,
    the same document must leave BOTH panels' runs standing."""
    doc = _doc_with("tab-1")
    doc["tabs"].append({**BU_V2["tabs"][0], "tab_id": "tab-1", "panel": "top-down"})
    doc["panel_active"]["top-down"] = "tab-1"
    await store.save_graph_doc("t1", doc)
    await _seed_run(store, "tab-1")
    await _seed_run(store, "tab-1", panel="top-down")

    await store.save_graph_doc("t1", _doc_with("tab-1", panel="top-down"))

    assert await _run_ids(store, "tab-1") == ["run-bottom-up-tab-1"]
    assert await _run_ids(store, "tab-1", panel="top-down") == ["run-top-down-tab-1"]


# ── optimistic concurrency (migration 015, design §6.2/§6.3) ────────────────


@pytest.mark.asyncio
async def test_version_starts_at_zero_and_every_write_bumps_it(store: JobStore) -> None:
    from topdown_agent.runtime.graph_doc import GraphDocConflict

    assert await store.get_graph_doc_with_version("t1") == (None, 0)
    _, v1 = await store.save_graph_doc("t1", _doc_with("tab-1"), base_version=0)
    assert v1 == 1
    # The agent's per-panel path bumps too, or the browser's next PUT would
    # carry a version that looks current and overwrite the agent's edit.
    await store.save_draft_dag_snapshot("t1", "top-down", TD_V1)
    doc, v2 = await store.get_graph_doc_with_version("t1")
    assert v2 == 2 and {t["panel"] for t in doc["tabs"]} == {"bottom-up", "top-down"}
    with pytest.raises(GraphDocConflict):
        await store.save_graph_doc("t1", _doc_with("tab-1"), base_version=v1)


@pytest.mark.asyncio
async def test_conflict_carries_the_current_doc_and_rolls_back(store: JobStore) -> None:
    from topdown_agent.runtime.graph_doc import GraphDocConflict

    await store.save_graph_doc("t1", _doc_with("tab-1", "tab-2"))
    await record_tab_run(store, run_id="r-1", thread_id="t1", panel="bottom-up", tab_id="tab-2",
        job_group_id="jg-1", dag_snapshot={"steps": []},
    )
    with pytest.raises(GraphDocConflict) as excinfo:
        await store.save_graph_doc("t1", _doc_with("tab-1"), base_version=0)
    assert excinfo.value.version == 1
    assert [t["tab_id"] for t in excinfo.value.doc["tabs"]] == ["tab-1", "tab-2"]
    # tab-2 was dropped by the losing write — its runs must survive it.
    runs = await store.list_tab_runs(
        thread_id="t1", panel="bottom-up", tab_id="tab-2",
    )
    assert [r["run_id"] for r in runs] == ["r-1"]
