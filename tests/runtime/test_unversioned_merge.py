"""P0-6c (DEC-054): an unversioned whole-document write is merged per tab, in the
store's transaction. Written against names that exist before and after the change."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store
from topdown_agent.runtime.graph_doc import GraphDocConflict, empty_doc
from topdown_agent.runtime.store import JobStore

CLOSED = "2026-10-03T08:00:00+00:00"
T = "t1"


def _tab(tab_id: str, panel: str = "bottom-up", **extra) -> dict:
    return {"tab_id": tab_id, "panel": panel, "title": tab_id, "origin": "user",
            "steps": [{"step_id": "a", "tool": "msconvert", "params": {}}],
            "edges": [], "positions": {}, "runs": [], "selection": [], **extra}


def _doc(*tabs: dict) -> dict:
    live = [t for t in tabs if isinstance(t, dict) and not t.get("closed_at")]
    first = live[0].get("tab_id") if live else None
    return {**empty_doc(), "active_tab_id": first,
            "panel_active": {"top-down": None, "bottom-up": first}, "tabs": list(tabs)}


@pytest_asyncio.fixture
async def store(tmp_path: Path):
    s = await make_job_store(tmp_path)
    yield s
    await s.close()


def _ids(doc: dict) -> list[str]:
    return [t["tab_id"] for t in doc["tabs"]]


def _by(doc: dict) -> dict:
    return {t["tab_id"]: t for t in doc["tabs"]}


@pytest.mark.asyncio
async def test_put_keeps_a_stored_tab_the_write_does_not_mention(store: JobStore) -> None:
    await store.save_graph_doc(T, _doc(_tab("A"), _tab("B")))
    await store.save_graph_doc(T, _doc(_tab("A", title="renamed")))
    doc = await store.get_graph_doc(T)
    assert sorted(_ids(doc)) == ["A", "B"] and _by(doc)["A"]["title"] == "renamed"


@pytest.mark.asyncio
async def test_put_cannot_clear_closed_at_but_can_set_it(store: JobStore) -> None:
    await store.save_graph_doc(T, _doc(_tab("A"), _tab("B", closed_at=CLOSED)))
    await store.save_graph_doc(T, _doc(_tab("A"), _tab("B")))                 # reopen attempt
    assert _by(await store.get_graph_doc(T))["B"].get("closed_at") == CLOSED
    await store.save_graph_doc(T, _doc(_tab("A", closed_at=CLOSED), _tab("B")))   # close A
    assert _by(await store.get_graph_doc(T))["A"].get("closed_at") == CLOSED


@pytest.mark.asyncio
async def test_a_versioned_put_still_reopens_and_still_replaces(store: JobStore) -> None:
    await store.save_graph_doc(T, _doc(_tab("A"), _tab("B", closed_at=CLOSED)))
    _doc_now, version = await store.get_graph_doc_with_version(T)
    await store.save_graph_doc(T, _doc(_tab("B")), base_version=version)
    doc = await store.get_graph_doc(T)
    assert _ids(doc) == ["B"] and not doc["tabs"][0].get("closed_at")
    with pytest.raises(GraphDocConflict):
        await store.save_graph_doc(T, _doc(_tab("A")), base_version=version)


@pytest.mark.asyncio
async def test_two_concurrent_unversioned_writes_do_not_lose_each_others_tab(store: JobStore) -> None:
    await store.save_graph_doc(T, _doc(_tab("A")))
    await asyncio.gather(*(store.save_graph_doc(T, _doc(_tab("A"), _tab(f"N{i}"))) for i in range(6)))
    assert sorted(_ids(await store.get_graph_doc(T))) == ["A"] + [f"N{i}" for i in range(6)]


@pytest.mark.asyncio
async def test_snapshot_v2_keeps_other_tabs_and_the_close_mark(store: JobStore) -> None:
    await store.save_graph_doc(T, _doc(_tab("A"), _tab("B", closed_at=CLOSED), _tab("C")))
    snap = {"schema_version": 2, "active_tab_id": "A", "tabs": [_tab("A", title="x"), _tab("B")]}
    await store.save_draft_dag_snapshot(T, "bottom-up", snap)
    doc = await store.get_graph_doc(T)
    assert sorted(_ids(doc)) == ["A", "B", "C"]
    assert _by(doc)["B"].get("closed_at") == CLOSED and _by(doc)["A"]["title"] == "x"


@pytest.mark.asyncio
async def test_snapshot_v2_can_close_a_tab(store: JobStore) -> None:
    await store.save_graph_doc(T, _doc(_tab("A"), _tab("B")))
    snap = {"schema_version": 2, "active_tab_id": "A", "tabs": [_tab("A"), _tab("B", closed_at=CLOSED)]}
    await store.save_draft_dag_snapshot(T, "bottom-up", snap)
    assert _by(await store.get_graph_doc(T))["B"].get("closed_at") == CLOSED


@pytest.mark.asyncio
async def test_snapshot_v1_on_an_empty_thread_still_makes_a_tab(store: JobStore) -> None:
    await store.save_draft_dag_snapshot(T, "bottom-up", {"panel": "bottom-up", "steps": [], "edges": []})
    assert len((await store.get_graph_doc(T))["tabs"]) == 1


BAD = [{"panel": "bottom-up", "title": "no id", "steps": [1]}, "junk", None,
       {"tab_id": "D", "panel": "bottom-up", "closed_at": 12345, "steps": [{"step_id": "s"}]},
       {"tab_id": "E", "panel": "weird", "steps": []}]


async def _plant_bad(store: JobStore) -> None:
    await store.save_graph_doc(T, _doc(_tab("A")))
    bad = _doc(_tab("A"))
    bad["tabs"] += BAD
    async with store.transaction() as db:
        await db.execute("UPDATE graph_docs SET doc_json = ? WHERE thread_id = ?", (json.dumps(bad), T))


async def _bad_left(store: JobStore) -> list:
    return [t for t in (await store.get_graph_doc(T))["tabs"] if t in BAD]


@pytest.mark.asyncio
async def test_a_bad_stored_record_survives_an_unversioned_put(store: JobStore) -> None:
    await _plant_bad(store)
    await store.save_graph_doc(T, _doc(_tab("A", title="after")))
    doc = await store.get_graph_doc(T)
    assert _by_ok(doc)["A"]["title"] == "after"
    assert await _bad_left(store) == BAD


def _by_ok(doc: dict) -> dict:
    return {t["tab_id"]: t for t in doc["tabs"] if isinstance(t, dict) and isinstance(t.get("tab_id"), str)
            and t["tab_id"] == "A"}


@pytest.mark.asyncio
async def test_a_bad_stored_record_survives_snapshot_writes_and_they_do_not_raise(store: JobStore) -> None:
    await _plant_bad(store)
    await store.save_draft_dag_snapshot(T, "bottom-up", {"schema_version": 2, "active_tab_id": "A",
                                                         "tabs": [_tab("A", title="v2")]})
    assert await _bad_left(store) == BAD
    await store.save_draft_dag_snapshot(T, "bottom-up", {"panel": "bottom-up", "steps": [], "edges": []})
    assert await _bad_left(store) == BAD
    assert await store.get_draft_dag_snapshot(T, "bottom-up") is not None
    await store.update_graph_tab(T, "bottom-up", "A", {"title": "x"})
    assert await _bad_left(store) == BAD


@pytest.mark.asyncio
async def test_snapshot_v1_never_writes_into_a_users_tab(store: JobStore) -> None:
    await store.save_graph_doc(T, _doc(_tab("A"), _tab("B")))
    steps = [{"step_id": "z", "tool": "msconvert", "params": {}}]
    for _ in range(2):
        await store.save_draft_dag_snapshot(
            T, "bottom-up", {"panel": "bottom-up", "steps": steps, "edges": [], "selection": [], "source": "user"})
    doc = await store.get_graph_doc(T)
    by = _by(doc)
    assert by["A"]["steps"] != steps and by["B"]["steps"] != steps
    drafts = [t for t in doc["tabs"] if t.get("origin") == "v1-draft"]
    assert len(drafts) == 1 and drafts[0]["steps"] == steps and drafts[0]["panel"] == "bottom-up"
    assert doc["panel_active"]["bottom-up"] == "A"          # the user's active tab is not switched


@pytest.mark.asyncio
async def test_a_write_never_leaves_a_pointer_on_a_closed_or_missing_tab(store: JobStore) -> None:
    await store.save_graph_doc(T, _doc(_tab("A"), _tab("B", closed_at=CLOSED)))
    stale = _doc(_tab("A"), _tab("B"))                          # an old client: B is active, B open
    stale["active_tab_id"] = "B"
    stale["panel_active"]["bottom-up"] = "B"
    await store.save_graph_doc(T, stale)                        # unversioned: B stays closed
    doc = await store.get_graph_doc(T)
    assert _by(doc)["B"].get("closed_at") == CLOSED
    assert doc["active_tab_id"] == "A" and doc["panel_active"]["bottom-up"] == "A"
    missing = _doc(_tab("A"))
    missing["active_tab_id"] = "ghost"
    missing["panel_active"]["bottom-up"] = "ghost"
    _d, version = await store.get_graph_doc_with_version(T)
    await store.save_graph_doc(T, missing, base_version=version)   # a versioned write is normalised too
    doc = await store.get_graph_doc(T)
    assert doc["active_tab_id"] == "A" and doc["panel_active"]["bottom-up"] == "A"
    only_closed = _doc(_tab("A", closed_at=CLOSED))
    only_closed["active_tab_id"] = "A"
    only_closed["panel_active"]["bottom-up"] = "A"
    _d, version = await store.get_graph_doc_with_version(T)
    await store.save_graph_doc(T, only_closed, base_version=version)
    doc = await store.get_graph_doc(T)
    assert doc["active_tab_id"] is None and doc["panel_active"]["bottom-up"] is None
