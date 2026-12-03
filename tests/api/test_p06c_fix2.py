"""P0-6c fix2: tab validation at the three write entries, closed-tab content kept by
unversioned writes, submit refused on a closed tab, /dag-tab-status on a closed tab."""
from __future__ import annotations

from fastapi.testclient import TestClient

CLOSED = "2026-10-03T08:00:00+00:00"


def _tab(tab_id: str, **extra) -> dict:
    return {"tab_id": tab_id, "title": tab_id, "origin": "user",
            "steps": [{"step_id": "a", "tool": "msconvert"}], "edges": [],
            "positions": {}, "runs": [], "selection": [], **extra}


def _v2(*tabs: dict) -> dict:
    return {"schema_version": 2, "active_tab_id": tabs[0]["tab_id"], "tabs": list(tabs), "source": "user"}


def _doc(*tabs: dict) -> dict:
    return {"schema_version": 3, "active_tab_id": tabs[0]["tab_id"],
            "panel_active": {"top-down": None, "bottom-up": tabs[0]["tab_id"]},
            "tabs": [{**t, "panel": "bottom-up"} for t in tabs], "updated_at": "2026-10-03T00:00:00Z"}


def _post_v2(c: TestClient, tid: str, snap: dict):
    return c.post("/dag-snapshots/v2", json={"thread_id": tid, "panel": "bottom-up", "snapshot": snap})


def _get(c: TestClient, tid: str) -> dict:
    return c.get(f"/graph-docs?thread_id={tid}").json()


def test_v2_entry_rejects_a_tab_it_cannot_identify(api_client: TestClient) -> None:
    assert _post_v2(api_client, "t-v2ok", _v2(_tab("A"))).status_code == 200
    for bad in ({**_tab("x"), "tab_id": None}, {"title": "no id"}, _tab("B", closed_at=7), "junk"):
        r = _post_v2(api_client, "t-v2ok", _v2(_tab("A"), bad))
        assert r.status_code == 400 and r.json()["code"] == "INVALID_TAB", (bad, r.text)
    r = _post_v2(api_client, "t-v2ok", _v2(_tab("A"), _tab("A")))               # duplicate id
    assert r.status_code == 400 and r.json()["code"] == "INVALID_TAB"
    assert [t["tab_id"] for t in _get(api_client, "t-v2ok")["doc"]["tabs"]] == ["A"]


def test_put_entry_rejects_a_bad_tab_with_the_same_code(api_client: TestClient) -> None:
    bad = _doc(_tab("A"), {"title": "no id"})
    r = api_client.put("/graph-docs", json={"thread_id": "t-putbad", "doc": bad, "base_version": 0})
    assert r.status_code == 400 and r.json()["code"] == "INVALID_TAB"
    assert "detail" in r.json()


def test_a_legacy_bad_record_in_the_database_does_not_block_writes(api_client: TestClient) -> None:
    """An unidentifiable record already stored (from before the entry check) is let through
    by a versioned write that carries it back, and the document still validates for new tabs."""
    import json

    from topdown_agent.api.deps import get_job_store

    legacy = {"title": "no id", "panel": "bottom-up", "steps": [1]}

    async def plant() -> None:
        s = get_job_store()
        await s.save_graph_doc("t-legacy", _doc(_tab("A")))
        stored = _doc(_tab("A"))
        stored["tabs"].append(legacy)
        async with s.transaction() as db:
            await db.execute("UPDATE graph_docs SET doc_json = ? WHERE thread_id = 't-legacy'", (json.dumps(stored),))
    api_client.portal.call(plant)

    got = _get(api_client, "t-legacy")
    doc = got["doc"]
    doc["tabs"].append({**_tab("N"), "panel": "bottom-up"})
    r = api_client.put("/graph-docs", json={"thread_id": "t-legacy", "doc": doc, "base_version": got["version"]})
    assert r.status_code == 200, r.text
    assert legacy in _get(api_client, "t-legacy")["doc"]["tabs"]
    again = _get(api_client, "t-legacy")
    again["doc"]["tabs"].append({"title": "another bad one"})                     # a NEW bad one is refused
    r = api_client.put(
        "/graph-docs",
        json={"thread_id": "t-legacy", "doc": again["doc"], "base_version": again["version"]},
    )
    assert r.status_code == 400 and r.json()["code"] == "INVALID_TAB"


def test_unversioned_writes_leave_a_closed_tab_whole(api_client: TestClient) -> None:
    closed = _tab("B", closed_at=CLOSED, title="kept", steps=[{"step_id": "s1", "tool": "msconvert"},
                                                              {"step_id": "s2", "tool": "msconvert"}])
    r0 = api_client.put(
        "/graph-docs",
        json={"thread_id": "t-cl", "doc": _doc(_tab("A"), closed), "base_version": 0},
    )
    assert r0.status_code == 200
    stale = _tab("B", title="stale", steps=[{"step_id": "s1", "tool": "msconvert"}])
    assert api_client.put("/graph-docs", json={"thread_id": "t-cl", "doc": _doc(_tab("A"), stale)}).status_code == 428
    by = {t["tab_id"]: t for t in _get(api_client, "t-cl")["doc"]["tabs"]}
    assert by["B"]["title"] == "kept" and len(by["B"]["steps"]) == 2 and by["B"]["closed_at"] == CLOSED
    assert _post_v2(api_client, "t-cl", _v2(_tab("A"), stale)).status_code == 200
    by = {t["tab_id"]: t for t in _get(api_client, "t-cl")["doc"]["tabs"]}
    assert by["B"]["title"] == "kept" and len(by["B"]["steps"]) == 2 and by["B"]["closed_at"] == CLOSED
    got = _get(api_client, "t-cl")                                                 # a versioned write may change it
    for t in got["doc"]["tabs"]:
        if t["tab_id"] == "B":
            t["title"] = "edited"
    r1 = api_client.put(
        "/graph-docs",
        json={"thread_id": "t-cl", "doc": got["doc"], "base_version": got["version"]},
    )
    assert r1.status_code == 200
    assert {t["tab_id"]: t for t in _get(api_client, "t-cl")["doc"]["tabs"]}["B"]["title"] == "edited"


def test_submit_on_a_closed_tab_is_409(api_client: TestClient) -> None:
    api_client.put(
        "/graph-docs",
        json={"thread_id": "t-sub", "doc": _doc(_tab("A"), _tab("B", closed_at=CLOSED)), "base_version": 0},
    )
    r = api_client.post("/dag/submit", json={
        "thread_id": "t-sub", "panel": "bottom-up", "tab_id": "B",
        "steps": [{"step_id": "a", "tool": "msconvert"}], "edges": []})
    assert r.status_code == 409 and r.json()["error_code"] == "TAB_CLOSED", r.text


def test_dag_tab_status_on_a_closed_tab_is_200_and_empty(api_client: TestClient) -> None:
    api_client.put(
        "/graph-docs",
        json={"thread_id": "t-st", "doc": _doc(_tab("A"), _tab("B", closed_at=CLOSED)), "base_version": 0},
    )
    for extra in ({}, {"job_group_id": "g1"}):
        r = api_client.get("/dag-tab-status", params={"thread_id": "t-st", "tab_id": "B", "panel": "bottom-up", **extra})
        assert r.status_code == 200, r.text
        assert r.json()["steps"] == {}


def _plant(api_client: TestClient, tid: str, legacy: dict) -> None:
    import json

    from topdown_agent.api.deps import get_job_store

    async def go() -> None:
        s = get_job_store()
        await s.save_graph_doc(tid, _doc(_tab("A")))
        stored = _doc(_tab("A"))
        stored["tabs"].append(legacy)
        async with s.transaction() as db:
            await db.execute("UPDATE graph_docs SET doc_json = ? WHERE thread_id = ?", (json.dumps(stored), tid))
    api_client.portal.call(go)


def test_a_legacy_bad_record_admits_one_copy_not_two(api_client: TestClient) -> None:
    legacy = {"title": "no id", "panel": "bottom-up", "steps": [1]}
    _plant(api_client, "t-copy", legacy)
    got = _get(api_client, "t-copy")
    got["doc"]["tabs"].append(dict(legacy))                         # a second copy
    r = api_client.put("/graph-docs", json={"thread_id": "t-copy", "doc": got["doc"], "base_version": got["version"]})
    assert r.status_code == 400 and r.json()["code"] == "INVALID_TAB", r.text
    got = _get(api_client, "t-copy")                                # one copy echoed back, unversioned: no growth
    assert api_client.put("/graph-docs", json={"thread_id": "t-copy", "doc": got["doc"]}).status_code == 428
    for _ in range(3):
        got = _get(api_client, "t-copy")
        r = api_client.put(
            "/graph-docs",
            json={"thread_id": "t-copy", "doc": got["doc"], "base_version": got["version"]},
        )
        assert r.status_code == 200, r.text
    assert _get(api_client, "t-copy")["doc"]["tabs"].count(legacy) == 1


def test_a_legacy_bad_record_does_not_admit_a_different_type(api_client: TestClient) -> None:
    _plant(api_client, "t-type", {"title": "no id", "panel": "bottom-up", "steps": [1]})
    got = _get(api_client, "t-type")
    got["doc"]["tabs"] = [t if "tab_id" in t else {**t, "steps": [True]} for t in got["doc"]["tabs"]]   # 1 -> true
    r = api_client.put("/graph-docs", json={"thread_id": "t-type", "doc": got["doc"], "base_version": got["version"]})
    assert r.status_code == 400 and r.json()["code"] == "INVALID_TAB", r.text
