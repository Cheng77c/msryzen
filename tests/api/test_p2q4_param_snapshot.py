"""P2-Q4 through the real entries: the preflight's template -> graph difference, the run's record
(plan snapshot and node), the endpoint that reads it back, and the labels a browser write gets.
"""
from __future__ import annotations

import asyncio
import json
import sqlite3

import pytest
from fastapi.testclient import TestClient

from topdown_agent.api.deps import get_job_manager
from topdown_agent.runtime import resource_gate
from tests.api.test_p07_submit_refusals import _good, _thread

TOPFD_TOTAL = resource_gate.GATE.total


def _body(tid: str, raws, params: dict, **extra) -> dict:
    return {"thread_id": tid, "steps": [{"step_id": "a", "tool": "topfd", "params": params}],
            "edges": [], "raw_paths": [str(r) for r in raws], **extra}


def _runs_plan(tid: str) -> dict:
    store = get_job_manager()._store
    path = store._db_path if hasattr(store, "_db_path") else None
    assert path, "the store keeps its path"
    con = sqlite3.connect(str(path))
    try:
        rows = con.execute("SELECT plan_json FROM runs WHERE thread_id = ? ORDER BY submitted_at", (tid,)).fetchall()
    finally:
        con.close()
    assert rows, "no run row"
    return json.loads(rows[-1][0])


def test_a_graph_value_beyond_the_cores_is_a_warning_in_the_preflight_and_a_record_in_the_run(
        api_client: TestClient) -> None:
    tid = "t-q4-cap"
    ws = _thread(api_client, tid)
    raw = _good(ws)
    over = TOPFD_TOTAL + 8
    body = _body(tid, [raw], {"threads": over})
    pre = api_client.post("/dag/preflight", json=body)
    caps = [w for w in pre.json()["warnings"] if w["code"] == "RESOURCE_CAP"]
    assert [w["field"] for w in caps] == ["a.threads"], pre.text
    sub = api_client.post("/dag/submit", json=body)
    assert sub.status_code == 200, sub.text
    plan = _runs_plan(tid)["params"]
    step = plan["steps"]["a"]
    assert step["graph"] == {"threads": over}
    assert step["planned"]["threads"] == TOPFD_TOTAL
    assert [(o["k"], o["from"], o["to"], o["reason"]) for o in step["planned_overrides"]] == [
        ("threads", over, TOPFD_TOTAL, "RESOURCE_CAP")]


def test_the_preflight_and_the_submission_record_the_same_difference(api_client: TestClient) -> None:
    tid = "t-q4-diff"
    ws = _thread(api_client, tid)
    body = _body(tid, [_good(ws)], {"threads": 2})
    body["overrides"] = {"a": {"threads": 3}}
    pre = api_client.post("/dag/preflight", json=body).json()
    assert api_client.post("/dag/submit", json=body).status_code == 200
    plan = _runs_plan(tid)["params"]["steps"]["a"]
    assert plan["diff_tg"] and pre["param_diff"]["a"] == plan["diff_tg"]
    d = plan["diff_tg"][0]
    assert (d["k"], d["template"], d["graph"], d["by"]) == ("threads", None, 3, "user")


def test_the_node_of_a_run_keeps_the_effective_values_and_the_endpoint_reads_them(
        api_client: TestClient) -> None:
    tid = "t-q4-node"
    ws = _thread(api_client, tid)
    over = TOPFD_TOTAL + 8
    sub = api_client.post("/dag/submit", json=_body(tid, [_good(ws)], {"threads": over}))
    assert sub.status_code == 200, sub.text
    group = sub.json()["job_group_id"] if "job_group_id" in sub.json() else sub.json()["pre_ref"]["job_group_id"]
    out = None
    for _ in range(100):
        out = api_client.get(f"/dag/runs/{group}/params").json()
        if out["steps"]["a"]["nodes"]:
            break
        asyncio.run(asyncio.sleep(0.1))
    keys = {k["k"]: k for k in out["steps"]["a"]["keys"]}
    k = keys["threads"]
    assert (k["template"], k["graph"], k["effective"], k["by"], k["reason"], k["override_by"]) == (
        None, over, TOPFD_TOTAL, "user", "RESOURCE_CAP", "system")
    assert out["recorded"] is True and out["tags_inferred"] is True    # inline steps carry no labels


def test_a_run_nobody_recorded_is_a_404_not_a_guess(api_client: TestClient) -> None:
    r = api_client.get("/dag/runs/no-such-run/params")
    assert r.status_code == 404 and r.json()["detail"] == "run no-such-run not found"   # not a missing route


def test_a_browser_write_labels_what_it_changed_user(api_client: TestClient) -> None:
    from tests.api.test_graph_docs import _doc

    tid = "t-q4-put"
    doc = _doc("t1")
    doc["tabs"][0]["steps"] = [{"step_id": "s", "tool": "topfd", "params": {"threads": 2}}]
    r = api_client.put("/graph-docs", json={"thread_id": tid, "doc": doc, "base_version": 0})
    assert r.status_code == 200, r.text
    step = api_client.get("/graph-docs", params={"thread_id": tid}).json()["doc"]["tabs"][0]["steps"][0]
    assert step["param_by"] == {"threads": "user"}
    # the agent's label survives a write that does not touch the value; the client's own is ignored
    step["param_by"] = {"threads": "template"}
    stored = api_client.get("/graph-docs", params={"thread_id": tid}).json()
    doc2 = stored["doc"]
    doc2["tabs"][0]["steps"][0]["params"]["extra"] = 1
    r = api_client.put("/graph-docs", json={"thread_id": tid, "doc": doc2, "base_version": stored["version"]})
    assert r.status_code == 200, r.text
    step = api_client.get("/graph-docs", params={"thread_id": tid}).json()["doc"]["tabs"][0]["steps"][0]
    assert step["param_by"] == {"threads": "user", "extra": "user"}
