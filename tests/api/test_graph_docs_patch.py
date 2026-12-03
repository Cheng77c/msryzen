"""PATCH /graph-docs (P5-W1, design 2.2): HTTP mapping of the op x premise table, the write-time
actions of PUT that a patch must keep, the deprecated entrances' counters, and the thread gate."""
from __future__ import annotations

import copy
import logging

import pytest
from fastapi.testclient import TestClient

T = "t-ph"


def _tab(tab_id: str = "A", panel: str = "top-down", **kw) -> dict:
    return {"tab_id": tab_id, "panel": panel, "title": "T", "steps": [], "edges": [], "positions": {},
            "raw_paths": [], "runs": [], "selection": [], **kw}


def _doc(*tabs: dict) -> dict:
    return {"schema_version": 3, "active_tab_id": None, "panel_active": {"top-down": None, "bottom-up": None},
            "tabs": list(tabs), "updated_at": "2026-10-01T00:00:00Z"}


def _seed(c: TestClient, *tabs: dict, thread: str = T) -> None:
    r = c.put("/graph-docs", json={"thread_id": thread, "doc": _doc(*tabs or (_tab(),)), "base_version": 0})
    assert r.status_code == 200, r.text


def _sf(op_id: str, fields: dict, base_rev: int = 1, tab_id: str = "A", **kw) -> dict:
    return {"op": "set_fields", "op_id": op_id, "panel": "top-down", "tab_id": tab_id,
            "base_rev": base_rev, "fields": fields, **kw}


def _patch(c: TestClient, *ops: dict, thread: str = T):
    return c.patch("/graph-docs", json={"thread_id": thread, "ops": list(ops)})


def test_set_fields_200_carries_version_applied_and_doc(api_client):
    _seed(api_client)
    r = _patch(api_client, _sf("o1", {"title": "new"}))
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["ok"] is True and b["applied"] == [0] and b["conflicts"] == []
    assert b["version"] == 2 and b["doc"]["tabs"][0]["title"] == "new" and b["doc"]["tabs"][0]["rev"] == 2
    assert r.headers["ETag"] == '"2"'


def test_group_changed_is_409_with_current_doc_and_tab(api_client):
    _seed(api_client)
    assert _patch(api_client, _sf("o1", {"title": "first"})).status_code == 200
    r = _patch(api_client, _sf("o2", {"title": "second"}))
    assert r.status_code == 409
    b = r.json()
    assert b["ok"] is False and b["conflicts"][0]["reason"] == "group_changed" and b["conflicts"][0]["op"] == 0
    assert b["conflicts"][0]["current_tab"]["title"] == "first" and b["doc"]["tabs"][0]["title"] == "first"


def test_disjoint_groups_do_not_conflict_over_http(api_client):
    _seed(api_client)
    assert _patch(api_client, _sf("o1", {"title": "meta"})).status_code == 200
    assert _patch(api_client, _sf("o2", {"raw_paths": ["/a"]})).status_code == 200


def test_replay_over_http_is_200_not_409(api_client):
    _seed(api_client)
    op = _sf("o1", {"steps": [{"step_id": "a", "tool": "x"}]})
    assert _patch(api_client, op).status_code == 200                # the response is lost
    assert _patch(api_client, _sf("o2", {"steps": []}, 2)).status_code == 200
    r = _patch(api_client, copy.deepcopy(op))
    assert r.status_code == 200 and r.json()["applied"] == [0] and r.json()["replayed"] == [0]


def test_missing_tab_is_404_with_a_code(api_client):
    _seed(api_client)
    r = _patch(api_client, _sf("o1", {"title": "x"}, tab_id="nope"))
    assert r.status_code == 404 and r.json()["code"] == "TAB_MISSING"


def test_server_managed_field_is_400(api_client):
    _seed(api_client)
    r = _patch(api_client, _sf("o1", {"runs": [1]}))
    assert r.status_code == 400 and r.json()["code"] == "INVALID_GRAPH_DOC"


def test_malformed_request_is_400(api_client):
    _seed(api_client)
    assert api_client.patch("/graph-docs", json={"thread_id": T, "ops": [{"op": "nope", "op_id": "x"}]}).status_code == 400
    assert api_client.patch("/graph-docs", json={"thread_id": T, "ops": [{"op": "close", "panel": "top-down", "tab_id": "A"}]}).status_code == 400  # no op_id


def test_samples_ref_invalid_is_400_not_409(api_client):
    _seed(api_client)
    r = _patch(api_client, _sf("o1", {"samples": {"manifest_id": "ghost", "version": 1, "excluded": []}}))
    assert r.status_code == 400 and r.json()["code"] == "SAMPLES_REF_INVALID"
    assert api_client.get(f"/graph-docs?thread_id={T}").json()["doc"]["tabs"][0]["rev"] == 1


def test_patch_labels_changed_step_params_user_like_put_does(api_client):
    _seed(api_client, _tab(steps=[{"step_id": "s", "tool": "x", "params": {"k": 0}}]))
    r = _patch(api_client, _sf("o1", {"steps": [{"step_id": "s", "tool": "x", "params": {"k": 5}}]}))
    assert r.status_code == 200, r.text
    assert r.json()["doc"]["tabs"][0]["steps"][0]["param_by"]["k"] == "user"


def test_patch_honours_edited_keys_of_the_op(api_client):
    _seed(api_client, _tab(steps=[{"step_id": "s", "tool": "x", "params": {"k": 5}}]))
    r = _patch(api_client, _sf("o1", {"steps": [{"step_id": "s", "tool": "x", "params": {"k": 5}}]},
                               edited_keys={"A": {"s": ["k"]}}))
    assert r.status_code == 200 and r.json()["doc"]["tabs"][0]["steps"][0]["param_by"]["k"] == "user"


def test_close_reopen_create_exclude_over_http(api_client):
    _seed(api_client)
    ops = [
        {"op": "create_tab", "op_id": "c1", "panel": "bottom-up", "tab": _tab("N", "bottom-up")},
        {"op": "close", "op_id": "c2", "panel": "top-down", "tab_id": "A"},
    ]
    r = _patch(api_client, *ops)
    assert r.status_code == 200 and r.json()["applied"] == [0, 1]
    tabs = {t["tab_id"]: t for t in r.json()["doc"]["tabs"]}
    assert tabs["A"].get("closed_at") and "closed_at" not in tabs["N"]
    r = _patch(api_client, {"op": "reopen", "op_id": "c3", "panel": "top-down", "tab_id": "A"})
    assert r.status_code == 200 and "closed_at" not in r.json()["doc"]["tabs"][0]
    r = _patch(api_client, {"op": "exclude", "op_id": "c4", "panel": "top-down", "tab_id": "A",
                            "samples": ["s"], "run": {"manifest_id": "m", "version": 1}})
    assert r.status_code == 409 and r.json()["conflicts"][0]["reason"] == "run_changed"


# ── deprecated entrances: counted, logged, and still working (Q6) ──────────────────────────────

def test_legacy_entrances_are_counted_and_logged(api_client, caplog):
    from topdown_agent.runtime import graph_doc
    graph_doc.LEGACY_WRITES.clear()
    caplog.set_level(logging.WARNING)
    r = api_client.put("/graph-docs", json={"thread_id": "t-l1", "doc": _doc(_tab())})                     # no version
    assert r.status_code == 428
    r = api_client.post("/dag-snapshots", json={"thread_id": "t-l1", "panel": "top-down", "steps": [], "edges": [],
                                                "selection": [], "source": "user"})
    assert r.status_code == 200
    snap = {"schema_version": 2, "active_tab_id": "B", "tabs": [{k: v for k, v in _tab("B").items() if k != "panel"}]}
    assert api_client.post("/dag-snapshots/v2", json={"thread_id": "t-l1", "panel": "top-down", "snapshot": snap}).status_code == 200
    assert api_client.delete("/dag-snapshots?thread_id=t-l1&panel=bottom-up").status_code == 200
    assert dict(graph_doc.LEGACY_WRITES) == {"dag_snapshots_v1": 1,
                                             "dag_snapshots_v2": 1, "dag_snapshots_delete": 1}
    assert sum("deprecated" in m.lower() for m in caplog.messages) >= 3


def test_versioned_put_and_patch_are_not_counted(api_client):
    from topdown_agent.runtime import graph_doc
    graph_doc.LEGACY_WRITES.clear()
    _seed(api_client)
    _patch(api_client, _sf("o1", {"title": "x"}))
    assert dict(graph_doc.LEGACY_WRITES) == {}


def test_legacy_put_still_advances_tab_rev_so_patch_writers_can_see_it(api_client):
    _seed(api_client)
    got = api_client.get(f"/graph-docs?thread_id={T}").json()
    doc = got["doc"]
    doc["tabs"][0]["steps"] = [{"step_id": "z", "tool": "x"}]
    assert api_client.put("/graph-docs", json={"thread_id": T, "doc": doc}).status_code == 428
    r_put = api_client.put(
        "/graph-docs",
        json={"thread_id": T, "doc": doc, "base_version": got["version"]},
    )
    assert r_put.status_code == 200
    r = _patch(api_client, _sf("o1", {"steps": []}, 1))
    assert r.status_code == 409 and r.json()["conflicts"][0]["reason"] == "group_changed"


# ── round 1 fixes (OPUS-1): B1 / B2 / N1 / N2 ────────────────────────────────────────────────────

BAD_REF = {"manifest_id": "no-such-manifest", "version": 7, "excluded": []}


def _create(op_id: str, tab_id: str = "M", **kw) -> dict:
    return {"op": "create_tab", "op_id": op_id, "panel": "top-down", "tab": _tab(tab_id, **kw)}


def test_b1_new_tab_with_bad_samples_set_in_the_same_request_is_400_and_not_stored(api_client):
    _seed(api_client)
    r = _patch(api_client, _create("c1"), _sf("s1", {"samples": copy.deepcopy(BAD_REF)}, base_rev=0, tab_id="M"))
    assert r.status_code == 400 and r.json()["code"] == "SAMPLES_REF_INVALID", r.text
    doc = api_client.get(f"/graph-docs?thread_id={T}").json()["doc"]
    assert [t["tab_id"] for t in doc["tabs"]] == ["A"]               # nothing landed, not even the tab


def test_b1_order_in_the_request_does_not_matter(api_client):
    _seed(api_client)
    r = _patch(api_client, _sf("s1", {"samples": copy.deepcopy(BAD_REF)}, base_rev=0, tab_id="M"), _create("c1"))
    assert r.status_code == 400 and r.json()["code"] == "SAMPLES_REF_INVALID", r.text


def test_b1_new_tab_with_steps_set_in_the_same_request_gets_user_labels(api_client):
    _seed(api_client)
    r = _patch(api_client, _create("c1"),
               _sf("s1", {"steps": [{"step_id": "s", "tool": "x", "params": {"k": 5}}]}, base_rev=0, tab_id="M"))
    assert r.status_code == 200, r.text
    m = next(t for t in r.json()["doc"]["tabs"] if t["tab_id"] == "M")
    assert m["steps"][0]["params"] == {"k": 5} and m["rev"] == 1


def test_b2_same_op_id_with_other_content_is_400_and_writes_nothing(api_client):
    _seed(api_client)
    assert _patch(api_client, _sf("o1", {"title": "first"})).status_code == 200
    r = _patch(api_client, _sf("o1", {"title": "DIFFERENT"}, base_rev=2))
    assert r.status_code == 400 and r.json()["code"] == "OP_ID_CONFLICT", r.text
    assert api_client.get(f"/graph-docs?thread_id={T}").json()["doc"]["tabs"][0]["title"] == "first"


def test_b2_same_op_id_same_content_is_still_a_replay(api_client):
    _seed(api_client)
    op = _sf("o1", {"title": "first"})
    assert _patch(api_client, op).status_code == 200
    r = _patch(api_client, copy.deepcopy(op))
    assert r.status_code == 200 and r.json()["replayed"] == [0]


def test_b2_replay_of_a_steps_op_is_a_replay_even_though_labels_were_added_on_the_first_write(api_client):
    _seed(api_client, _tab(steps=[{"step_id": "s", "tool": "x", "params": {"k": 0}}]))
    op = _sf("o1", {"steps": [{"step_id": "s", "tool": "x", "params": {"k": 5}}]})
    assert _patch(api_client, copy.deepcopy(op)).status_code == 200
    r = _patch(api_client, copy.deepcopy(op))
    assert r.status_code == 200 and r.json()["replayed"] == [0], r.text


def test_b2_duplicate_op_id_inside_one_request_is_400_and_writes_nothing(api_client):
    _seed(api_client)
    r = _patch(api_client, _sf("d1", {"title": "first"}), _sf("d1", {"positions": {"a": {"x": 1, "y": 2}}}))
    assert r.status_code == 400 and r.json()["code"] == "OP_ID_CONFLICT", r.text
    t = api_client.get(f"/graph-docs?thread_id={T}").json()["doc"]["tabs"][0]
    assert t["title"] == "T" and t["rev"] == 1


def test_n1_base_rev_ahead_of_the_tab_is_409(api_client):
    _seed(api_client)
    r = _patch(api_client, _sf("o1", {"title": "x"}, base_rev=4))
    assert r.status_code == 409 and r.json()["conflicts"][0]["reason"] == "group_changed"
    assert api_client.get(f"/graph-docs?thread_id={T}").json()["doc"]["tabs"][0]["title"] == "T"


def test_n1_tab_deleted_and_made_again_refuses_the_old_writer_even_at_the_same_rev(api_client):
    _seed(api_client)
    old = api_client.get(f"/graph-docs?thread_id={T}").json()["doc"]["tabs"][0]
    assert api_client.delete(f"/dag-snapshots?thread_id={T}&panel=top-down").status_code == 200
    v = api_client.get(f"/graph-docs?thread_id={T}").json()["version"]
    r = api_client.put("/graph-docs", json={"thread_id": T, "doc": _doc(_tab(title="rebuilt")), "base_version": v})
    assert r.status_code == 200, r.text
    new = api_client.get(f"/graph-docs?thread_id={T}").json()["doc"]["tabs"][0]
    assert new["rev"] == old["rev"] and new["epoch"] != old["epoch"]
    r = _patch(api_client, _sf("o1", {"title": "stale writer"}, base_rev=old["rev"], base_epoch=old["epoch"]))
    assert r.status_code == 409 and r.json()["conflicts"][0]["reason"] == "tab_recreated", r.text
    assert api_client.get(f"/graph-docs?thread_id={T}").json()["doc"]["tabs"][0]["title"] == "rebuilt"


# ── round 2 fixes (OPUS-2) ───────────────────────────────────────────────────────────────────────

def _count_patch_calls(monkeypatch, before_first=None) -> list:
    """Wrap ``JobStore.patch_graph_doc``; record the ``checked`` of each call the route makes, and
    run ``before_first`` (a concurrent writer) just before the first one."""
    from topdown_agent.runtime.store import JobStore

    orig = JobStore.patch_graph_doc
    calls: list = []

    async def wrapped(self, thread_id, ops, **kw):
        calls.append(kw.get("checked"))
        if before_first is not None and len(calls) == 1:
            await before_first(self, orig)
        return await orig(self, thread_id, ops, **kw)

    monkeypatch.setattr(JobStore, "patch_graph_doc", wrapped)
    return calls


def test_fix2_503_busy_when_the_precheck_keeps_going_stale_and_nothing_is_written(api_client, monkeypatch):
    from topdown_agent.repos import graph_docs as store_mod

    _seed(api_client)
    v0 = api_client.get(f"/graph-docs?thread_id={T}").json()["version"]
    ticks = iter(range(10_000))
    monkeypatch.setattr(store_mod, "doc_stamps", lambda doc, ops: {"tick": next(ticks)})   # every read differs
    calls = _count_patch_calls(monkeypatch)
    r = _patch(api_client, _sf("o1", {"steps": [{"step_id": "s", "tool": "x"}]}))
    assert r.status_code == 503 and r.json()["code"] == "BUSY", r.text
    assert len(calls) == 5
    after = api_client.get(f"/graph-docs?thread_id={T}").json()
    assert after["version"] == v0 and after["doc"]["tabs"][0]["steps"] == []


def test_fix2_title_write_is_not_retried_when_steps_change_elsewhere(api_client, monkeypatch):
    _seed(api_client)
    steps = [{"step_id": "s", "tool": "x"}]

    async def other_writer(store, orig):
        res = await orig(store, T, [_sf("other", {"steps": steps})])
        assert res["applied"] == [0]

    calls = _count_patch_calls(monkeypatch, other_writer)
    r = _patch(api_client, _sf("o1", {"title": "renamed"}))
    assert r.status_code == 200, r.text
    assert len(calls) == 1, "a title-only op was re-checked and retried"
    t = r.json()["doc"]["tabs"][0]
    assert t["title"] == "renamed" and [s["step_id"] for s in t["steps"]] == ["s"]


def test_fix2_steps_write_is_still_rechecked_when_the_tab_changes_before_the_transaction(api_client, monkeypatch):
    _seed(api_client)

    async def other_writer(store, orig):
        await orig(store, T, [_sf("other", {"raw_paths": ["/a"]})])

    calls = _count_patch_calls(monkeypatch, other_writer)
    r = _patch(api_client, _sf("o1", {"steps": [{"step_id": "s", "tool": "x"}]}))
    assert r.status_code == 200, r.text
    assert len(calls) == 2, "the steps pre-check read a tab that changed; it must be judged again"


# ── P5-W2 review B item 5: a replay is answered from the ledger before any reference check ──────

def test_replay_is_answered_from_the_ledger_even_if_its_sample_reference_has_gone_bad(api_client):
    from tests.api.test_p07_submit_refusals import _thread
    ws = _thread(api_client, T)
    m = api_client.post("/sample-manifests", json={"project": str(ws), "name": "m", "rows": [{"file": "S1.mzML"}],
                                                   "origin": "agent", "thread_id": T}).json()
    ref = {"manifest_id": m["manifest_id"], "version": 1, "excluded": []}
    _seed(api_client)
    op = _sf("o1", {"samples": ref})
    assert _patch(api_client, op).status_code == 200                 # applied; the answer is lost
    assert _patch(api_client, _sf("o2", {"samples": None}, 2)).status_code == 200   # someone moves on
    d = api_client.post(f"/sample-manifests/{m['manifest_id']}/versions/1/discard", json={})
    assert d.status_code == 200, d.text                              # the reference has gone bad since
    r = _patch(api_client, copy.deepcopy(op))                         # the client resends the same bytes
    assert r.status_code == 200 and r.json()["replayed"] == [0], r.text
