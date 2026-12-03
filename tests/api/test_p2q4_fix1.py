"""P2-Q4 fix round 1 through the real entries (blockbuster on, endpoint of a run's record)."""
from __future__ import annotations

import json
import sqlite3

import pytest
import yaml
from fastapi.testclient import TestClient

from topdown_agent.api.deps import get_job_manager
from topdown_agent.runtime.models import NodeFact
from tests.api.test_p07_submit_refusals import _good, _thread
from tests.api.test_p2q4_param_snapshot import _body, _runs_plan


@pytest.fixture
def blockbuster():
    """The event-loop guard `langgraph dev` runs with: a blocking call in a handler raises."""
    queue = pytest.importorskip("langgraph_runtime_inmem.queue")
    bb = queue._enable_blockbuster()
    try:
        yield bb
    finally:
        bb.deactivate()


def _template_steps(tid: str) -> list[dict]:
    from pathlib import Path
    root = Path(__file__).resolve().parents[2] / "templates" / "official"
    return [{"step_id": s["step_id"], "tool": s["tool"], "params": dict(s.get("params") or {}),
             **({"inputs": s["inputs"]} if s.get("inputs") else {})}
            for s in yaml.safe_load((root / f"{tid}.yaml").read_text())["steps"]]


def _fasta(ws):
    """The search step needs a database: a submission without one is refused (DEC-357 R2)."""
    path = ws / "target.fasta"
    path.write_text(">sp|P1|X\nMPEPTIDEK\n")
    return path


# ── 1. no blocking read on the event loop, no silent loss of the record ────────────────────────

def test_a_preflight_with_a_template_keeps_the_parameter_record_under_blockbuster(
        api_client: TestClient, blockbuster) -> None:
    ws = _thread(api_client, "t-fix1-pre")
    steps = _template_steps("topdown-topfd")
    deconv = next(s for s in steps if s["tool"] == "topfd")
    deconv["params"]["max_charge"] = 17                         # a change the diff must show
    body = {"thread_id": "t-fix1-pre", "steps": steps,
            "edges": [{"from": "convert", "to": "deconv"}, {"from": "deconv", "to": "search"}],
            "raw_paths": [str(_good(ws)), str(_fasta(ws))], "template_id": "topdown-topfd"}
    r = api_client.post("/dag/preflight", json=body)
    assert r.status_code == 200, r.text
    out = r.json()
    codes = [w["code"] for w in out["warnings"]]
    assert "PARAM_RECORD_DEGRADED" not in codes, out["warnings"]
    assert any(d["k"] == "max_charge" for d in out["param_diff"][deconv["step_id"]]), out.get("param_diff")


def test_a_browser_write_on_a_template_tab_labels_with_the_templates_under_blockbuster(
        api_client: TestClient, blockbuster) -> None:
    from tests.api.test_graph_docs import _doc

    doc = _doc("t1")
    doc["tabs"][0]["source_template_id"] = "topdown-topfd"
    doc["tabs"][0]["steps"] = _template_steps("topdown-topfd")
    r = api_client.put("/graph-docs", json={"thread_id": "t-fix1-put", "doc": doc, "base_version": 0})
    assert r.status_code == 200, r.text
    steps = api_client.get("/graph-docs", params={"thread_id": "t-fix1-put"}).json()["doc"]["tabs"][0]["steps"]
    with_params = [s for s in steps if s["params"]]
    assert with_params and all(set(s["param_by"].values()) == {"template"} for s in with_params)


# ── 4. the record of a run: reuse, shards, a step that has not run, an old run ─────────────────

def _run_with_node(api_client: TestClient, tid: str, params: dict):
    ws = _thread(api_client, tid)
    sub = api_client.post("/dag/submit", json=_body(tid, [_good(ws)], params))
    assert sub.status_code == 200, sub.text
    group = sub.json().get("job_group_id") or sub.json()["pre_ref"]["job_group_id"]
    import time
    for _ in range(100):
        out = api_client.get(f"/dag/runs/{group}/params").json()
        if out["steps"]["a"]["nodes"]:
            return group, out
        time.sleep(0.1)
    raise AssertionError("the run's node never appeared")


def _insert(api_client: TestClient, job_group: str, node_id: str, label: str, record: dict | None,
            used: dict | None = None, reused_from: str | None = None, params: dict | None = None) -> None:
    store = get_job_manager()._store
    meta: dict = {"workflow_step_id": label}
    if record is not None:
        meta["param_record"] = record
    if used is not None:
        meta["execution"] = {"params_effective": used}
    if reused_from:
        meta["reused_from"] = reused_from
    root = api_client.portal.call(store.list_nodes_by_job_group, job_group)[0].root_id
    node = NodeFact(node_id=node_id, root_id=root, parent_node_id=None, job_group_id=job_group,
                    tool="topfd", params=params or {}, status="COMPLETED", metadata=meta)
    api_client.portal.call(store.insert_node, node)


def _keys(out: dict, step: str = "a") -> dict:
    return {k["k"]: k for k in out["steps"][step]["keys"]}


def test_every_shard_of_a_step_is_reported_and_a_difference_between_them_is_not_hidden(
        api_client: TestClient) -> None:
    group, _ = _run_with_node(api_client, "t-fix1-shard", {"threads": 2})
    _insert(api_client, group, "n-s1", "a[s1]", {"effective": {"threads": 2}, "overrides": []})
    _insert(api_client, group, "n-s2", "a[s2]", {"effective": {"threads": 5}, "overrides": []})
    out = api_client.get(f"/dag/runs/{group}/params").json()
    shards = {n["node_id"]: n for n in out["steps"]["a"]["node_records"]}
    assert shards["n-s1"]["shard"] == "s1" and shards["n-s2"]["shard"] == "s2"
    k = _keys(out)["threads"]
    assert k["consistent"] is False
    assert k["effective_by_node"]["n-s1"] == 2 and k["effective_by_node"]["n-s2"] == 5


def test_a_reused_step_reports_the_record_of_the_node_it_reuses_and_says_so(
        api_client: TestClient) -> None:
    group, _ = _run_with_node(api_client, "t-fix1-reuse", {"threads": 2})
    _insert(api_client, group, "n-orig", "elsewhere", {"effective": {"threads": 7, "max_charge": 30},
                                                      "overrides": []})
    # the alias carries the CURRENT plan's values in its own record; the truth is the origin's
    _insert(api_client, group, "n-alias", "a[r]", {"effective": {"threads": 2}, "overrides": []},
            reused_from="n-orig")
    out = api_client.get(f"/dag/runs/{group}/params").json()
    rec = {n["node_id"]: n for n in out["steps"]["a"]["node_records"]}["n-alias"]
    assert rec["reused"] is True and rec["source_node_id"] == "n-orig"
    assert rec["effective"]["threads"] == 7


def test_a_reused_step_whose_origin_is_gone_does_not_borrow_the_current_plans_values(
        api_client: TestClient) -> None:
    group, _ = _run_with_node(api_client, "t-fix1-gone", {"threads": 2})
    _insert(api_client, group, "n-alias2", "a[r]", {"effective": {"threads": 2}, "overrides": []},
            reused_from="no-such-node")
    out = api_client.get(f"/dag/runs/{group}/params").json()
    rec = {n["node_id"]: n for n in out["steps"]["a"]["node_records"]}["n-alias2"]
    assert rec["reused"] is True and rec["recorded"] is False and rec["effective"] is None


def _edit_plan(tid: str, fn) -> None:
    store = get_job_manager()._store
    con = sqlite3.connect(str(store._db_path))
    try:
        (raw,) = con.execute("SELECT plan_json FROM runs WHERE thread_id = ?", (tid,)).fetchone()
        plan = fn(json.loads(raw))
        con.execute("UPDATE runs SET plan_json = ? WHERE thread_id = ?", (json.dumps(plan), tid))
        con.commit()
    finally:
        con.close()


def test_a_step_that_has_not_run_has_no_effective_value_not_the_planned_one(api_client: TestClient) -> None:
    group, _ = _run_with_node(api_client, "t-fix1-ghost", {"threads": 2})

    def add_ghost(plan: dict) -> dict:
        plan["params"]["steps"]["ghost"] = {**plan["params"]["steps"]["a"]}
        return plan
    _edit_plan("t-fix1-ghost", add_ghost)
    out = api_client.get(f"/dag/runs/{group}/params").json()
    ghost = _keys(out, "ghost")["threads"]
    assert out["steps"]["ghost"]["nodes"] == [] and ghost["effective"] is None
    assert ghost["planned"] == 2


def test_a_run_from_before_the_record_reads_as_not_recorded(api_client: TestClient) -> None:
    group, _ = _run_with_node(api_client, "t-fix1-old", {"threads": 2})
    _edit_plan("t-fix1-old", lambda p: {k: v for k, v in p.items() if k != "params"})
    r = api_client.get(f"/dag/runs/{group}/params")
    assert r.status_code == 200 and r.json()["recorded"] is False and r.json()["steps"] == {}


def test_what_the_tool_changed_while_building_is_the_effective_value_and_says_why(
        api_client: TestClient) -> None:
    """TopPIC turns `no_topfd_feature` on itself: the key is not in the node's parameters, so only
    the defaults-filled record can tell it changed."""
    group, _ = _run_with_node(api_client, "t-fix1-adj", {"threads": 2})
    _insert(api_client, group, "n-tp", "tp", {"effective": {"no_topfd_feature": False}, "overrides": []},
            used={"no_topfd_feature": True, "binary_path": "x"})

    def add_step(plan: dict) -> dict:
        plan["params"]["steps"]["tp"] = {"tool": "toppic", "template": {}, "graph": {}, "planned": {
            "no_topfd_feature": False}, "source": {}, "by": {}, "diff_tg": [], "planned_overrides": []}
        return plan
    _edit_plan("t-fix1-adj", add_step)
    out = api_client.get(f"/dag/runs/{group}/params").json()
    k = _keys(out, "tp")["no_topfd_feature"]
    assert k["effective"] is True and k["reason"] == "TOOL_ADJUSTED" and k["override_by"] == "system"
