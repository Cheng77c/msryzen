"""``run_summary`` of GET /dag-tab-status and the per-run counts of GET /dag-tab-runs
(design tab-session-naming-a §2.4). Five situations, the reason cut, step order, label."""
from __future__ import annotations

import pytest

from topdown_agent.runtime.models import NodeFact
from topdown_agent.service import run_summary as rs
from tests.api.test_dag_tab_status_matrix import status  # noqa: F401
from tests.helpers.state import seed_thread, record_tab_run

STEPS = [{"step_id": "conv", "tool": "msconvert", "params": {"x": 1}, "title": "Convert"},
         {"step_id": "search", "tool": "xtandem", "params": {}, "title": "X!Tandem"},
         {"step_id": "perc", "tool": "percolator", "params": {}}]
EDGES = [{"from": "conv", "to": "search"}, {"from": "search", "to": "perc"}]


def _tab(steps=STEPS):
    return {"tabs": [{"tab_id": "tab", "panel": "bottom-up", "steps": steps, "edges": EDGES}]}


def _node(step, state, code=None, msg=None, at="2026-01-01"):
    return NodeFact(node_id=f"n-{step}", root_id="r", parent_node_id=None, job_group_id="g",
                    tool="demo", status=state, submitted_at=at, error_code=code, error_message=msg,
                    metadata={"workflow_step_id": step, "tab_id": "tab"})


def _seed(store, nodes, run_state, *, plan_steps=STEPS, tab_steps=STEPS, finished="2026-01-01T01:00:00Z"):
    store.get_graph_doc.return_value = _tab(tab_steps)
    store.list_latest_nodes_by_tab.return_value = nodes
    row = {"run_id": "r1", "job_group_id": "g", "state": run_state, "rev": 1,
           "thread_id": "t", "tab_id": "tab", "panel": "bottom-up"}
    hist = {"run_id": "r1", "job_group_id": "g", "thread_id": "t", "tab_id": "tab",
            "panel": "bottom-up", "finished_at": finished, "submitted_at": "2026-01-01"}
    store.latest_run_for_tab.return_value = row
    store.get_run.return_value = row
    store.get_tab_run_by_group.return_value = hist
    store.list_tab_runs.return_value = [{**hist, "run_id": "r2"}, hist]
    store.get_run_plan.return_value = {"steps": plan_steps, "edges": EDGES} if plan_steps else {}


@pytest.mark.asyncio
async def test_completed_and_unmodified(status):
    store, _, _, read = status
    _seed(store, [_node(s["step_id"], "COMPLETED") for s in STEPS], "COMPLETED")
    s = (await read())["run_summary"]
    assert s == {"run_index": 1, "run_count": 2, "status": "completed",
                 "finished_at": "2026-01-01T01:00:00Z", "steps_total": 3, "steps_completed": 3,
                 "steps_failed": 0, "first_failure": None, "modified_since_run": False}


@pytest.mark.asyncio
async def test_modified_since_run(status):
    store, _, _, read = status
    edited = [{**STEPS[0], "params": {"x": 2}}, *STEPS[1:]]
    _seed(store, [_node(s["step_id"], "COMPLETED") for s in STEPS], "COMPLETED", tab_steps=edited)
    assert (await read())["run_summary"]["modified_since_run"] is True


@pytest.mark.asyncio
async def test_modified_is_null_without_a_frozen_plan(status):
    store, _, _, read = status
    _seed(store, [_node("conv", "COMPLETED")], "COMPLETED", plan_steps=None)
    assert (await read())["run_summary"]["modified_since_run"] is None


@pytest.mark.asyncio
async def test_failed_first_failure_in_step_order_with_counts(status):
    store, _, _, read = status
    # nodes arrive out of order and perc fails too; search is first in the DAG (not first alphabetically)
    _seed(store, [_node("perc", "FAILED", "NON_ZERO_EXIT", "late"),
                  _node("search", "FAILED", "NON_ZERO_EXIT", "\nFatal error: unsupported CODEC\nmore"),
                  _node("conv", "COMPLETED")], "FAILED")
    s = (await read())["run_summary"]
    assert s["status"] == "failed" and s["steps_completed"] == 1 and s["steps_failed"] == 2
    assert s["first_failure"] == {"step_id": "search", "label": "X!Tandem", "error_code": "NON_ZERO_EXIT",
                                  "reason": "Fatal error: unsupported CODEC"}


@pytest.mark.asyncio
async def test_failed_step_without_title_is_named_by_its_tool(status):
    store, _, _, read = status
    _seed(store, [_node("perc", "FAILED", "OUTPUT_VALIDATION_FAILED", None)], "FAILED")
    ff = (await read())["run_summary"]["first_failure"]
    assert ff["label"] == "percolator" and ff["reason"] is None


@pytest.mark.asyncio
async def test_running(status):
    store, _, _, read = status
    _seed(store, [_node("conv", "COMPLETED"), _node("search", "RUNNING")], "RUNNING", finished=None)
    s = (await read())["run_summary"]
    assert (s["status"], s["steps_completed"], s["steps_total"], s["finished_at"]) == ("running", 1, 3, None)


@pytest.fixture(name="tab_status")
def _tab_status_alias(request: pytest.FixtureRequest):
    return request.getfixturevalue("status")


@pytest.mark.asyncio
async def test_interrupted(tab_status):
    store, _, _, read = tab_status
    _seed(store, [_node("conv", "COMPLETED"), _node("search", "FAILED", "LOST", "lost on restart")],
          "INTERRUPTED", finished=None)
    s = (await read())["run_summary"]
    assert (s["status"], s["steps_completed"], s["steps_failed"]) == ("interrupted", 1, 1)


def test_interrupted_summary():
    assert rs.status_of("interrupted") == "interrupted"
    assert rs.status_of("detached") is None
    summary = rs.summarize(
        body={
            "tab_state": "interrupted",
            "steps": {
                "conv": {"state": "completed"},
                "search": {"state": "failed", "status": "FAILED", "error_code": "LOST"},
            },
        },
        run_row={"finished_at": None},
        run_index=1,
        run_count=1,
        order=["conv", "search"],
        label_of=lambda s: s,
        run_steps=STEPS[:2],
        tab_steps=STEPS[:2],
    )
    assert summary is not None
    assert (summary["status"], summary["steps_completed"], summary["steps_failed"]) == ("interrupted", 1, 1)


@pytest.mark.asyncio
async def test_never_run_tab_is_not_run(status):
    store, _, _, read = status
    store.get_graph_doc.return_value = _tab()
    s = (await read())["run_summary"]
    assert s == {"run_index": 0, "run_count": 0, "status": "not_run", "finished_at": None,
                 "steps_total": 3, "steps_completed": 0, "steps_failed": 0,
                 "first_failure": None, "modified_since_run": None}


@pytest.mark.asyncio
async def test_closed_tab_has_no_summary(status):
    store, _, _, read = status
    store.get_graph_doc.return_value = {"tabs": [{"tab_id": "tab", "panel": "bottom-up", "closed_at": "x"}]}
    assert (await read())["run_summary"] is None


@pytest.mark.asyncio
async def test_a_failing_summary_never_takes_the_status_away(status, monkeypatch):
    store, _, _, read = status
    async def boom(**kw):
        if kw.get("limit") == 1000:     # only the summary's own read
            raise RuntimeError("db gone")
        return []
    store.list_tab_runs.side_effect = boom
    body = await read()
    assert body["run_summary"] is None and "steps" in body


@pytest.mark.parametrize("message,expected", [
    (None, None), ("", None), ("  \n \n", None), ("one line", "one line"),
    ("\n\n  first real line \nsecond", "first real line"),
    ("x" * 80, "x" * 80), ("x" * 81, "x" * 79 + "…"), ("é" * 200, "é" * 79 + "…")])
def test_reason_is_the_first_line_cut_to_80(message, expected):
    assert rs.reason_of(message) == expected


def test_step_order_is_topological_and_survives_a_cycle():
    steps = [{"step_id": s} for s in ("z", "y", "x")]
    assert rs.step_order(steps, [{"from": "x", "to": "y"}, {"src": "y", "dst": "z"}]) == ["x", "y", "z"]
    assert rs.step_order(steps, [{"from": "z", "to": "y"}, {"from": "y", "to": "z"}]) == ["x", "z", "y"]


# ── GET /dag-tab-runs items (real store) ─────────────────────────────────────

def _seed_run(client, run_id, group, snapshot, nodes, *, at, step_errors=None):
    from functools import partial
    from topdown_agent.api.deps import get_job_store

    async def go():
        store = get_job_store()
        await seed_thread(store, "t-1")
        await store.ensure_lineage_root("root-1", "/d.raw", thread_id="t-1")
        await record_tab_run(store, run_id=run_id, thread_id="t-1", panel="bottom-up", tab_id="tab-1",
            job_group_id=group, dag_snapshot=snapshot, submitted_at=at, ended="FAILED",
            step_errors=step_errors)
        for sid, st, code, msg in nodes:
            await store.insert_node(NodeFact(
                node_id=f"{group}-{sid}", root_id="root-1", parent_node_id=None, job_group_id=group,
                tool="xtandem", status=st, submitted_at=at, error_code=code, error_message=msg,
                metadata={"workflow_step_id": sid, "tab_id": "tab-1"}))
    client.portal.call(go)


def test_run_list_items_carry_counts_and_the_first_failure_label(api_client):
    snap = {"steps": [{"step_id": "conv", "tool": "msconvert"},
                      {"step_id": "search", "tool": "xtandem", "title": "X!Tandem"},
                      {"step_id": "perc", "tool": "percolator"}],
            "edges": [{"from": "conv", "to": "search"}, {"from": "search", "to": "perc"}]}
    _seed_run(api_client, "r1", "g1", snap, [("conv", "COMPLETED", None, None), ("search", "COMPLETED", None, None),
                                             ("perc", "COMPLETED", None, None)], at="2026-05-18T10:00:00Z")
    _seed_run(api_client, "r2", "g2", snap, [("conv", "COMPLETED", None, None),
                                             ("perc", "FAILED", "NON_ZERO_EXIT", "late"),
                                             ("search", "FAILED", "NON_ZERO_EXIT", "boom")],
              at="2026-05-18T11:00:00Z")
    runs = api_client.get("/dag-tab-runs?thread_id=t-1&tab_id=tab-1&panel=bottom-up").json()["runs"]
    new, old = runs
    assert (old["steps_total"], old["steps_completed"], old["steps_failed"], old["first_failure"]) == (3, 3, 0, None)
    assert (new["steps_total"], new["steps_completed"], new["steps_failed"]) == (3, 1, 2)
    assert new["first_failure"] == {"step_id": "search", "label": "X!Tandem", "error_code": "NON_ZERO_EXIT",
                                    "reason": "boom"}
    assert new["run_id"] == "r2" and new["job_group_id"] == "g2"          # old fields unchanged


def test_run_list_item_with_unreadable_counts_keeps_its_old_shape(api_client, monkeypatch):
    _seed_run(api_client, "r1", "g1", {"steps": []}, [], at="2026-05-18T10:00:00Z")
    from topdown_agent.service import run_summary

    def boom(*a, **k):
        raise RuntimeError("x")
    monkeypatch.setattr(run_summary, "run_item", boom)
    (item,) = api_client.get("/dag-tab-runs?thread_id=t-1&tab_id=tab-1&panel=bottom-up").json()["runs"]
    assert item["run_id"] == "r1" and "steps_total" not in item


def test_run_list_counts_a_refused_step_that_never_got_a_node(api_client):
    snap = {"steps": [{"step_id": "conv", "tool": "msconvert"}, {"step_id": "perc", "tool": "percolator"}],
            "edges": [{"from": "conv", "to": "perc"}]}
    _seed_run(api_client, "r1", "g1", snap, [("conv", "COMPLETED", None, None)], at="2026-05-18T10:00:00Z",
              step_errors={"perc": {"status": "SUBMIT_FAILED", "error": "no input\nmore"}})
    (item,) = api_client.get("/dag-tab-runs?thread_id=t-1&tab_id=tab-1&panel=bottom-up").json()["runs"]
    assert (item["steps_total"], item["steps_completed"], item["steps_failed"]) == (2, 1, 1)
    assert item["first_failure"] == {"step_id": "perc", "label": "Percolator",
                                     "error_code": "SUBMIT_FAILED", "reason": "no input"}
