"""run_workflow with tab_ids (P4-B3, DESIGN §3.7): one test per cell of the table.

Cells: runs table (a row per tab, batch_id in metadata) / preflight before any submit / a tab that
fails to submit costs only itself / one approval card with plans[] /
Windows per-run freeze refusal / the 6-tab limit / one wake with the comparison file / cancel by
job_group_id / return shape. The variants are made by clone_tab (B2).
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from topdown_agent.agent import run_wake
from topdown_agent.agent.tools import run_workflow as rw
from topdown_agent.repos import agent_requests
from topdown_agent.runtime import dag_runner, run_table
from tests.agent.test_run_workflow import CFG, TID, _edit, _run, _tab, _tool
from tests.agent.test_run_workflow import adapter as adapter
from tests.helpers.state import make_job_store


async def _variants(adapter, n: int) -> list[str]:
    """A base tab and n-1 clones of it (B2's clone_tab), each with its own max_charge."""
    base = await _tab(adapter)
    ids = [base]
    for i in range(n - 1):
        env = await _edit(adapter, [
            {"op": "clone_tab", "source_tab_id": base},
            {"op": "set_params", "step_id": "deconv", "params": {"max_charge": 30 + i}},
        ])
        assert env["ok"] is True, env
        ids.append(env["data"]["tab_id"])
    return ids


@pytest.fixture
def raw(tmp_path: Path) -> str:
    p = tmp_path / "a.raw"
    p.write_text("x")
    return str(p)


class _Submits:
    """Stands in for submit_dag_oneshot: records every call, hands each run its own group."""

    def __init__(self, adapter, monkeypatch, *, fail: dict[str, Exception] | None = None,
                 finish: asyncio.Event | None = None, create_runs: bool = False) -> None:
        self.adapter = adapter
        self.calls: list[dict] = []
        self.fail = fail or {}
        self.finish = finish
        self.create_runs = create_runs
        self.run_ids: list[str] = []
        monkeypatch.setattr(adapter, "submit_dag_oneshot", self)
        monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "0.01")

    async def __call__(self, **kw: Any):
        self.calls.append(kw)
        if kw["tab_id"] in self.fail:
            raise self.fail[kw["tab_id"]]
        n = len(self.calls)
        grp = f"grp-{n}"
        if self.create_runs:
            run_id = f"r-{n}"
            self.run_ids.append(run_id)
            meta = {"batch_id": kw["batch_id"]} if kw.get("batch_id") else {}
            await self.adapter._jm._store.create_run(
                run_id=run_id, thread_id=kw["thread_id"], panel=kw["panel"], tab_id=kw["tab_id"],
                job_group_id=grp, plan={}, metadata=meta, request_id=kw.get("request_id"),
            )
            await self.adapter._jm._store.transition_run(run_id=run_id, to=run_table.RUNNING)

        async def _end():
            if self.finish is not None:
                await self.finish.wait()
                return SimpleNamespace(steps=[], failed_at=None)
            await asyncio.sleep(3600)

        return ({"job_group_id": grp, "node_id": f"nd-{n}", "root_id": f"rt-{n}",
                 "output_dir": f"/o/{n}"}, asyncio.create_task(_end()))


# ── the limit and the shape of the call ──────────────────────────────────────


@pytest.mark.asyncio
async def test_seven_tabs_are_refused_and_six_are_taken(adapter, monkeypatch, raw) -> None:
    ids = await _variants(adapter, 7)
    subs = _Submits(adapter, monkeypatch)
    env = await _run(adapter, action="start", tab_ids=ids, datasets=[raw])
    assert env["ok"] is False and env["error_code"] == "INVALID_ARGUMENT", env
    assert "at most 6" in env["message"] and subs.calls == []
    env = await _run(adapter, action="start", tab_ids=ids[:6], datasets=[raw])
    assert env["ok"] is True and env["status"] == "background", env
    assert len(subs.calls) == 6 and all(f"grp-{i}" in env["message"] for i in range(1, 7))


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", ["one", "twice", "both", "empty"])
async def test_a_malformed_tab_list_is_an_invalid_argument(adapter, monkeypatch, raw, bad) -> None:
    ids = await _variants(adapter, 2)
    subs = _Submits(adapter, monkeypatch)
    args: dict[str, Any] = {"tab_ids": {"one": ids[:1], "twice": [ids[0], ids[0]],
                                        "both": ids, "empty": [ids[0], " "]}[bad]}
    if bad == "both":
        args["tab_id"] = ids[0]
    env = await _run(adapter, action="start", datasets=[raw], **args)
    assert env["ok"] is False and env["error_code"] == "INVALID_ARGUMENT", env
    assert subs.calls == []


# ── M1: a row per tab, nothing in the table changes ──────────────────────────


@pytest.mark.asyncio
async def test_each_tab_is_its_own_submission_carrying_the_batch_id(adapter, monkeypatch, raw) -> None:
    ids = await _variants(adapter, 3)
    subs = _Submits(adapter, monkeypatch)
    env = await _run(adapter, action="start", tab_ids=ids, datasets=[raw])
    assert env["ok"] is True and env["status"] == "background", env
    assert [c["tab_id"] for c in subs.calls] == ids
    batch = subs.calls[0]["batch_id"]
    assert {c["batch_id"] for c in subs.calls} == {batch}
    assert all(c["idempotency_key"] is None for c in subs.calls)
    assert env["job_ref"] == {"id": f"{run_wake.BATCH_JOB_PREFIX}{batch}", "kind": "workflow"}
    for idx, tid in enumerate(ids, start=1):
        assert tid in env["message"] and f"grp-{idx}" in env["message"]


@pytest.mark.parametrize("tab_count", [1, 2])
async def test_workflow_runs_record_the_submitting_request(adapter, monkeypatch, raw, tab_count):
    async def run_without_tools(_manager, *, template, job_group_id, output_root, **_kwargs):
        return dag_runner.WorkflowRef(job_group_id, template.id, str(output_root), None, None)

    monkeypatch.setattr(dag_runner, "submit_workflow", run_without_tools)
    ids = await _variants(adapter, tab_count)
    store = adapter._jm._store
    request_id = "req-submission"
    async with store.database.write() as tx:
        await agent_requests.insert(tx, {
            "thread_id": TID, "request_id": request_id, "state": "working",
            "opened_by": "user", "user_message_id": "submission",
        })
    tab_args = {"tab_id": ids[0]} if tab_count == 1 else {"tab_ids": ids}
    cfg = {"configurable": {**CFG["configurable"], "request_id": request_id}}
    receipt = json.loads(await _tool(adapter, "run_workflow").ainvoke(
        {"action": "start", "datasets": [raw], "wait": True, **tab_args}, cfg,
    ))
    assert receipt["ok"], receipt
    async with (
        store.database.read() as conn,
        conn.execute("SELECT request_id FROM runs WHERE thread_id = ?", (TID,)) as cursor,
    ):
        assert [row["request_id"] for row in await cursor.fetchall()] == [request_id] * tab_count


# ── submission order: all preflighted, then submitted ────────────────────────


@pytest.mark.asyncio
async def test_one_tab_that_cannot_start_stops_all_and_each_tab_is_accounted_for(
        adapter, monkeypatch, raw) -> None:
    a, b, c = await _variants(adapter, 3)
    await _edit(adapter, [{"op": "remove_step", "step_id": "deconv"},
                          {"op": "remove_step", "step_id": "convert"}], tab_id=b)   # b has no steps
    subs = _Submits(adapter, monkeypatch)
    env = await _run(adapter, action="start", tab_ids=[a, b, c, "tab_nope"], datasets=[raw])
    assert env["ok"] is False and env["error_code"] == "BATCH_PREFLIGHT_FAILED", env
    assert subs.calls == [], "one tab failing its preflight must stop every submission"
    by_tab = {t["tab_id"]: t for t in env["data"]["tabs"]}
    assert by_tab[a]["ok"] and by_tab[c]["ok"] and by_tab[a]["errors"] == []
    assert not by_tab[b]["ok"] and "EMPTY_WORKFLOW" in by_tab[b]["errors"][0]
    assert not by_tab["tab_nope"]["ok"] and "tab_nope" in by_tab["tab_nope"]["errors"][0]
    assert b in env["message"] and "Nothing was started" in env["message"]


@pytest.mark.asyncio
async def test_a_missing_input_fails_every_tab_by_name(adapter, monkeypatch) -> None:
    ids = await _variants(adapter, 2)
    subs = _Submits(adapter, monkeypatch)
    env = await _run(adapter, action="start", tab_ids=ids)          # no datasets, none on the tabs
    assert env["error_code"] == "BATCH_PREFLIGHT_FAILED" and subs.calls == []
    assert all("MISSING_RAW_INPUT" in t["errors"][0] for t in env["data"]["tabs"])


@pytest.mark.asyncio
async def test_a_tab_that_fails_to_submit_costs_only_itself(adapter, monkeypatch, raw) -> None:
    a, b, c = await _variants(adapter, 3)
    subs = _Submits(adapter, monkeypatch, fail={b: run_table.RunActive(b)})
    env = await _run(adapter, action="start", tab_ids=[a, b, c], datasets=[raw])
    assert env["ok"] is True and env["status"] == "background", env
    assert [c_["tab_id"] for c_ in subs.calls] == [a, b, c], "the tabs after the failed one still start"
    assert "grp-1" in env["message"] and "grp-3" in env["message"]
    assert b in env["message"] and "RUN_ACTIVE" in env["message"]


@pytest.mark.asyncio
async def test_when_no_tab_could_be_submitted_it_is_an_error(adapter, monkeypatch, raw) -> None:
    a, b = await _variants(adapter, 2)
    _Submits(adapter, monkeypatch, fail={a: run_table.RunActive(a), b: RuntimeError("disk")})
    env = await _run(adapter, action="start", tab_ids=[a, b], datasets=[raw])
    assert env["ok"] is False and env["error_code"] == "BATCH_NOT_STARTED", env
    assert {n["tab_id"] for n in env["data"]["not_started"]} == {a, b}


# ── the approval card ────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_one_card_with_a_plan_per_tab(adapter, raw) -> None:
    from topdown_agent.agent.approval import build_run_workflow_approval

    ids = await _variants(adapter, 3)
    args = {"action": "start", "tab_ids": ids, "datasets": [raw]}
    card, err = await build_run_workflow_approval(adapter, args, TID, "tc-1")
    assert err is None and card is not None, err
    runner = card["runner"]
    assert runner["tab_ids"] == ids and [p["tab_id"] for p in runner["plans"]] == ids
    for p in runner["plans"]:
        assert [s["id"] for s in p["steps"]] == ["convert", "deconv"]
        assert "execution_plan" in p and "semantic_warnings" in p
    assert [(s["tab_id"], s["id"]) for s in runner["steps"]] == [
        (t, s) for t in ids for s in ("convert", "deconv")]
    # each plan shows its own tab's parameters
    charges = [next(s for s in p["steps"] if s["id"] == "deconv")["display_params"].get("max_charge")
               for p in runner["plans"]]
    assert charges[1:] == [30, 31], charges


@pytest.mark.asyncio
async def test_the_card_is_refused_with_a_reason_per_tab_when_one_tab_cannot_start(adapter, raw) -> None:
    from topdown_agent.agent.approval import build_run_workflow_approval

    a, b = await _variants(adapter, 2)
    args = {"action": "start", "tab_ids": [a, b, "tab_nope"], "datasets": [raw]}
    card, err = await build_run_workflow_approval(adapter, args, TID, "tc-1")
    assert card is None and err["error_code"] == "VALIDATION_FAILED"
    fields = [e["field"] for e in err["data"]["errors"]]
    assert fields == ["tab_ids[tab_nope]"], err


@pytest.mark.asyncio
async def test_a_batch_approval_binds_the_tabs_the_inputs_and_their_content(adapter, raw) -> None:
    from topdown_agent.agent.approval import approval_graph_key, build_run_workflow_approval

    a, b, c = await _variants(adapter, 3)

    async def card_id(ids, datasets=None):
        args = {"action": "start", "tab_ids": ids, "datasets": datasets or [raw]}
        card, err = await build_run_workflow_approval(adapter, args, TID, "tc")
        assert err is None, err
        return card["approval_id"], await approval_graph_key(adapter, TID, "run_workflow", args)

    first = await card_id([a, b])
    assert first == await card_id([a, b])                       # the same batch: the same id
    assert first[0] != (await card_id([a, c]))[0]               # not carried over to another batch
    # a change in ANY of the tabs is a new approval (each tab's own content is in the key)
    async def touch_c():     # leave c, which is not in the batch, as the agent's working tab
        await _edit(adapter, [{"op": "set_params", "step_id": "deconv", "params": {"max_charge": 31}}],
                    tab_id=c)

    for edited in (a, b):
        await touch_c()
        before = await card_id([a, b])
        await _edit(adapter, [{"op": "set_params", "step_id": "deconv", "params": {"max_charge": 77 + len(edited)}}],
                    tab_id=edited)
        await touch_c()
        assert before != await card_id([a, b]), f"editing {edited} did not change the approval"


# ── one wake, with the comparison ────────────────────────────────────────────


@pytest.mark.asyncio
async def test_one_wake_for_the_batch_after_all_runs_with_the_comparison_file(
        adapter, monkeypatch, raw, tmp_path) -> None:
    from tests.agent.test_run_wake import _Client
    from tests.helpers.state import seed_thread, state_env
    from topdown_agent.agent import wake_delivery
    from topdown_agent.runtime import compare as compare_mod
    from topdown_agent.runtime.models import NodeFact

    state_env(monkeypatch, tmp_path)
    a, b, c = await _variants(adapter, 3)
    finish, client, compared = asyncio.Event(), _Client(), []
    subs = _Submits(adapter, monkeypatch, finish=finish, create_runs=True)

    async def fake_compare(store, thread_id, **kw):
        compared.append({"thread_id": thread_id, **kw})
        return {"files": {"md": "/g/.run/compare/X/compare.md", "json": "/g/.run/compare/X/compare.json"}}

    monkeypatch.setattr(wake_delivery, "MAX_POLL_SECONDS", 0.02)
    monkeypatch.setattr(run_wake, "available", lambda: True)
    monkeypatch.setattr(run_wake, "_client", lambda: client)
    monkeypatch.setattr(compare_mod, "compare", fake_compare)
    store = adapter._jm._store
    await seed_thread(store, TID)
    async with store.transaction() as tx:
        await agent_requests.insert(tx, {
            "thread_id": TID, "request_id": "req-batch", "state": "waiting_background",
            "opened_by": "user", "user_message_id": "u-batch",
        })
    try:
        req_cfg = {"configurable": {"thread_id": TID, "request_id": "req-batch"}}
        env = json.loads(await _tool(adapter, "run_workflow").ainvoke(
            {"action": "start", "tab_ids": [a, b, c], "datasets": [raw]}, req_cfg))
        assert env["ok"] is True and env["status"] == "background" and env["wake"] is True, env
        assert "started again automatically" in env["message"]
        await asyncio.sleep(0.2)
        assert client.created == [] and client.state_updates == [] and compared == []
        await store.ensure_lineage_root("r-batch", "/a.raw", thread_id=TID)
        for idx in range(1, 4):
            await store.insert_node(NodeFact(
                node_id=f"nd-{idx}", root_id="r-batch", parent_node_id=None,
                job_group_id=f"grp-{idx}", tool="msconvert", params={}, status="COMPLETED"))
        for rid in subs.run_ids:
            await store.finish_run(rid, aggregate_status="COMPLETED")
        finish.set()
        for _ in range(100):
            if len(client.created) == 1:
                break
            await asyncio.sleep(0.05)
        assert len(client.state_updates) == 2 and len(client.created) == 1
        [msg] = client.created[0]["input"]["messages"]
        assert msg["additional_kwargs"]["system_event"]["job_id"] == subs.run_ids[-1]
        assert msg["additional_kwargs"]["system_event"]["is_last"] is True
        notice = json.loads(msg["content"].split("\n", 1)[1])
        assert [s["tab_id"] for s in notice["sibling_jobs"]] == [a, b, c]
        assert compared == [{"thread_id": TID, "tab_ids": [a, b, c], "write": True,
                             "runs": ["grp-1", "grp-2", "grp-3"]}]
        assert "/g/.run/compare/X/compare.md" in msg["content"] and "grp-1" in msg["content"]
        for _ in range(50):
            if not run_wake.pending_for(TID):
                break
            await asyncio.sleep(0.02)
        assert not run_wake.pending_for(TID), "the obligation is removed once delivered"
    finally:
        await run_wake.shutdown()


@pytest.mark.asyncio
async def test_the_notice_lists_every_runs_end_and_survives_a_failed_comparison(tmp_path) -> None:
    from topdown_agent.runtime import compare as compare_mod

    async def boom(*a, **k):
        raise compare_mod.CompareError(404, "TAB_NOT_FOUND", "gone")

    import topdown_agent.runtime.compare as cm
    orig = cm.compare
    cm.compare = boom
    try:
        env = await run_wake.batch_envelope(
            batch_id="B", thread_id=TID, store=None,
            runs=[{"tab_id": "ta", "job_group_id": "g1", "envelope": {"status": "COMPLETED", "message": "ok", "data": {}}},
                  {"tab_id": "tb", "job_group_id": "g2", "envelope": {"status": "FAILED", "message": "bad", "data": {"failed_at": "deconv"}}}],
            not_started=[{"tab_id": "tc", "error_code": "RUN_ACTIVE", "message": "busy"}], submitted="S")
    finally:
        cm.compare = orig
    d = env["data"]
    assert env["status"] == "FAILED" and env["ok"] is False
    assert [(r["tab_id"], r["status"]) for r in d["runs"]] == [("ta", "COMPLETED"), ("tb", "FAILED")]
    assert d["runs"][1]["failed_at"] == "deconv" and d["not_started"][0]["tab_id"] == "tc"
    assert "compare_file" not in d
    assert "gone" in d["compare_error"]


@pytest.mark.asyncio
async def test_the_comparison_file_is_really_written_for_the_batch(tmp_path) -> None:
    """The notice's comparison is compare.compare on real results (the P4-B1 world)."""
    from tests.runtime._p4b1_world import THREAD, make_world

    store = await make_job_store(tmp_path)
    await make_world(store, tmp_path)
    done = {"status": "COMPLETED", "message": "m", "data": {}}
    env = await run_wake.batch_envelope(
        batch_id="B", thread_id=THREAD, store=store, submitted="S",
        runs=[{"tab_id": "tab_a", "job_group_id": "gA", "envelope": done},
              {"tab_id": "tab_b", "job_group_id": "gB", "envelope": done}], not_started=[])
    path = Path(env["data"]["compare_file"])
    assert env["status"] == "COMPLETED" and path.is_file() and path.name == "compare.md"
    assert str(path) in env["message"] and Path(env["data"]["compare_json"]).is_file()
    await store.close()


@pytest.mark.asyncio
async def test_a_restart_reports_the_batch_from_the_store(tmp_path, monkeypatch) -> None:
    """After a restart the obligation (batch_<id>) is taken up from its file: every tab's run
    is looked up by its group, and one notice with the comparison goes out."""
    from topdown_agent.runtime import compare as compare_mod

    nodes = {"g1": [SimpleNamespace(node_id="n1", tool="msconvert", status="COMPLETED",
                                    error_message=None, output_files=[], log_tail="", error_code=None,
                                    metadata={})],
             "g2": [SimpleNamespace(node_id="n2", tool="msconvert", status="FAILED",
                                    error_message=None, output_files=[], log_tail="", error_code="LOST",
                                    metadata={})]}
    store = SimpleNamespace(list_nodes_by_job_group=AsyncMock(side_effect=lambda g: nodes[g]))

    async def fake_compare(st, thread_id, **kw):
        return {"files": {"md": "/c/compare.md", "json": "/c/compare.json"}}

    monkeypatch.setattr(compare_mod, "compare", fake_compare)
    ob = {"job_id": "batch_B", "thread_id": TID, "data": {}, "job_ref": None, "submitted": "S",
          "batch": [{"tab_id": "ta", "job_group_id": "g1", "data": {}, "job_ref": None, "submitted": ""},
                    {"tab_id": "tb", "job_group_id": "g2", "data": {}, "job_ref": None, "submitted": ""}],
          "not_started": []}
    env = await run_wake._envelope_from_store(lambda: store, ob)
    assert env["status"] == "FAILED"
    assert [(r["tab_id"], r["status"]) for r in env["data"]["runs"]] == [("ta", "COMPLETED"), ("tb", "FAILED")]
    assert env["data"]["compare_file"] == "/c/compare.md"


# ── cancel stays per run ─────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_each_run_of_a_batch_is_cancelled_by_its_own_group(adapter, monkeypatch, raw) -> None:
    a, b = await _variants(adapter, 2)
    _Submits(adapter, monkeypatch)
    env = await _run(adapter, action="start", tab_ids=[a, b], datasets=[raw])
    assert env["status"] == "background"
    assert "grp-1" in env["message"] and "grp-2" in env["message"]
    cancelled: list[str] = []

    async def cancel(i):
        cancelled.append(i)
        return True

    monkeypatch.setattr(adapter, "cancel", cancel)
    for g in ("grp-1", "grp-2"):
        out = await _run(adapter, action="cancel", target="job_group", id=g)
        assert out["ok"] is True
    assert cancelled == ["grp-1", "grp-2"]


@pytest.mark.asyncio
async def test_start_batch_background_sets_runs_backgrounded_at(adapter, monkeypatch, raw) -> None:
    a, b = await _variants(adapter, 2)
    subs = _Submits(adapter, monkeypatch, create_runs=True)
    env = await _run(adapter, action="start", tab_ids=[a, b], datasets=[raw])
    assert env["status"] == "background"
    for rid in subs.run_ids:
        row = await adapter._jm._store.get_run(run_id=rid)
        assert row is not None and row["backgrounded_at"] == env["backgrounded_at"]
