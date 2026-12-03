"""P4-B3 fix round 1 (DEC-112): the shapes of the opus deep review (e1, e2a-c, e4, e5) as tests.

Each test is the review's experiment with the answer it should have given:
1 the wake's comparison is of the batch's runs   2 the batch's job references can be cleared
5 a pinned step whose products are gone refuses the whole batch   6 a crashed run is FAILED,
an at-once failure is told in the receipt   7 a step the trust matrix refuses says why.
(3, 4: tests/runtime/test_p4b3_fix1_cascade.py)
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from topdown_agent.agent import run_wake
from topdown_agent.agent.approval import build_run_workflow_approval
from topdown_agent.agent.tools import run_workflow as rw
from topdown_agent.runtime.dag_runner import StepRun, WorkflowRef
from tests.agent.test_run_workflow import (  # noqa: F401  (adapter is a fixture)
    CFG, TID, _complete, _edit, _run, _tab, adapter,
)
from tests.agent.test_run_workflow_multitab import _variants, raw, _Submits  # noqa: F401  (pytest fixtures)
from tests.helpers.state import make_job_store

KW = dict(scope="all", step_id=None, annotation_path="", dataset_context={})


def _ref(grp: str, status: str, failed_at: str | None = None) -> WorkflowRef:
    return WorkflowRef(job_group_id=grp, template_id="t", output_dir="/o", head_node_id=None,
                       tail_node_id=None, failed_at=failed_at,
                       steps=[StepRun(step_id="convert", tool="msconvert", node_id="", status=status,
                                      output_dir="/o", error="boom" if status != "COMPLETED" else None)])


class _Script:
    """submit_dag_oneshot stand-in registering each run's task in the adapter's table (as the real
    one does); ``plan[tab_id]`` is how that tab's task ends: complete, fail_at_once or raise."""

    def __init__(self, adapter, monkeypatch, plan: dict[str, str], finish: asyncio.Event,
                 *, create_runs: bool = False) -> None:
        self.plan, self.finish, self.n, self.adapter = plan, finish, 0, adapter
        self.create_runs = create_runs
        self.run_ids: list[str] = []
        monkeypatch.setattr(adapter, "submit_dag_oneshot", self)
        monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "0.2")

    async def __call__(self, **kw: Any):
        from topdown_agent.runtime import run_table

        self.n += 1
        grp, how = f"grp-{self.n}", self.plan.get(kw["tab_id"], "complete")
        if self.create_runs:
            run_id = f"r-{self.n}"
            self.run_ids.append(run_id)
            meta = {"batch_id": kw["batch_id"]} if kw.get("batch_id") else {}
            await self.adapter._jm._store.create_run(
                run_id=run_id, thread_id=kw["thread_id"], panel=kw["panel"], tab_id=kw["tab_id"],
                job_group_id=grp, plan={}, metadata=meta, request_id=kw.get("request_id"),
            )
            await self.adapter._jm._store.transition_run(run_id=run_id, to=run_table.RUNNING)

        async def _end():
            if how == "fail_at_once":
                return _ref(grp, "FAILED", failed_at="convert")
            await self.finish.wait()
            if how == "raise":
                raise RuntimeError("runner crashed after booking SUBMIT_FAILED")
            return _ref(grp, "COMPLETED")
        task = asyncio.create_task(_end())
        self.adapter._tables.add_task(grp, task)
        return ({"job_group_id": grp, "node_id": grp, "root_id": "", "output_dir": f"/o/{self.n}"}, task)


def _wake(monkeypatch):
    from tests.agent.test_run_wake import _Client
    from topdown_agent.agent import wake_delivery
    from topdown_agent.runtime import compare as compare_mod

    client = _Client()

    async def fake_compare(store, thread_id, **kw):
        return {"files": {"md": "/g/compare.md", "json": "/g/compare.json"}}

    monkeypatch.setattr(wake_delivery, "MAX_POLL_SECONDS", 0.02)
    monkeypatch.setattr(run_wake, "available", lambda: True)
    monkeypatch.setattr(run_wake, "_client", lambda: client)
    monkeypatch.setattr(compare_mod, "compare", fake_compare)
    return client


async def _until(pred, n=200):
    for _ in range(n):
        if pred():
            return
        await asyncio.sleep(0.05)
    raise AssertionError("timed out")


# ── 1 (e2c): the notice compares the batch's runs, not the tabs' live view ────


@pytest.mark.asyncio
async def test_1_the_notice_compares_the_runs_of_the_batch(tmp_path) -> None:
    from tests.runtime._p4b1_world import PEPXML, THREAD, make_world

    store = await make_job_store(tmp_path)
    w = await make_world(store, tmp_path)
    await asyncio.sleep(0.01)
    # the batch's run of tab_a: its first step failed, report and td never ran (no node)
    await w.add_node("a2-search", "gA2", "search", "msfragger-closed", [PEPXML],
                     {"precursor_tolerance_ppm": 10}, status="FAILED")
    await w.add_run("run-a2", "tab_a", "gA2", final="FAILED")
    failed = {"status": "FAILED", "message": "tab_a FAILED at search", "data": {"failed_at": "search"}}
    done = {"status": "COMPLETED", "message": "m", "data": {}}
    env = await run_wake.batch_envelope(
        batch_id="B", thread_id=THREAD, store=store, submitted="S",
        runs=[{"tab_id": "tab_a", "job_group_id": "gA2", "envelope": failed},
              {"tab_id": "tab_b", "job_group_id": "gB", "envelope": done}], not_started=[])
    doc = json.loads(Path(env["data"]["compare_json"]).read_text())
    per = {s["align_key"]: {p["tab_id"]: (p["node_id"], p["status"]) for p in s["per_member"]}
           for s in doc["steps"]}
    assert per["search"]["tab_a"] == ("a2-search", "FAILED")
    assert per["report"]["tab_a"][0] is None and per["td"]["tab_a"][0] is None, per
    await store.close()


# ── 5 (e4): a pinned step whose products are gone refuses the batch ───────────


@pytest.mark.asyncio
async def test_5_a_pinned_step_whose_products_are_gone_refuses_the_batch(adapter, tmp_path, raw) -> None:
    a = await _tab(adapter)                                   # convert -> deconv
    out = tmp_path / "runs" / "conv"
    out.mkdir(parents=True)
    product = out / "st_1.mzML"
    product.write_text("<mzML/>")
    await _complete(adapter, a, "convert", "n-conv", (str(product),))
    env = await _edit(adapter, [{"op": "clone_tab", "source_tab_id": a, "share_upstream_of": "deconv"}])
    assert env["ok"] is True, env
    b = env["data"]["tab_id"]
    ok = await rw.precheck_batch(adapter, TID, [a, b], datasets=[raw], **KW)
    assert [e["errors"] for e in ok] == [[], []], "the pinned products are there: it starts"
    product.unlink()                                          # the node row still says COMPLETED
    entries = await rw.precheck_batch(adapter, TID, [a, b], datasets=[raw], **KW)
    eb = next(e for e in entries if e["tab_id"] == b)
    assert eb["errors"], "the pinned products are gone and the preflight did not notice"
    text = " ".join(eb["errors"])
    assert "convert" in text and "n-conv" in text and "products" in text, text
    card, err = await build_run_workflow_approval(
        adapter, {"action": "start", "tab_ids": [a, b], "datasets": [raw]}, TID, "tc-1")
    assert card is None and "convert" in json.dumps(err), err
    sent = await _run(adapter, action="start", tab_ids=[a, b], datasets=[raw])
    assert sent["error_code"] == "BATCH_PREFLIGHT_FAILED", sent


# ── 6 (e2a, e2b): the wake's accounting ────────────────────────────────────────


@pytest.mark.asyncio
async def test_6a_a_run_that_raised_makes_the_batch_failed_not_cancelled(
        adapter, monkeypatch, raw, tmp_path) -> None:
    import contextlib

    from tests.agent.test_run_workflow import _tool
    from tests.helpers.state import seed_thread, state_env
    from topdown_agent.repos import agent_requests
    from topdown_agent.runtime.models import NodeFact

    state_env(monkeypatch, tmp_path)
    a, b = await _variants(adapter, 2)
    finish = asyncio.Event()
    script = _Script(adapter, monkeypatch, {a: "raise", b: "complete"}, finish, create_runs=True)
    client = _wake(monkeypatch)
    store = adapter._jm._store
    await seed_thread(store, TID)
    async with store.transaction() as tx:
        await agent_requests.insert(tx, {
            "thread_id": TID, "request_id": "req-fix1", "state": "waiting_background",
            "opened_by": "user", "user_message_id": "u-fix1",
        })
    try:
        req_cfg = {"configurable": {"thread_id": TID, "request_id": "req-fix1"}}
        env = json.loads(await _tool(adapter, "run_workflow").ainvoke(
            {"action": "start", "tab_ids": [a, b], "datasets": [raw]}, req_cfg))
        assert env["status"] == "background" and env["wake"] is True, env
        await store.ensure_lineage_root("r-fix1", "/a.raw", thread_id=TID)
        await store.insert_node(NodeFact(
            node_id="n-raise", root_id="r-fix1", parent_node_id=None,
            job_group_id="grp-1", tool="msconvert", params={}, status="FAILED"))
        await store.insert_node(NodeFact(
            node_id="n-done", root_id="r-fix1", parent_node_id=None,
            job_group_id="grp-2", tool="msconvert", params={}, status="COMPLETED"))
        await store.finish_run(script.run_ids[1], aggregate_status="COMPLETED")
        await store.finish_run(script.run_ids[0], aggregate_status="FAILED", reason="runner crashed")
        finish.set()
        await _until(lambda: client.created)
        with contextlib.suppress(RuntimeError):
            await adapter._tables.tasks["grp-1"]
        assert len(client.state_updates) == 1 and len(client.created) == 1
        msg = client.created[0]["input"]["messages"][0]
        notice = json.loads(msg["content"].split("\n", 1)[1])
        assert [(r["tab_id"], r["state"]) for r in notice["sibling_jobs"]] == [(a, "FAILED"), (b, "COMPLETED")]
        assert notice["status"] == "FAILED"
    finally:
        await run_wake.shutdown()


@pytest.mark.asyncio
async def test_6b_a_tab_that_failed_at_once_is_told_in_the_receipt(adapter, monkeypatch, raw, tmp_path) -> None:
    from topdown_agent.agent import wake_delivery

    a, b = await _variants(adapter, 2)
    finish = asyncio.Event()
    _Script(adapter, monkeypatch, {a: "fail_at_once", b: "complete"}, finish)
    _wake(monkeypatch)
    try:
        env = await _run(adapter, action="start", tab_ids=[a, b], datasets=[raw])
        assert env["status"] == "background" and adapter._tables.tasks["grp-1"].done()
        assert f"{a} FAILED" in env["message"] and "convert" in env["message"], env["message"]
        assert f"{b} FAILED" not in env["message"]
        finish.set()
    finally:
        await wake_delivery.shutdown()
