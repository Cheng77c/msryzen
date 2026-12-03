"""P0-6a fix round 2: what the agent is told when a run was cancelled (rule: the
tab summary — a step that failed first keeps the run FAILED)."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from topdown_agent.agent import run_wake, wake_delivery
from topdown_agent.repos import agent_requests
from topdown_agent.runtime import run_table
from topdown_agent.runtime.models import NodeFact
from tests.agent.test_run_wake import _Client
from tests.agent.test_run_workflow import (  # noqa: F401
    TID as TH, _capture_wake, _run, _slow_submit, _tab, adapter,
)
from tests.helpers.state import seed_thread, state_env


async def _cancelled_report(adapter, monkeypatch, tmp_path: Path, earlier: str | None) -> dict:
    state_env(monkeypatch, tmp_path)
    tab_id = await _tab(adapter)
    gate = asyncio.Event()
    _slow_submit(adapter, monkeypatch, gate)
    armed = _capture_wake(monkeypatch, available=True)
    store = adapter._jm._store
    await seed_thread(store, TH)
    await store.ensure_lineage_root("r1", "/f.raw", thread_id=TH)
    async with store.transaction() as tx:
        await agent_requests.insert(tx, {
            "thread_id": TH, "request_id": "req-p06a", "state": "waiting_background",
            "opened_by": "user", "user_message_id": "u-p06a",
        })
    await store.create_run(
        run_id="r-p06a", thread_id=TH, panel="top-down", tab_id=tab_id,
        job_group_id="grp-1", plan={}, request_id="req-p06a",
    )
    await store.transition_run(run_id="r-p06a", to=run_table.RUNNING)
    await _run(adapter, action="start", tab_id=tab_id, scope="all")
    rid = "r-p06a"
    await run_wake._arm_notify_in_store(store, ["grp-1"], TH)
    if earlier:
        await store.insert_node(NodeFact(
            node_id="n-early", root_id="r1", parent_node_id=None, job_group_id="grp-1",
            tool="msconvert", params={}, status=earlier))
    armed[0]["task"].cancel()
    await asyncio.sleep(0)
    adapter._jm.pipeline_tables.preparing.add(rid)
    try:
        await adapter._jm.cancel_group("grp-1", reason="user")
    finally:
        adapter._jm.pipeline_tables.preparing.discard(rid)
    client = _Client()
    try:
        await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store, thread_id=TH)
    finally:
        await run_wake.shutdown()
    msg = client.created[0]["input"]["messages"][0]
    return json.loads(msg["content"].split("\n", 1)[1])


@pytest.mark.asyncio
async def test_a_cancelled_run_that_failed_a_step_first_is_reported_failed(
        adapter, monkeypatch, tmp_path: Path) -> None:
    report = await _cancelled_report(adapter, monkeypatch, tmp_path, "FAILED")
    assert report["status"] == "FAILED"


@pytest.mark.asyncio
@pytest.mark.parametrize("earlier", [None, "COMPLETED"])
async def test_a_cancelled_run_with_nothing_failed_is_still_cancelled(
        adapter, monkeypatch, tmp_path: Path, earlier) -> None:
    report = await _cancelled_report(adapter, monkeypatch, tmp_path, earlier)
    assert report["status"] == "CANCELLED"


def _store_with(*statuses: str):
    nodes = [SimpleNamespace(node_id=f"n{i}", tool="topfd", status=s, error_message=None,
                             error_code=None, log_tail="", output_files=())
             for i, s in enumerate(statuses)]

    class _Store:
        async def list_nodes_by_job_group(self, g):
            return nodes
    return _Store()


@pytest.mark.asyncio
@pytest.mark.parametrize("statuses,expect", [
    (("COMPLETED", "CANCELLED"), "CANCELLED"),
    (("CANCELLED",), "CANCELLED"),
    (("FAILED", "CANCELLED"), "FAILED"),
    (("COMPLETED", "COMPLETED"), "COMPLETED"),
    (("COMPLETED", "FAILED"), "FAILED"),
])
async def test_the_restart_notice_uses_the_tab_summary_rule(statuses, expect) -> None:
    env = await run_wake._envelope_from_store(
        lambda: _store_with(*statuses), {"job_id": "g", "submitted": "Submitted"})
    assert env["status"] == expect
    assert env["ok"] is (expect == "COMPLETED")
