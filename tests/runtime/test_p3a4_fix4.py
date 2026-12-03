"""P3-A4 fix4 (FABLE-4): the cancel's reason survives a revert to waiting, and the REST cancel says
so when nothing booked the cancel."""
from __future__ import annotations

import asyncio

import pytest

from topdown_agent.runtime import run_table
from tests.runtime.test_group_cancel_and_tables import env  # noqa: F401
from tests.runtime.test_p3a4_fix3 import (
    _a_reverts, _n3_run, _pause_after_first, _second_backend, _state)


@pytest.mark.asyncio
async def test_the_users_cancel_reason_is_kept_when_the_run_turned_out_to_be_waiting(env, monkeypatch) -> None:
    run_id, group = await _n3_run(env, "rs")
    store1, jm1 = env["store"], env["jm"]
    store2, jm2 = await _second_backend(env)
    try:
        reached, go = _pause_after_first(monkeypatch, store1, "snapshot_run")
        b = asyncio.create_task(jm1.cancel_group(group, "my own reason", grace=1.0))
        await asyncio.wait_for(reached.wait(), 10)
        await _a_reverts(store2, jm2, run_id)               # A: back to NEEDS_DECISION
        go.set()
        await asyncio.wait_for(b, 30)
        assert (await _state(store2, run_id))["state"] == run_table.CANCELLED
        row = await store2.get_run(run_id=run_id)
        assert row["cancel_reason"] == "my own reason", row["cancel_reason"]
    finally:
        await store2.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["contended", "left"])
async def test_rest_cancel_that_booked_nothing_is_not_ok(env, monkeypatch, outcome) -> None:
    run_id, group = await _n3_run(env, f"rest-{outcome}")

    async def nothing_booked(**kw):
        return {"outcome": outcome}
    monkeypatch.setattr(env["jm"], "reconcile_orphan", nothing_booked)
    resp = await env["client"].post(f"/dag/runs/{group}/cancel")
    assert resp.status_code == 409, resp.text
    body = resp.json()
    assert body["ok"] is False and body["outcome"] == outcome


@pytest.mark.asyncio
async def test_rest_cancel_of_a_dead_run_reports_the_outcome_and_stays_ok(env) -> None:
    run_id, group = await _n3_run(env, "rest-ok")
    resp = await env["client"].post(f"/dag/runs/{group}/cancel")
    assert resp.status_code == 200, resp.text
    assert resp.json()["ok"] is True and resp.json()["outcome"] == "closed"
