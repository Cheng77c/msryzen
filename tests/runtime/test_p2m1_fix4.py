"""P2-M1 fix round 4 (cx recheck 3): four remaining findings.

1. R3 closed through the cancel entry: COMPLETED stays COMPLETED, anything else is CANCELLED
   (reason names the evidence), never FAILED; recovery and replay keep the table (DEC-072 supplement).
2. A cancellation after the run row was written must not leave a permanent R2.
3. R1 x QUEUED x cancel: the intent is recorded (QUEUED -> CANCEL_REQUESTED); the owner that
   picks the run up sees it and starts nothing.
4. A run stays registered until its end is booked: no gap after task.done; settle_dead_run
   re-checks the registry before it writes.
"""
from __future__ import annotations

import asyncio
import json
import os

import pytest

from topdown_agent.runtime import run_table
from topdown_agent.runtime.job_manager import R1, R2, classify_run
from tests.runtime.test_closeout import _node, manager, process_layer, store, svc  # noqa: F401
from tests.runtime.test_group_cancel_and_tables import _until, env  # noqa: F401
from tests.runtime.test_p04_followups import _finish_node, _manifest
from tests.runtime.test_p2m1_fix1 import TAB, TH, _history, _sql, _submit_kwargs
from tests.runtime.test_p2m1_fix2 import _Flaky
from tests.runtime.test_p2m1_fix3 import _Foreign, _Gate, _enter, _own, _recorded, _seed, _second_adapter
from tests.helpers.state import seed_thread


# ── 1: cancel entry records CANCELLED, not FAILED ─────────────────────────────────────────────

@pytest.mark.asyncio
@pytest.mark.parametrize("how,expected", [("cancel", "CANCELLED"), ("recovery", "FAILED"),
                                          ("replay", "FAILED")])
async def test_1_failed_node_verdict_is_cancelled_only_through_the_cancel_entry(
    env, tmp_path, how, expected,
) -> None:
    from topdown_agent.service.models import ToolResult
    store = env["store"]
    run_id = await _seed(store, "g-f4a", plan={"steps": [{"step_id": "s1"}]}, key="K-F4A")
    base = tmp_path / "wf-f4a"
    await _node(store, "n-f4a", base / "s1", group="g-f4a", step="s1")
    await store.finalize_node("n-f4a", ToolResult(
        tool="toppic", run_id="run-n-f4a", status="failed", output_dir=str(base / "s1"),
        output_files=(), params_used={}, exit_code=1, started_at="2026-01-01T00:00:00Z",
        finished_at="2026-01-01T00:01:00Z", duration_seconds=1.0))
    _manifest(base, "g-f4a", {"job_group_id": "g-f4a", "template_id": "t", "steps": [
        {"step_id": "s1", "tool": "toppic", "status": "FAILED", "node_id": "n-f4a"}]})
    await _enter(env, how, "g-f4a", "K-F4A")
    assert (await store.get_run(run_id=run_id))["state"] == expected


@pytest.mark.asyncio
async def test_1_a_completed_verdict_stays_completed_through_the_cancel_entry(env) -> None:
    store = env["store"]
    run_id = await _seed(store, "g-f4b", plan={"steps": []})
    await _enter(env, "cancel", "g-f4b", "")
    assert (await store.get_run(run_id=run_id))["state"] == "COMPLETED"


# ── 2: cancellation after the row is written ──────────────────────────────────────────────────

async def _cancel_after_commit(env, monkeypatch, *, commit: bool):
    store = env["store"]
    await seed_thread(store, "th-cancel")
    real = store.create_run
    env["real_create_run"] = real

    async def create_run(**kw):
        if commit:
            await real(**kw)               # the shielded commit went through ...
        raise asyncio.CancelledError()     # ... and the cancel arrives
    monkeypatch.setattr(store, "create_run", create_run)
    with pytest.raises(asyncio.CancelledError):
        await env["adapter"].submit_dag_oneshot(**_submit_kwargs(idempotency_key="K-F4C"))


@pytest.mark.asyncio
async def test_2_cancelled_after_the_row_committed_closes_the_run_and_unregisters(
    env, monkeypatch,
) -> None:
    await _cancel_after_commit(env, monkeypatch, commit=True)
    row = await env["store"].get_run(thread_id=TH, idempotency_key="K-F4C")
    prior = await _sql(env["store"], "SELECT * FROM runs")
    (row,) = prior
    assert row["state"] in run_table.FINAL_STATES, f"left active: {row['state']}"
    assert row["idempotency_key"] is None, "the key is free for a retry"
    assert not env["jm"].pipeline_tables.registered(row), "a permanent R2 would block recovery/replay"
    await env["real_create_run"](run_id="r-next", thread_id=TH, panel="bottom-up", tab_id=TAB,
                                  job_group_id="g-next", plan={})          # the tab is free


@pytest.mark.asyncio
async def test_2_cancelled_before_the_row_committed_leaves_no_registration(env, monkeypatch) -> None:
    await _cancel_after_commit(env, monkeypatch, commit=False)
    assert await _sql(env["store"], "SELECT * FROM runs") == []
    assert env["jm"].pipeline_tables.preparing == set()


@pytest.mark.asyncio
async def test_2_when_the_closing_write_fails_it_is_handed_to_the_compensation(
    env, monkeypatch,
) -> None:
    from topdown_agent.agent.adapter import AgentAdapter
    monkeypatch.setattr(AgentAdapter, "_COMPENSATE_BACKOFF", (0.05,), raising=False)
    _Flaky(env["store"], monkeypatch, 1)
    await _cancel_after_commit(env, monkeypatch, commit=True)

    async def closed():
        rows = await _sql(env["store"], "SELECT state FROM runs")
        return rows[0]["state"] in run_table.FINAL_STATES
    await _until(closed, "the compensation to close the run", timeout=10)
    assert env["jm"].pipeline_tables.preparing == set()


# ── 3: R1 x QUEUED x cancel ───────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_3_cancel_of_a_queued_run_another_backend_owns_records_the_intent(env) -> None:
    store = env["store"]
    with _Foreign() as other:
        run_id = await _seed(store, "g-f4q", state="QUEUED")
        await _own(store, run_id, other.p.pid, other.ctime)
        out = await env["jm"].cancel_group("g-f4q", "user")
        assert out.get("foreign_owner") is True, out
        row = await store.get_run(run_id=run_id)
        assert row["state"] == "CANCEL_REQUESTED" and not row["finished_at"], row


@pytest.mark.asyncio
async def test_3_the_owner_that_picks_up_a_cancel_requested_run_starts_nothing(env, monkeypatch) -> None:
    await seed_thread(env["store"], "th-cancel")
    gate = _Gate(monkeypatch, env)
    first = asyncio.create_task(env["adapter"].submit_dag_oneshot(
        **_submit_kwargs(idempotency_key="K-F4P", raw_paths=gate.raw)))
    row = await _recorded(env, "K-F4P")
    assert row["state"] == "QUEUED"
    # what another backend's cancel wrote while this one was still preparing
    await env["store"].transition_run(run_id=row["run_id"], to=run_table.CANCEL_REQUESTED)
    gate.event.set()
    _pre, task = await first
    await asyncio.gather(task, return_exceptions=True)

    async def ended():
        r = await env["store"].get_run(run_id=row["run_id"])
        return r["state"] in run_table.FINAL_STATES
    await _until(ended, "the run to be closed")
    assert (await env["store"].get_run(run_id=row["run_id"]))["state"] == "CANCELLED"
    assert env["ctl"]["submitted"] == [], "nothing was started"


# ── 4: no registration gap ────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_4_a_run_whose_task_just_ended_is_still_registered_until_its_end_is_booked(
    env, monkeypatch,
) -> None:
    """A probe done-callback added right after the task is registered runs before the
    adapter's own callback: the old registry had already lost the run there."""
    await seed_thread(env["store"], "th-cancel")
    from topdown_agent.runtime.job_manager import PipelineTables
    seen: dict = {}
    real_add = PipelineTables.add_task

    def add_task(self, group, task):
        real_add(self, group, task)

        def probe(_t):
            if "row" in seen:
                seen["case"] = classify_run(seen["row"], self)
        task.add_done_callback(probe)
    monkeypatch.setattr(PipelineTables, "add_task", add_task)
    pre_ref, task = await env["adapter"].submit_dag_oneshot(**_submit_kwargs())
    row = await env["store"].get_run(job_group_id=pre_ref["job_group_id"])
    seen["row"] = {**row, "owner_ctime": None}
    task.add_done_callback(lambda _t: seen.__setitem__("case_last", classify_run(seen["row"], env["jm"].pipeline_tables)))
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    assert seen.get("case") == R2, seen.get("case")                # before the adapter's callback
    assert seen.get("case_last") == R2, seen.get("case_last")      # after it, closing write in flight

    async def ended():
        r = await env["store"].get_run(run_id=row["run_id"])
        return r["state"] in run_table.FINAL_STATES
    await _until(ended, "the cancelled run to be booked")
    async def unregistered():
        return not env["jm"].pipeline_tables.registered(row)
    await _until(unregistered, "the registration to be dropped once the end is booked")


@pytest.mark.asyncio
async def test_4_a_run_stays_registered_while_its_closing_write_retries(env, monkeypatch) -> None:
    await seed_thread(env["store"], "th-cancel")
    gate = asyncio.Event()
    real = env["store"].finish_run

    async def slow(*a, **k):
        await gate.wait()
        return await real(*a, **k)
    monkeypatch.setattr(env["store"], "finish_run", slow)
    pre_ref, task = await env["adapter"].submit_dag_oneshot(**_submit_kwargs(idempotency_key="K-F4R"))
    row = await env["store"].get_run(job_group_id=pre_ref["job_group_id"])
    task.cancel()
    await asyncio.sleep(0.2)                         # the closing write is in flight
    try:
        assert env["jm"].classify_run(row) == R2
        await _second_adapter(env)._replayed_run(row)
        assert (await env["store"].get_run(run_id=row["run_id"]))["state"] not in run_table.FINAL_STATES
    finally:
        gate.set()
        await asyncio.gather(task, return_exceptions=True)

    async def ended():
        r = await env["store"].get_run(run_id=row["run_id"])
        return r["state"] in run_table.FINAL_STATES
    await _until(ended, "the booking to land")


async def _finished_group(env, tmp_path, group):
    store = env["store"]
    run_id = await _seed(store, group, plan={"steps": [{"step_id": "s1"}]})
    base = tmp_path / f"wf-{group}"
    await _node(store, f"n-{group}", base / "s1", group=group, step="s1")
    await _finish_node(store, f"n-{group}", base / "s1")
    _manifest(base, group, {"job_group_id": group, "template_id": "t", "steps": [
        {"step_id": "s1", "tool": "toppic", "status": "COMPLETED", "node_id": f"n-{group}"}]})
    return run_id, base


@pytest.mark.asyncio
async def test_4_settle_dead_run_gives_up_when_the_run_is_registered_at_call_time(env, tmp_path) -> None:
    store, jm = env["store"], env["jm"]
    run_id, base = await _finished_group(env, tmp_path, "g-f4s")
    row = await store.get_run(run_id=run_id)
    jm.pipeline_tables.preparing.add(run_id)
    try:
        assert await jm.settle_dead_run(row) is None
        assert (await store.get_run(run_id=run_id))["state"] == "RUNNING"
        assert not json.loads((base / ".run" / "run.json").read_text()).get("finished_at"), "nothing written"
    finally:
        jm.pipeline_tables.preparing.discard(run_id)


@pytest.mark.asyncio
async def test_4_settle_dead_run_gives_up_when_the_run_is_registered_just_before_the_write(
    env, tmp_path, monkeypatch,
) -> None:
    from topdown_agent.runtime import run_records
    store, jm = env["store"], env["jm"]
    run_id, base = await _finished_group(env, tmp_path, "g-f4w")
    row = await store.get_run(run_id=run_id)
    real = run_records.write_run_manifest

    def write(*a, **k):                         # this process takes the run over during the awaits
        jm.pipeline_tables.preparing.add(run_id)
        return real(*a, **k)
    monkeypatch.setattr(run_records, "write_run_manifest", write)
    try:
        assert await jm.settle_dead_run(row) is None
        assert (await store.get_run(run_id=run_id))["state"] == "RUNNING"
    finally:
        jm.pipeline_tables.preparing.discard(run_id)
