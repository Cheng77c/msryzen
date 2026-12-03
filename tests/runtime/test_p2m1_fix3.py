"""P2-M1 fix round 3: DEC-072's decision table, one test per cell.

                R1 (another live backend owns it)   R2 (this process, registered)   R3 (owner dead / not registered)
  cancel        only CANCEL_REQUESTED, tab kept     normal cancel                    closed by the terminal verdict
  recovery      skipped                             n/a                              closed by the terminal verdict
  replay        returned as it is                   returned as it is                closed by the verdict, then answered

R3 terminal verdict: (a) a node not final -> close the nodes first, then judge; (b) all nodes
final -> nodes+receipt verdict; no node and (c) 0 steps -> COMPLETED, (d) all steps reused with
valid source manifests -> COMPLETED, (e) reused with a missing/invalid manifest -> FAILED,
(f) anything else -> FAILED "未启动". Writes compare-and-swap (cell names in the test names).
"""
from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import psutil
import pytest

from tests.helpers.state import seed_thread
from tests.runtime.test_closeout import TH as NODE_TH
from tests.runtime.test_closeout import _node, manager, process_layer, store, svc  # noqa: F401
from tests.runtime.test_group_cancel_and_tables import _until, env  # noqa: F401
from tests.runtime.test_p04_followups import _finish_node, _manifest
from tests.runtime.test_p2m1_fix1 import TAB, TH, _history, _sql, _submit_kwargs
from tests.runtime.test_p2m1_fix2 import _Flaky
from topdown_agent.runtime import run_table


@pytest.fixture(autouse=True)
def _fast_backoff(monkeypatch):
    from topdown_agent.agent.adapter import AgentAdapter
    monkeypatch.setattr(AgentAdapter, "_COMPENSATE_BACKOFF", (0.05, 0.05, 0.1), raising=False)


# ── helpers ──────────────────────────────────────────────────────────────────────────────────

async def _seed(store, group: str, *, plan: dict | None = None, key: str | None = None,
                state: str = "RUNNING") -> str:
    run_id = f"run-{group}"
    await seed_thread(store, TH)
    await seed_thread(store, NODE_TH)       # the conversation the nodes of ``_node`` belong to
    await store.create_run(run_id=run_id, thread_id=TH, panel="bottom-up", tab_id=TAB,
                           job_group_id=group, plan=plan if plan is not None else {},
                           idempotency_key=key)
    if state == "RUNNING":
        await store.transition_run(run_id=run_id, to=run_table.RUNNING)
    return run_id


async def _own(store, run_id: str, pid: int | None, ctime: float | None) -> None:
    await _sql(store, "UPDATE runs SET owner_pid = ?, owner_ctime = ? WHERE run_id = ?",
               (pid, ctime, run_id))


class _Foreign:
    """A live process of ours standing in for another backend (killed by its own PID only)."""

    def __enter__(self):
        self.p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
        assert self.p.pid > 1 and self.p.pid != os.getpid()
        self.ctime = psutil.Process(self.p.pid).create_time()
        return self

    def __exit__(self, *a):
        self.p.terminate()
        self.p.wait(10)


async def _enter(env, how: str, group: str, key: str) -> dict | None:
    jm = env["jm"]
    if how == "recovery":
        await jm.recover_tab_runs()
        return None
    if how == "cancel":
        return await jm.cancel_group(group, "t", grace=3)
    pre_ref, _ = await env["adapter"].submit_dag_oneshot(**_submit_kwargs(idempotency_key=key))
    assert pre_ref.get("replayed") == "true" and pre_ref["job_group_id"] == group
    return None


ENTRIES = ["recovery", "cancel", "replay"]


async def _prior(store, tmp_path: Path, tag: str, manifest: str) -> dict:
    """An earlier finished run's step: its COMPLETED node, and its group manifest as asked
    ('valid', 'missing', 'damaged', 'other-node'). Returns the plan's ``reused`` entry."""
    base = tmp_path / f"prior-{tag}"
    node = f"n-prior-{tag}"
    await seed_thread(store, NODE_TH)
    await _node(store, node, base / "s0", group=f"g-prior-{tag}", step="s0")
    await _finish_node(store, node, base / "s0")
    if manifest == "valid":
        _manifest(base, f"g-prior-{tag}", {"job_group_id": f"g-prior-{tag}", "steps": [
            {"step_id": "s0", "tool": "toppic", "status": "COMPLETED", "node_id": node}]})
    elif manifest == "damaged":
        (base / ".run").mkdir(parents=True, exist_ok=True)
        (base / ".run" / "run.json").write_text("{not json")
    elif manifest == "other-node":
        _manifest(base, f"g-prior-{tag}", {"job_group_id": f"g-prior-{tag}", "steps": [
            {"step_id": "s0", "tool": "toppic", "status": "COMPLETED", "node_id": "someone-else"}]})
    return {"node_id": node, "source": "latest", "output_files": []}


# ── R1: another live backend owns the run ─────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_r1_cancel_between_two_steps_only_requests_and_keeps_the_tab(env) -> None:
    """cx recheck: an external runner between two steps has no live node; the local cancel
    must not close the run and release the tab."""
    store = env["store"]
    with _Foreign() as other:
        run_id = await _seed(store, "g-r1c", plan={"steps": [{"step_id": "s0"}]})
        await _own(store, run_id, other.p.pid, other.ctime)
        out = await env["jm"].cancel_group("g-r1c", "user")
        assert out.get("foreign_owner") is True and out["nodes"] == [], out
        row = await store.get_run(run_id=run_id)
        assert row["state"] == "CANCEL_REQUESTED" and not row["finished_at"], row
        with pytest.raises(run_table.RunActive):
            await seed_thread(store, TH)
            await store.create_run(run_id="r-next", thread_id=TH, panel="bottom-up", tab_id=TAB,
                                   job_group_id="g-next", plan={})
        assert not (await _history(store))[0]["finished_at"]


@pytest.mark.asyncio
async def test_r1_cancel_rest_says_another_backend_runs_it(env) -> None:
    store = env["store"]
    with _Foreign() as other:
        run_id = await _seed(store, "g-r1m", plan={})
        await _own(store, run_id, other.p.pid, other.ctime)
        resp = await env["client"].post("/dag/runs/g-r1m/cancel")
        assert resp.status_code == 200, resp.text
        assert resp.json().get("foreign_owner") is True and "另一个后端" in resp.text, resp.text


@pytest.mark.asyncio
async def test_r1_recovery_skips_a_run_another_live_backend_owns(env) -> None:
    store = env["store"]
    with _Foreign() as other:
        run_id = await _seed(store, "g-r1r", plan={"steps": []})      # R3 would book COMPLETED
        await _own(store, run_id, other.p.pid, other.ctime)
        assert await env["jm"].recover_tab_runs() == []
        assert (await store.get_run(run_id=run_id))["state"] == "RUNNING"


@pytest.mark.asyncio
async def test_r1_replay_returns_the_run_as_it_is(env) -> None:
    store = env["store"]
    with _Foreign() as other:
        run_id = await _seed(store, "g-r1p", plan={}, key="K-R1P")
        await _own(store, run_id, other.p.pid, other.ctime)
        await _enter(env, "replay", "g-r1p", "K-R1P")
        row = await store.get_run(run_id=run_id)
        assert row["state"] == "RUNNING" and row["idempotency_key"] == "K-R1P", row
        assert env["ctl"]["submitted"] == []


# ── R2: this process, registered ──────────────────────────────────────────────────────────────

class _Gate:
    """Holds a submission in its preparing phase (after the run is recorded, before its runner
    is registered): the tab's inputs are written there, so a submission with an input waits in
    ``set_tab_raw_paths``. ``raw`` is that input (a file of the thread's workspace)."""

    def __init__(self, monkeypatch, env) -> None:
        from topdown_agent.agent.adapter import AgentAdapter
        self.event = asyncio.Event()
        raw = env["tmp"] / "ws" / "gate.raw"
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.write_text("raw")
        self.raw = [str(raw)]
        real = AgentAdapter.set_tab_raw_paths

        async def slow(adapter, **kw):
            await self.event.wait()
            return await real(adapter, **kw)
        monkeypatch.setattr(AgentAdapter, "set_tab_raw_paths", slow)


async def _recorded(env, key: str) -> dict:
    async def there():
        return await env["store"].get_run(thread_id=TH, idempotency_key=key) is not None
    await _until(there, "the run to be recorded")
    return await env["store"].get_run(thread_id=TH, idempotency_key=key)


def _second_adapter(env):
    from topdown_agent.agent.adapter import AgentAdapter
    a2 = AgentAdapter(env["jm"], MagicMock(), env["tmp"] / "ws2")
    assert a2 is not env["adapter"]
    return a2


@pytest.mark.asyncio
async def test_r2_replay_of_a_run_still_preparing_is_not_closed_by_a_second_adapter(
    env, monkeypatch,
) -> None:
    """cx recheck 1: REST builds an Adapter per request; the registry must not be per Adapter."""
    await seed_thread(env["store"], "th-cancel")
    gate = _Gate(monkeypatch, env)
    first = asyncio.create_task(env["adapter"].submit_dag_oneshot(
        **_submit_kwargs(idempotency_key="K-R2P", raw_paths=gate.raw)))
    try:
        row = await _recorded(env, "K-R2P")
        assert row["state"] not in run_table.FINAL_STATES
        pre, _ = await _second_adapter(env)._replayed_run(row)
        assert pre["replayed"] == "true"
        now = await env["store"].get_run(run_id=row["run_id"])
        assert now["state"] not in run_table.FINAL_STATES and now["idempotency_key"] == "K-R2P", now
    finally:
        gate.event.set()
        pre_ref, task = await first
        await env["client"].post(f"/dag/runs/{pre_ref['job_group_id']}/cancel")


@pytest.mark.asyncio
async def test_r2_replay_of_a_run_whose_booking_is_compensating_is_not_closed_by_another_adapter(
    env, monkeypatch,
) -> None:
    await seed_thread(env["store"], "th-cancel")
    from topdown_agent.agent.adapter import AgentAdapter
    monkeypatch.setattr(AgentAdapter, "_COMPENSATE_BACKOFF", (0.6,), raising=False)
    env["ctl"]["plan"] = ["fail"]
    flaky = _Flaky(env["store"], monkeypatch, 3)       # the 3 inline tries; the next write lands
    pre_ref, task = await env["adapter"].submit_dag_oneshot(
        **_submit_kwargs(idempotency_key="K-R2C"))
    await task
    row = await env["store"].get_run(job_group_id=pre_ref["job_group_id"])
    assert row["state"] not in run_table.FINAL_STATES, "the booking has not landed yet"
    await _second_adapter(env)._replayed_run(row)
    mid = await env["store"].get_run(run_id=row["run_id"])
    assert mid["state"] not in run_table.FINAL_STATES, f"replay closed a run being compensated: {mid}"

    async def closed():
        r = await env["store"].get_run(run_id=row["run_id"])
        return r["state"] in run_table.FINAL_STATES
    await _until(closed, "the compensation to land", timeout=15)
    final = await env["store"].get_run(run_id=row["run_id"])
    assert final["state"] == "FAILED" and "运行已中断" not in (final["error_message"] or ""), final
    assert flaky.calls == 4, "only the compensation wrote after the inline tries"


@pytest.mark.asyncio
async def test_r2_cancel_of_a_run_still_preparing_is_a_normal_cancel(env, monkeypatch) -> None:
    await seed_thread(env["store"], "th-cancel")
    gate = _Gate(monkeypatch, env)
    first = asyncio.create_task(env["adapter"].submit_dag_oneshot(
        **_submit_kwargs(idempotency_key="K-R2X", raw_paths=gate.raw)))
    try:
        row = await _recorded(env, "K-R2X")
        out = await env["jm"].cancel_group(row["job_group_id"], "user")
        assert not out.get("foreign_owner"), out
        now = await env["store"].get_run(run_id=row["run_id"])
        assert now["state"] in run_table.FINAL_STATES, now
    finally:
        gate.event.set()
        try:
            await first
        except Exception:  # noqa: BLE001 - the cancelled submission may refuse to start
            pass


# ── R3 x entry x terminal verdict ─────────────────────────────────────────────────────────────

@pytest.mark.asyncio
@pytest.mark.parametrize("how", ENTRIES)
async def test_r3_unfinished_node_is_closed_first_then_judged(env, tmp_path, how) -> None:
    store = env["store"]
    run_id = await _seed(store, "g-r3a", plan={"steps": [{"step_id": "s1"}]}, key="K-R3A")
    await _node(store, "n-r3a", tmp_path / "wf" / "s1", group="g-r3a", step="s1")     # RUNNING
    await _enter(env, how, "g-r3a", "K-R3A")
    assert (await store.get_node("n-r3a")).status in ("FAILED", "CANCELLED"), "the node was closed"
    row = await store.get_run(run_id=run_id)
    # closed out as LOST, no real failure: interrupted (L3 §2.3); a cancel stays the user's
    assert row["state"] == ("CANCELLED" if how == "cancel" else "INTERRUPTED"), row


@pytest.mark.asyncio
async def test_r3_unfinished_node_this_process_supervises_leaves_the_run_open(env, tmp_path) -> None:
    store = env["store"]
    run_id = await _seed(store, "g-r3s", plan={"steps": [{"step_id": "s1"}]})
    await _node(store, "n-r3s", tmp_path / "wf" / "s1", group="g-r3s", step="s1")
    env["jm"]._starting.add("n-r3s")
    assert await env["jm"].recover_tab_runs() == []
    assert (await store.get_run(run_id=run_id))["state"] == "RUNNING"
    assert (await store.get_node("n-r3s")).status == "RUNNING"


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ENTRIES)
async def test_r3_all_nodes_final_uses_the_node_and_receipt_verdict(env, tmp_path, how) -> None:
    store = env["store"]
    run_id = await _seed(store, "g-r3b", plan={"steps": [{"step_id": "s1"}]}, key="K-R3B")
    base = tmp_path / "wf-r3b"
    await _node(store, "n-r3b", base / "s1", group="g-r3b", step="s1")
    await _finish_node(store, "n-r3b", base / "s1")
    _manifest(base, "g-r3b", {"job_group_id": "g-r3b", "template_id": "t", "steps": [
        {"step_id": "s1", "tool": "toppic", "status": "COMPLETED", "node_id": "n-r3b"}]})
    await _enter(env, how, "g-r3b", "K-R3B")
    assert (await store.get_run(run_id=run_id))["state"] == "COMPLETED"


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ENTRIES)
async def test_r3_no_nodes_zero_steps_completed(env, how) -> None:
    store = env["store"]
    run_id = await _seed(store, "g-r3c", plan={"steps": [], "reused": {}}, key="K-R3C")
    await _enter(env, how, "g-r3c", "K-R3C")
    assert (await store.get_run(run_id=run_id))["state"] == "COMPLETED"


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ENTRIES)
async def test_r3_no_nodes_all_reused_valid_manifest_completed(env, tmp_path, how) -> None:
    store = env["store"]
    prior = await _prior(store, tmp_path, "d", "valid")
    run_id = await _seed(store, "g-r3d", key="K-R3D", plan={
        "steps": [{"step_id": "s0", "tool": "toppic"}], "reused": {"s0": prior}})
    await _enter(env, how, "g-r3d", "K-R3D")
    row = await store.get_run(run_id=run_id)
    assert row["state"] == "COMPLETED", row


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ENTRIES)
@pytest.mark.parametrize("manifest", ["missing", "damaged", "other-node"])
async def test_r3_no_nodes_all_reused_invalid_manifest_failed(env, tmp_path, how, manifest) -> None:
    store = env["store"]
    prior = await _prior(store, tmp_path, "e", manifest)
    run_id = await _seed(store, "g-r3e", key="K-R3E", plan={
        "steps": [{"step_id": "s0", "tool": "toppic"}], "reused": {"s0": prior}})
    await _enter(env, how, "g-r3e", "K-R3E")
    row = await store.get_run(run_id=run_id)
    # DEC-072 supplement: through the cancel entry anything but COMPLETED is CANCELLED
    assert row["state"] == ("CANCELLED" if how == "cancel" else "FAILED"), row


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ENTRIES)
@pytest.mark.parametrize("plan", [
    {"steps": [{"step_id": "s0"}, {"step_id": "s1"}], "reused": {}},
    {"steps": [{"step_id": "s0"}, {"step_id": "s1"}], "reused": {"s0": {"node_id": "x"}}},   # partly reused
    {},                                           # no plan: nothing says the run had no steps
], ids=["none-reused", "partly-reused", "no-plan"])
async def test_r3_no_nodes_other_failed_not_started(env, how, plan) -> None:
    """A run with steps that never started: its runner is gone, nothing failed, so it was
    interrupted (L3 §2.3, rule 4) and keeps its key; a plan that cannot be read is FAILED."""
    store = env["store"]
    run_id = await _seed(store, "g-r3f", plan=plan, key="K-R3F")
    await _enter(env, how, "g-r3f", "K-R3F")
    row = await store.get_run(run_id=run_id)
    if how == "cancel" or not plan:
        assert row["state"] == ("CANCELLED" if how == "cancel" else "FAILED"), row
        assert row["idempotency_key"] is None, "a run that never started frees its key"
    else:
        assert (row["state"], row["error_code"]) == ("INTERRUPTED", "BACKEND_CRASH"), row
        assert row["idempotency_key"] == "K-R3F", "an interrupted run keeps its key"
    if not plan:
        assert "未启动" in (row["error_message"] or ""), row


@pytest.mark.asyncio
@pytest.mark.parametrize("owner", ["dead", "null"])
async def test_r3_owner_dead_or_unknown_is_closed_by_recovery(env, owner) -> None:
    store = env["store"]
    run_id = await _seed(store, "g-r3o", plan={"steps": []})
    if owner == "dead":
        p = subprocess.Popen([sys.executable, "-c", "pass"])
        p.wait(10)
        await _own(store, run_id, p.pid, 1.0)
    else:
        await _own(store, run_id, None, None)     # a back-filled row
    await env["jm"].recover_tab_runs()
    assert (await store.get_run(run_id=run_id))["state"] == "COMPLETED"


@pytest.mark.asyncio
async def test_r3_a_run_this_process_owns_but_did_not_register_is_left_over_from_a_start(env) -> None:
    """The owner column is this process's own identity; with no registry entry it is R3."""
    store = env["store"]
    run_id = await _seed(store, "g-r3p", plan={"steps": []})
    row = await store.get_run(run_id=run_id)
    assert row["owner_pid"] == os.getpid()
    assert env["jm"].classify_run(row) == "R3"
    env["jm"].pipeline_tables.preparing.add(run_id)
    assert env["jm"].classify_run(row) == "R2"
    env["jm"].pipeline_tables.preparing.discard(run_id)


@pytest.mark.asyncio
async def test_create_run_writes_this_process_identity(store) -> None:
    await seed_thread(store, TH)
    await store.create_run(run_id="r-id", thread_id=TH, panel="bottom-up", tab_id=TAB,
                           job_group_id="g-id", plan={})
    (row,) = await _sql(store, "SELECT owner_pid, owner_ctime FROM runs WHERE run_id = 'r-id'")
    assert row["owner_pid"] == os.getpid()
    assert abs(row["owner_ctime"] - psutil.Process().create_time()) < 2.0


