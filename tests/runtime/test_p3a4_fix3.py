"""P3-A4 fix3 (DEC-102): opus's experiments E1-E5 of d769ac20 taken in as they were (E1-E5 through the
real entries: the replay, recover_tab_runs, cancel_group), only ``_a_reverts`` calls the revert the way
the rev-based code is called; plus N3 after mark_pass_started and the trigger tests. Original header:

每个 test 是一个实验；断言写的是 DEC-099 / 任务要求的正确结果，红 = 发现。
屏障 = asyncio.Event（包一层 store/jm 的方法，第一次调用返回后停住）；
双后端 = 两个 JobStore/JobManager 共用一个 jobs.db；「另一个活着的后端」= _Foreign 起的本测试自己的进程。
"""
from __future__ import annotations

import asyncio
import logging

import pytest

from topdown_agent.runtime import run_table
from topdown_agent.runtime.job_manager import R3, JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.store import JobStore
from tests.runtime.test_group_cancel_and_tables import env  # noqa: F401
from tests.runtime.test_p2m1_fix3 import _Foreign, _own
from tests.runtime.test_p3a4_adapter import _ref
from tests.helpers.state import make_job_store, seed_thread

DEAD = 2 ** 22 + 12345          # above pid_max: never a live process


def log(*a) -> None:
    print("[exp]", *a, flush=True)


async def _n3_run(env, tag: str) -> tuple[str, str]:
    """N3: decided (retry_failed), second pass never started, owner dead."""
    store = env["store"]
    run_id, group = f"run-{tag}", f"g-{tag}"
    await seed_thread(store, "th")
    await store.create_run(
        run_id=run_id, thread_id="th", panel="bottom-up", tab_id=f"tab-{tag}", job_group_id=group,
        plan={"samples": {"enabled": ["A", "B", "C"]}},
        metadata={"output_dir": str(env["tmp"] / "o"), "oneshot_id": "oneshot-x"})
    await store.transition_run(run_id=run_id, to=run_table.RUNNING)
    assert await env["adapter"]._stop_for_decision(run_id, _ref(group, fail=True), True)
    await store.decide_run(run_id, "retry_failed", expect_pass=1)
    await _own(store, run_id, DEAD, 1.0)
    return run_id, group


async def _second_backend(env) -> tuple[JobStore, JobManager]:
    store2 = await make_job_store(env["tmp"])
    return store2, JobManager(env["jm"]._service, env["tmp"], store2, LineageStore())


def _pause_after_first(monkeypatch, obj, name: str, seen: list | None = None):
    """``obj.name``'s first call returns, then waits on ``go``; ``reached`` is set when it has."""
    reached, go, n = asyncio.Event(), asyncio.Event(), [0]
    orig = getattr(obj, name)

    async def wrapped(*a, **kw):
        out = await orig(*a, **kw)
        n[0] += 1
        if n[0] == 1:
            if seen is not None:
                seen.append(out)
            reached.set()
            await go.wait()
        return out
    monkeypatch.setattr(obj, name, wrapped)
    return reached, go


async def _a_reverts(store_a: JobStore, jm_a: JobManager, run_id: str) -> None:
    """Backend A's same-key replay (adapter._close_if_orphaned's steps): fresh snapshot, R3, N3 revert."""
    snap = await store_a.snapshot_run(run_id)
    assert snap["state"] == run_table.RUNNING and jm_a.classify_run(snap) == R3
    assert await store_a.enter_decision(run_id, {}, revert=True, expect_rev=snap["rev"])


async def _c_decides(store_c: JobStore, run_id: str, foreign: _Foreign, *, start: bool = False) -> None:
    """Backend C (alive) takes the decision again: new RUNNING pass, owner C; ``start``: its pass began."""
    await store_c.decide_run(run_id, "retry_failed", expect_pass=1)
    await _own(store_c, run_id, foreign.p.pid, foreign.ctime)
    if start:
        await store_c.mark_pass_started(run_id)


async def _state(store: JobStore, run_id: str) -> dict:
    snap = await store.snapshot_run(run_id)
    rows = await store.get_decisions(run_id)
    hist = await store.get_tab_run(run_id) or {}
    return {"state": snap["state"], "gen": snap["decision_gen"], "finished_at": snap["finished_at"],
            "error": snap["error_message"],
            "decisions": [(r["decision_id"], r["kind"], r["pass_no"],
                           "started" if r["pass_started_at"] else "-") for r in rows],
            "history": (hist.get("aggregate_status"), bool(hist.get("finished_at")))}


def _warnings(caplog) -> list[str]:
    return [f"{r.levelname}:{r.getMessage()[:140]}" for r in caplog.records
            if r.levelno >= logging.WARNING and r.name.startswith("topdown_agent")]


# ── E1: replay path, interleaving 1 (CX-2 #1), two backends ─────────────────────────────────────
@pytest.mark.asyncio
async def test_e1_replay_b_read_running_then_a_reverted(env, monkeypatch, caplog) -> None:
    caplog.set_level(logging.WARNING)
    run_id, _ = await _n3_run(env, "e1")
    store1, adapter = env["store"], env["adapter"]
    store2, jm2 = await _second_backend(env)
    try:
        seen: list = []
        reached, go = _pause_after_first(monkeypatch, store1, "snapshot_run", seen)
        b = asyncio.create_task(adapter._close_if_orphaned(await store1.get_run(run_id=run_id)))
        await asyncio.wait_for(reached.wait(), 10)          # B: snapshot RUNNING, gen g
        await _a_reverts(store2, jm2, run_id)               # A: N3 revert -> NEEDS_DECISION
        go.set()
        await asyncio.wait_for(b, 30)
        st = await _state(store2, run_id)
        log("E1 B snapshot:", seen[0]["state"], "gen", seen[0]["decision_gen"])
        log("E1 after:", st)
        log("E1 warnings:", _warnings(caplog))
        assert st["state"] == run_table.NEEDS_DECISION
        assert st["finished_at"] is None and st["history"][1] is False
    finally:
        await store2.close()


# ── E2: replay path, interleaving 2 (CX-2 #2), two backends, C alive ────────────────────────────
@pytest.mark.asyncio
async def test_e2_replay_b_read_decided_then_reverted_and_decided_again(env, monkeypatch, caplog) -> None:
    caplog.set_level(logging.WARNING)
    run_id, _ = await _n3_run(env, "e2")
    store1, adapter = env["store"], env["adapter"]
    store2, jm2 = await _second_backend(env)
    with _Foreign() as c:
        try:
            g0 = (await store1.snapshot_run(run_id))["decision_gen"]
            # B stops with its snapshot read: "decided, pass not started" (the revert no longer reads
            # the log by itself, the snapshot carries it: the barrier moved from get_decisions)
            reached, go = _pause_after_first(monkeypatch, store1, "snapshot_run")
            b = asyncio.create_task(adapter._close_if_orphaned(await store1.get_run(run_id=run_id)))
            await asyncio.wait_for(reached.wait(), 10)
            await _a_reverts(store2, jm2, run_id)           # A: N3 revert
            await _c_decides(store2, run_id, c)             # C: decides again (RUNNING, same state word)
            go.set()
            await asyncio.wait_for(b, 30)
            st = await _state(store2, run_id)
            log("E2 gen at B's snapshot:", g0, "after:", st)
            log("E2 warnings:", _warnings(caplog))
            assert st["state"] == run_table.RUNNING
            assert st["decisions"][-1][1] == "decided" and st["gen"] > g0
            assert st["finished_at"] is None and st["history"][1] is False
        finally:
            await store2.close()


# ── E3: start-up recovery, both interleavings, two backends, C alive ────────────────────────────
@pytest.mark.asyncio
async def test_e3_recovery_listed_then_reverted_and_decided_again(env, monkeypatch, caplog) -> None:
    caplog.set_level(logging.WARNING)
    x, _ = await _n3_run(env, "x")          # interleaving 1: A reverts
    y, _ = await _n3_run(env, "y")          # interleaving 2: A reverts, C decides (pass not started)
    z, _ = await _n3_run(env, "z")          # interleaving 2: A reverts, C decides and starts its pass
    store1, jm1 = env["store"], env["jm"]
    store2, jm2 = await _second_backend(env)            # B: the backend starting up
    with _Foreign() as c:
        try:
            gens = {r: (await store1.snapshot_run(r))["decision_gen"] for r in (x, y, z)}
            reached, go = _pause_after_first(monkeypatch, store2, "list_active_run_records")
            b = asyncio.create_task(jm2.recover_tab_runs())
            await asyncio.wait_for(reached.wait(), 10)      # B listed x, y, z: RUNNING, owner dead
            for r in (x, y, z):
                await _a_reverts(store1, jm1, r)
            await _c_decides(store1, y, c)
            await _c_decides(store1, z, c, start=True)
            go.set()
            done = await asyncio.wait_for(b, 60)
            res = {r: await _state(store1, r) for r in (x, y, z)}
            log("E3 gens at listing:", gens, "recover_tab_runs ->", done)
            for r in (x, y, z):
                log("E3", r, res[r])
            log("E3 warnings:", _warnings(caplog))
            bad = []
            if res[x]["state"] != run_table.NEEDS_DECISION:
                bad.append(f"x: {res[x]['state']}")
            for r in (y, z):
                if res[r]["state"] != run_table.RUNNING or res[r]["decisions"][-1][1] != "decided":
                    bad.append(f"{r}: {res[r]['state']} last={res[r]['decisions'][-1][1]}")
            assert not bad, bad
        finally:
            await store2.close()


# ── E4: cancel (R3) while A reverts after the cancel's snapshot: is a legit cancel refused? ─────
@pytest.mark.asyncio
async def test_e4_cancel_dead_run_while_a_reverts(env, monkeypatch, caplog) -> None:
    caplog.set_level(logging.WARNING)
    run_id, group = await _n3_run(env, "e4")
    store1, jm1 = env["store"], env["jm"]
    store2, jm2 = await _second_backend(env)
    try:
        seen: list = []
        reached, go = _pause_after_first(monkeypatch, store1, "snapshot_run", seen)
        b = asyncio.create_task(jm1.cancel_group(group, "user cancel", grace=1.0))
        await asyncio.wait_for(reached.wait(), 10)          # settle_dead_run's own snapshot
        await _a_reverts(store2, jm2, run_id)
        go.set()
        out = await asyncio.wait_for(b, 30)
        st = await _state(store2, run_id)
        log("E4 state in the cancel's snapshot:", seen[0]["state"], "gen", seen[0]["decision_gen"])
        log("E4 cancel_group ->", out)
        log("E4 after:", st)
        log("E4 warnings:", _warnings(caplog))
        assert st["state"] == run_table.CANCELLED, f"cancel answered {out} but run is {st['state']}"
    finally:
        await store2.close()


# ── E5: cancel (R3 judged on the record), taken over before the cancel's snapshot ───────────────
@pytest.mark.asyncio
async def test_e5_cancel_judged_r3_then_taken_over_by_live_backend(env, monkeypatch, caplog) -> None:
    caplog.set_level(logging.WARNING)
    run_id, group = await _n3_run(env, "e5")
    store1, jm1 = env["store"], env["jm"]
    store2, jm2 = await _second_backend(env)
    with _Foreign() as c:
        try:
            # B: cancel_group read the record (owner dead -> R3) and is in _cancel_dead_run, before settle
            reached, go = _pause_after_first(monkeypatch, jm1, "settle_cancelled_manifest")
            b = asyncio.create_task(jm1.cancel_group(group, "user cancel", grace=1.0))
            await asyncio.wait_for(reached.wait(), 10)
            await _a_reverts(store2, jm2, run_id)
            await _c_decides(store2, run_id, c, start=True)  # C alive, its pass started
            snap_c = await store2.snapshot_run(run_id)
            log("E5 before release: state", snap_c["state"], "classify on it:", jm1.classify_run(snap_c))
            go.set()
            out = await asyncio.wait_for(b, 30)
            st = await _state(store2, run_id)
            log("E5 cancel_group ->", out)
            log("E5 after:", st)
            log("E5 warnings:", _warnings(caplog))
            assert st["state"] in (run_table.RUNNING, run_table.CANCEL_REQUESTED), \
                f"a live backend's pass closed by a stale R3 judgment: {st['state']}"
        finally:
            await store2.close()


# ── N3 after the pass started (CX-3): mark_pass_started changes neither state nor decision id ──
@pytest.mark.asyncio
async def test_n3_a_pass_that_started_after_the_snapshot_is_not_reverted(env, monkeypatch) -> None:
    run_id, _ = await _n3_run(env, "n3s")
    store1, adapter = env["store"], env["adapter"]
    orig = store1.enter_decision

    async def pass_starts_just_before_the_revert_write(rid, offered, **kw):
        if kw.get("revert"):
            await store1.mark_pass_started(rid)     # same state, same decision id: only pass_started_at
        return await orig(rid, offered, **kw)
    monkeypatch.setattr(store1, "enter_decision", pass_starts_just_before_the_revert_write)
    await adapter._close_if_orphaned(await store1.get_run(run_id=run_id))
    st = await _state(store1, run_id)
    assert st["decisions"][-1][1] == "decided", st   # a started pass is not marked reverted
    assert st["decisions"][-1][3] == "started", st


# ── the triggers: every writer bumps rev, a heartbeat-like read does not ─────────────────────────
@pytest.mark.asyncio
async def test_every_writer_of_a_verdict_bumps_rev(env) -> None:
    run_id, _ = await _n3_run(env, "trg")
    store = env["store"]

    async def rev() -> int:
        return (await store.snapshot_run(run_id))["rev"]
    r0 = await rev()
    await _own(store, run_id, DEAD, 2.0)
    r1 = await rev()
    assert r1 > r0, "owner columns"
    await store.mark_pass_started(run_id)
    r2 = await rev()
    assert r2 > r1, "run_decisions UPDATE (pass_started_at)"
    await store.transition_run(run_id=run_id, to=run_table.CANCEL_REQUESTED)
    r3 = await rev()
    assert r3 > r2, "state"
    from tests.runtime.test_p2m1_fix3 import _sql
    await _sql(store, "INSERT INTO run_decisions (run_id, pass_no, kind, created_at) "
                      "VALUES (?, 9, 'offered', 'x')", (run_id,))
    r4 = await rev()
    assert r4 > r3, "run_decisions INSERT on its own"
    assert await rev() == r4, "a read changes nothing"
