"""P0-3b fix round 1 (opus review REVIEW.md): the monitor race, REUSED steps,
one node's failure, a started run that cannot be recorded, a live handle,
the settle window, zombie owners, run-id precedence.

Process-bound cases start real tools (the production chain, ``_real_backend``)
and only ever act on processes this test started (DEC-029): pids above 1, not
our own group or session, descendants of this test process. The race test never
sends a signal: ``is_alive`` / ``terminate_residual`` are replaced by recorders."""
from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest

from tests.runtime._real_backend import RealService, real_input
from tests.runtime.test_closeout import (  # noqa: F401  (fixtures)
    TH,
    _Handle,
    _node,
    _result,
    _Svc,
    _write_record,
    manager,
    process_layer,
    store,
    svc,
)
from topdown_agent.runtime import run_records, supervision
from topdown_agent.runtime.job_manager import JobManager, _finished_before
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.store import JobStore
from tests.helpers.state import record_tab_run


def _is_ours(pid: int) -> None:
    """DEC-029: only a process this test started may be acted on."""
    assert pid > 1 and pid != os.getpid()
    assert os.getpgid(pid) != os.getpgrp() and os.getsid(pid) != os.getsid(0)
    assert os.getpid() in [a.pid for a in psutil.Process(pid).parents()]


def _pid(path: Path) -> int | None:
    try:
        return int(path.read_text())
    except (OSError, ValueError):
        return None


def _gone(pid: int) -> bool:
    try:
        return psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True


async def _wait(pred, what: str, timeout: float = 30.0) -> None:
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return
        await asyncio.sleep(0.05)
    raise AssertionError(f"timed out waiting for {what}")




# ── blocking 1: the monitor's check-then-use race ───────────────────────────

@pytest.mark.asyncio
async def test_monitor_does_not_close_a_node_whose_submit_finishes_mid_pass(
    manager: JobManager, store: JobStore, svc: _Svc, tmp_path: Path, monkeypatch,
) -> None:
    """A healthy run whose submit completes while the monitor is busy with an
    earlier orphan must not be taken for an orphan (the reviewer's probe).
    No signal is sent: the process-layer calls are recorders."""
    # an orphan the monitor handles first
    await _node(store, "orphan", tmp_path / "orphan")
    await store.set_active_run_identity("orphan", "run-orphan", {"platform": "fake", "tag": "orphan"})
    # a submit, held inside the service
    out = tmp_path / "n"
    handle = _Handle(_result(out, "run-n"))
    svc.handles["toppic"] = handle
    svc.gate = asyncio.Event()
    sub = asyncio.create_task(manager.submit_step(
        tool="toppic", input_specs=[real_input(tmp_path / "in")], output_dir=str(out), params={}, thread_id=TH))
    for _ in range(100):
        await asyncio.sleep(0.02)
        if len(await store.list_non_terminal_nodes()) == 2:
            break
    ended: list[dict] = []

    async def is_alive(identity):
        if identity and identity.get("tag") == "orphan":
            svc.gate.set()                 # the submit finishes while the orphan is being checked
            ref = await sub
            await store.set_active_run_identity(ref.node_id, "run-n", {"platform": "fake", "tag": "n"})
            await asyncio.sleep(0.1)
            return False
        return bool(identity and identity.get("tag") == "n")

    async def terminate(identity):
        ended.append(dict(identity or {}))
        return {"terminated": [{"what": "fake"}], "skipped": []}

    monkeypatch.setattr(supervision, "is_alive", is_alive)
    monkeypatch.setattr(supervision, "terminate_residual", terminate)

    report = await manager.reconcile_orphans()

    ref = await sub
    assert [e.get("tag") for e in ended] == []                  # nothing of the healthy run was ended
    n = await store.get_node(ref.node_id)
    assert n is not None and n.status == "RUNNING", (n.status, n.error_code)
    assert "orphan" in report.lost and ref.node_id not in report.lost
    handle.complete()
    await asyncio.sleep(0.2)


# ── blocking 2 and non-blocking 5: tab summary after a restart ──────────────

def _manifest(base: Path, group: str, steps: list[dict]) -> None:
    (base / ".run").mkdir(parents=True, exist_ok=True)
    (base / ".run" / "run.json").write_text(json.dumps(
        {"job_group_id": group, "template_id": "t", "steps": steps}))


async def _done_node(store: JobStore, nid: str, out: Path, group: str, step: str) -> None:
    await _node(store, nid, out, group=group, step=step)
    await store.finalize_node(nid, _result(out, f"run-{nid}"))


async def _tab(store: JobStore, group: str) -> str:
    run_id = f"tab-{group}"
    await record_tab_run(store, run_id=run_id, thread_id="th", panel="top-down", tab_id="tab",
                                   job_group_id=group, dag_snapshot={"steps": [], "edges": []})
    return run_id


@pytest.mark.asyncio
@pytest.mark.parametrize("reused_node", ["other-group", None])
async def test_b7b_reused_steps_count_as_completed(
    manager: JobManager, store: JobStore, tmp_path: Path, reused_node: str | None,
) -> None:
    base = tmp_path / "wf"
    await _done_node(store, "a", base / "s2", "g1", "s2")
    if reused_node:
        await _done_node(store, reused_node, tmp_path / "earlier" / "s1", "g0", "s1")
    _manifest(base, "g1", [
        {"step_id": "s1", "tool": "toppic", "status": "REUSED", "node_id": reused_node, "reused": "pinned"},
        {"step_id": "s2", "tool": "toppic", "status": "COMPLETED", "node_id": "a"}])
    run_id = await _tab(store, "g1")
    await manager.recover_jobs()
    row = await store.get_tab_run(run_id)
    assert row is not None and row["aggregate_status"] == "COMPLETED", row["aggregate_status"]


@pytest.mark.asyncio
async def test_b7b_a_step_booked_in_the_database_but_not_in_run_json_is_settled_first(
    manager: JobManager, store: JobStore, tmp_path: Path,
) -> None:
    """The last step finished and was closed in the database; the workflow runner
    died before writing it into run.json. Its slot is still PENDING."""
    base = tmp_path / "wf"
    await _done_node(store, "a", base / "s1", "g2", "s1")
    await _done_node(store, "b", base / "s2", "g2", "s2")
    _manifest(base, "g2", [
        {"step_id": "s1", "tool": "toppic", "status": "COMPLETED", "node_id": "a"},
        {"step_id": "s2", "tool": "toppic", "status": "PENDING"}])
    run_id = await _tab(store, "g2")
    await manager.recover_jobs()
    row = await store.get_tab_run(run_id)
    assert row is not None and row["aggregate_status"] == "COMPLETED", row["aggregate_status"]
    steps = json.loads((base / ".run" / "run.json").read_text())["steps"]
    assert [s["status"] for s in steps] == ["COMPLETED", "COMPLETED"]


# ── non-blocking 1: one node must not stop the others, or the start ─────────

@pytest.mark.asyncio
async def test_one_node_failing_to_close_out_does_not_stop_recovery(
    manager: JobManager, store: JobStore, tmp_path: Path, monkeypatch,
) -> None:
    for i in range(3):
        await _node(store, f"n{i}", tmp_path / f"n{i}")
    real = manager._closeout

    async def flaky(node, **kw):
        if node.node_id == "n1":
            raise RuntimeError("boom")
        return await real(node, **kw)

    monkeypatch.setattr(manager, "_closeout", flaky)
    report = await manager.recover_jobs()                      # must not raise
    assert sorted(report.lost) == ["n0", "n2"]
    report = await manager.reconcile_orphans()                 # nor the monitor
    assert (await store.get_node("n1")).status == "RUNNING"    # type: ignore[union-attr]
    assert report.lost == []


def test_finished_before_tolerates_a_time_without_a_zone() -> None:
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc)
    assert _finished_before({"finished_at": "2000-01-01T00:00:00"}, now) is True
    assert _finished_before({"finished_at": "garbage"}, now) is False
    assert _finished_before({}, now) is False


# ── non-blocking 2: started, but recording it failed ────────────────────────

@pytest.mark.asyncio
@pytest.mark.parametrize("failing", ["update_node_running", "upsert_active_run"])
async def test_run_started_but_not_recordable_is_stopped_and_finished(
    store: JobStore, tmp_path: Path, monkeypatch, failing: str,
) -> None:
    out = tmp_path / "node"
    manager = JobManager(RealService("outputs_then_sleep"), tmp_path, store, LineageStore())

    async def locked(*a, **k):
        await _wait(lambda: _pid(out / "step1.pid") is not None, "the tool to have started")
        raise sqlite3.OperationalError("database is locked")

    import sqlite3
    monkeypatch.setattr(store, failing, locked)
    with pytest.raises(sqlite3.OperationalError):
        await manager.submit_step(tool="toppic", input_specs=[real_input(tmp_path / "in")], output_dir=str(out), params={}, thread_id=TH)
    pidfile = out / "step1.pid"
    pid = _pid(pidfile)
    assert pid is not None                              # it had started: it must be gone now
    assert pid > 1 and pid != os.getpid()
    await _wait(lambda: _gone(pid), "the tool to be stopped")
    monkeypatch.undo()
    async with store.read() as db, db.execute("SELECT node_id FROM nodes WHERE tool IS NOT NULL") as cur:
        ids = [r[0] for r in await cur.fetchall()]
    assert len(ids) == 1
    node = await store.get_node(ids[0])
    assert node is not None and node.status == "FAILED" and node.frozen_at is not None
    assert await store.get_active_run(ids[0]) is None
    assert not manager._active_handles and not manager._starting
    assert _gone(pid)


# ── non-blocking 3: a live run without a watcher is cancelled first ─────────

@pytest.mark.asyncio
async def test_closeout_cancels_a_run_still_alive_in_this_process(
    store: JobStore, tmp_path: Path, monkeypatch,
) -> None:
    import topdown_agent.runtime.job_manager as jm_mod

    async def dead_watcher(*a, **k):          # the watcher is gone from the start; the runner is not
        return

    monkeypatch.setattr(jm_mod, "watch_run", dead_watcher)
    out = tmp_path / "node"
    manager = JobManager(RealService("outputs_then_sleep"), tmp_path, store, LineageStore())
    ref = await manager.submit_step(tool="toppic", input_specs=[real_input(tmp_path / "in")], output_dir=str(out), params={}, thread_id=TH)
    await _wait(lambda: _pid(out / "step1.pid") is not None, "the tool")
    pid = _pid(out / "step1.pid")
    _is_ours(pid)

    await asyncio.sleep(0.1)
    handle = manager._active_handles[ref.node_id]
    report = await manager.reconcile_orphans()
    assert ref.node_id in report.lost
    n = await store.get_node(ref.node_id)
    assert n is not None and (n.status, n.error_code) == ("FAILED", "LOST")
    assert "已被取消" in (n.error_message or "")
    assert handle.done and _gone(pid)                         # the runner ended, and so did its tool


# ── non-blocking 6, 7 ───────────────────────────────────────────────────────

def test_a_zombie_owner_is_a_dead_owner() -> None:
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        ctime = psutil.Process(p.pid).create_time()
        assert supervision.other_live_owner(p.pid, ctime) is True
        p.kill()
        for _ in range(100):
            if psutil.Process(p.pid).status() == psutil.STATUS_ZOMBIE:
                break
            time.sleep(0.02)
        assert supervision.other_live_owner(p.pid, ctime) is False
    finally:
        p.kill()
        p.wait()


@pytest.mark.asyncio
async def test_the_nodes_run_id_outranks_the_registration_rows(
    manager: JobManager, store: JobStore, tmp_path: Path,
) -> None:
    """DEC-012d §7: the record is looked up by the run id the node holds; a row that
    disagrees does not redirect it."""
    out = tmp_path / "n"
    await _node(store, "n", out, run_id="run-node")
    await store.upsert_active_run("n", "run-row")             # the row names another run
    _write_record(out, _result(out, "run-row"))
    await manager.recover_jobs()
    n = await store.get_node("n")
    assert n is not None and n.error_code == "LOST"            # the record of run-row is not its
    # and the record of the node's own run is found
    out2 = tmp_path / "n2"
    await _node(store, "n2", out2, run_id="run-node2")
    await store.upsert_active_run("n2", "run-row2")
    _write_record(out2, _result(out2, "run-node2"))
    await manager.recover_jobs()
    assert (await store.get_node("n2")).status == "COMPLETED"                 # type: ignore[union-attr]
