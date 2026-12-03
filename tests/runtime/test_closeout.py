"""P0-3b: result record, the one close-out, reliable bookkeeping, tab summary.

Scenario ids (B1..B12) are those of the task card; DEC-012d items are named
where they are tested. Process-bound cases use real child processes; until
P0-3a's identity-checked calls exist the process layer is a psutil stand-in with
the same contract (fixture ``process_layer``)."""
from __future__ import annotations

import asyncio
import dataclasses
import inspect
import json
import os
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import psutil
import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.repos import lineage, node_runs
from topdown_agent.runtime import run_records, supervision
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.models import InputSpec, InputType, NodeFact, NodeRun
from topdown_agent.runtime.store import JobStore
from topdown_agent.runtime.tab_summary import aggregate_tab_status, recovered_tab_verdict
from topdown_agent.service.models import ToolResult

TH = "t-test"


# ── scaffolding ──────────────────────────────────────────────────────────────

class _Svc:
    def __init__(self) -> None:
        self.handles: dict[str, Any] = {}
        self.gate: asyncio.Event | None = None

    async def submit(self, tool, input_files, output_dir, params=None, **kw):
        if self.gate is not None:
            await self.gate.wait()
        return self.handles[tool]

    def list_tools(self):
        return []


class _Handle:
    def __init__(self, result: ToolResult, identity: dict | None = None) -> None:
        self._result = result
        self.run_id = result.run_id
        self.log_file = None
        self.identity = identity
        self._ev = asyncio.Event()

    def complete(self) -> None:
        self._ev.set()

    def cancel(self) -> bool:
        return True

    async def wait(self, timeout=None):
        await asyncio.wait_for(self._ev.wait(), timeout=timeout or 10.0)
        return self._result

    def get_progress(self):
        return None


def _result(out: Path, run_id: str = "run-1", status: str = "completed", **kw) -> ToolResult:
    return ToolResult(
        tool=kw.pop("tool", "toppic"), run_id=run_id, status=status, output_dir=str(out),
        output_files=kw.pop("output_files", (str(out / "x_toppic_prsm.tsv"),)),
        params_used={"k": 1}, exit_code=0 if status == "completed" else None,
        started_at="2026-01-01T00:00:00Z", finished_at="2026-01-01T00:01:00Z",
        duration_seconds=60.0, **kw)


def _write_record(out: Path, result: ToolResult) -> None:
    assert run_records.write_result_record(out, result.run_id, dataclasses.asdict(result))


@pytest_asyncio.fixture
async def store(tmp_path: Path) -> JobStore:  # type: ignore[misc]
    s = await make_job_store(tmp_path)
    await seed_thread(s, TH)
    yield s
    await s.close()


@pytest.fixture
def svc() -> _Svc:
    return _Svc()


@pytest_asyncio.fixture
async def manager(svc: _Svc, tmp_path: Path, store: JobStore) -> JobManager:  # type: ignore[misc]
    return JobManager(service=svc, workspace_root=tmp_path, store=store, lineage_store=LineageStore())


async def _node(store: JobStore, node_id: str, out: Path, *, run_id: str | None = None,
                status: str = "RUNNING", group: str | None = None, step: str | None = None,
                register: bool = True, tool: str = "toppic") -> str:
    """A node an earlier backend left in ``status``, with its registration row."""
    run_id = run_id or f"run-{node_id}"
    await store.ensure_lineage_root("r1", "/f.raw", thread_id=TH)
    out.mkdir(parents=True, exist_ok=True)
    await store.insert_node(NodeFact(
        node_id=node_id, root_id="r1", parent_node_id=None, job_group_id=group, tool=tool,
        params={"k": 1}, status="RUNNING", output_dir=str(out),
        inputs=[InputSpec(path="/x.msalign", input_type=InputType.PRIMARY, name="m")],
        metadata={"workflow_step_id": step} if step else {}))
    if status != "PENDING":
        await store.update_node_running(node_id, run_id)
        if register:
            await store.upsert_active_run(node_id, run_id, node_run_id=f"nr-{node_id}")
    if status == "CANCEL_REQUESTED":
        await store.update_node_cancel_requested(node_id, "user")
    return run_id


class _Spawned:
    """A real supervised process this test started (``platform_layer.proc.spawn``),
    with the identity the process layer reported for it."""

    def __init__(self, handle, ident: dict) -> None:
        self.handle, self.ident = handle, ident

    def alive(self) -> bool:
        try:
            return psutil.Process(self.ident["tool_pid"]).status() != psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess:
            return False

    def wait_gone(self, timeout: float = 10.0) -> None:
        end = time.time() + timeout
        while self.alive() and time.time() < end:
            time.sleep(0.05)
        assert not self.alive(), "the tool process is still running"


@pytest_asyncio.fixture
async def process_layer(tmp_path: Path):
    """Real tool processes under P0-3a's supervisor, each with its real identity.

    DEC-029 rule: an identity handed to ``terminate_residual`` comes only from a
    process this test just started; before it is used the fixture asserts the pids
    are above 1 and that neither the tool's group nor its session is the test's own."""
    spawned: list[_Spawned] = []

    async def spawn() -> _Spawned:
        from topdown_agent.platform_layer import proc
        h = await proc.spawn(
            proc.Kind.TASK, [sys.executable, "-c", "import time; time.sleep(300)"],
            env=dict(os.environ), cwd=str(tmp_path), stdout=proc.DEVNULL, stderr=proc.DEVNULL)
        for _ in range(100):
            if h.identity:
                break
            await asyncio.sleep(0.05)
        ident = dict(h.identity)
        assert ident["supervisor_pid"] > 1 and ident["tool_pid"] > 1 and ident["tool_pgid"] > 1
        assert ident["tool_pgid"] != os.getpgrp() and ident["tool_sid"] != os.getsid(0)
        assert ident["tool_pid"] not in (os.getpid(), os.getppid())
        sp = _Spawned(h, ident)
        spawned.append(sp)
        return sp

    yield spawn
    for sp in spawned:
        if sp.alive():
            await sp.handle.stop()
        with __import__("contextlib").suppress(Exception):
            await asyncio.wait_for(sp.handle.wait(), 10)


# ── result record ────────────────────────────────────────────────────────────

def test_result_record_round_trip_and_damage(tmp_path: Path) -> None:
    out = tmp_path / "n"
    res = dataclasses.asdict(_result(out))
    assert run_records.write_result_record(out, "run-1", res)
    assert run_records.read_result_record(out, "run-1")[0] == "ok"
    assert run_records.read_result_record(out, "run-2")[0] == "missing"      # only that run's file
    assert run_records.read_result_record(out, None)[0] == "missing"
    p = run_records.result_record_path(out, "run-1")
    p.write_text("")                                                           # a full volume left 0 bytes
    state, _, why = run_records.read_result_record(out, "run-1")
    assert state == "corrupt" and "0 bytes" in why
    p.write_text(json.dumps({"schema": 1, "run_id": "someone-else", "result": res}))
    assert run_records.read_result_record(out, "run-1")[0] == "corrupt"


def test_stale_result_records_are_cleared_before_a_run(tmp_path: Path) -> None:
    out = tmp_path / "n"
    for rid in ("old-1", "old-2", "mine"):
        run_records.write_result_record(out, rid, dataclasses.asdict(_result(out, rid)))
    run_records.clear_stale_results(out, "mine")
    assert sorted(p.name for p in (out / ".run").glob("result-*.json")) == ["result-mine.json"]


# ── tab summary rule (pure) ──────────────────────────────────────────────────

@pytest.mark.parametrize("steps,failed_at,want", [
    (["COMPLETED", "COMPLETED"], None, "COMPLETED"),
    (["COMPLETED", "FAILED"], "s2", "FAILED"),
    (["COMPLETED", "CANCELLED"], "s2", "CANCELLED"),       # the user's cancel is not a failure (N22)
    (["FAILED", "CANCELLED"], "s1", "FAILED"),
    (["COMPLETED", "INTERRUPTED"], "s2", "INTERRUPTED"),     # the backend stopped it (L3 §2.3)
    (["INTERRUPTED", "FAILED"], "s1", "FAILED"),
    (["COMPLETED"], "s9", "FAILED"),
    (["COMPLETED", "SKIPPED"], None, "FAILED"),
])
def test_aggregate_tab_status_table(steps, failed_at, want) -> None:
    assert aggregate_tab_status(steps, failed_at=failed_at) == want


def test_recovered_tab_verdict_marks_unstarted_steps_skipped() -> None:
    manifest = {"steps": [{"step_id": "a", "status": "COMPLETED", "node_id": "n1"},
                          {"step_id": "b", "status": "PENDING"}]}
    status, steps = recovered_tab_verdict(manifest, {"n1": ("COMPLETED", None)})
    assert status == "INTERRUPTED"                 # interrupted, not failed (L3 §2.3)
    assert [s["status"] for s in steps] == ["COMPLETED", "SKIPPED"]
    assert recovered_tab_verdict(None, {})[0] == "INTERRUPTED"
    ok = recovered_tab_verdict({"steps": [{"step_id": "a", "status": "RUNNING", "node_id": "n1"}]},
                               {"n1": ("COMPLETED", None)})
    assert ok[0] == "COMPLETED"                 # the node says finished, the manifest was stale


# ── B2: two-step plan, first step done, second never started ────────────────

@pytest.mark.asyncio
async def test_b2_first_step_done_second_not_started_is_lost(
    manager: JobManager, store: JobStore, tmp_path: Path,
) -> None:
    out = tmp_path / "n2"
    await _node(store, "n2", out)
    (out / "step1.out").write_text("x")           # step 1 finished and left its file
    (out / ".run").mkdir()
    (out / ".run" / "status.json").write_text(json.dumps({"status": "RUNNING"}))
    await manager.recover_jobs()
    n = await store.get_node("n2")
    assert n is not None and (n.status, n.error_code) == ("FAILED", "LOST")


# ── B3: record written, closing never ran ────────────────────────────────────

@pytest.mark.asyncio
async def test_b3_record_written_before_finishing_matches_the_normal_path(
    manager: JobManager, store: JobStore, svc: _Svc, tmp_path: Path,
) -> None:
    meta = {"analysis": {"metrics": [{"id": "prsm_count", "value": 42}]},
            "execution": {"binary": "/bin/x", "facts": {"a": 1}}}
    # the normal path
    live_out = tmp_path / "live"
    live_out.mkdir()          # the runner makes the directory; the fake handle does not
    handle = _Handle(_result(live_out, "run-live", metadata=meta))
    svc.handles["toppic"] = handle
    ref = await manager.submit_step(
        tool="toppic", input_specs=[InputSpec(path="/x.msalign", input_type=InputType.PRIMARY, name="m")],
        output_dir=str(live_out), params={"k": 1}, thread_id=TH)
    handle.complete()
    await asyncio.sleep(0.2)
    # the same result, recovered from its record after a restart
    rec_out = tmp_path / "rec"
    await _node(store, "rec", rec_out, run_id="run-rec")
    _write_record(rec_out, _result(rec_out, "run-rec", metadata=meta))
    await manager.recover_jobs()

    live = await store.get_node(ref.node_id)
    rec = await store.get_node("rec")
    assert live is not None and rec is not None
    assert (rec.status, rec.exit_code, rec.error_code) == (live.status, live.exit_code, live.error_code) == ("COMPLETED", 0, None)
    assert rec.metadata.get("analysis") == live.metadata.get("analysis")
    assert [Path(f).name for f in rec.output_files] == [Path(f).name for f in live.output_files]
    # node_runs, run records, RO-Crate: both have them
    for out in (live_out, rec_out):
        assert (out / ".run" / "status.json").exists()
        assert json.loads((out / ".run" / "status.json").read_text())["status"] == "COMPLETED"
        assert (out / "ro-crate-metadata.json").exists()
    rec_runs = await store.list_node_runs("rec")
    assert [r.status for r in rec_runs] in ([], ["COMPLETED"])   # a node submitted outside submit_step has none
    live_runs = await store.list_node_runs(ref.node_id)
    assert live_runs and live_runs[-1].status == "COMPLETED"
    # nothing was left registered, and a restart did not start downstream work
    assert await store.get_active_run("rec") is None and await store.get_active_run(ref.node_id) is None


@pytest.mark.asyncio
async def test_recovery_mirrors_into_node_runs_and_does_not_submit_downstream(
    manager: JobManager, store: JobStore, tmp_path: Path,
) -> None:
    out = tmp_path / "n"
    await _node(store, "n", out, run_id="run-n")
    await store.insert_node_run(__import__("topdown_agent.runtime.models", fromlist=["NodeRun"]).NodeRun(
        run_id="nr-n", node_id="n", version=1, params={"k": 1}, status="RUNNING",
        submitted_at="2026-01-01T00:00:00Z", output_dir=str(out)))
    # a DRAFT child that a normal finish would submit
    await store.insert_node(NodeFact(node_id="kid", root_id="r1", parent_node_id="n", job_group_id=None,
                                     tool="toppic", params={}, status="DRAFT"))
    _write_record(out, _result(out, "run-n"))
    await manager.recover_jobs()
    assert (await store.get_node("n")).status == "COMPLETED"            # type: ignore[union-attr]
    assert [r.status for r in await store.list_node_runs("n")] == ["COMPLETED"]   # N21
    assert (await store.get_node("kid")).status == "DRAFT"              # type: ignore[union-attr]



# ── finishing without the run ledger ────────────────────────────────────────

async def _generation(store: JobStore) -> int:
    sql = "SELECT tree_generation FROM lineage_roots WHERE root_id = 'r1'"
    async with store.read() as db, db.execute(sql) as cur:
        return (await cur.fetchone())[0]


async def _boom(*a, **k) -> None:
    raise sqlite3.OperationalError("disk I/O error")


@pytest.mark.asyncio
@pytest.mark.parametrize("breaks", [None, "_mirror_latest_run_locked",
                                    "_bump_tree_generation_for_node_locked"])
async def test_finalize_node_atomic_without_outcome(
    store: JobStore, tmp_path: Path, monkeypatch, breaks: str | None,
) -> None:
    """The finish takes no experience row and needs no run_outcomes table. The node, its
    latest run row, its registration and the tree generation change together; a step that
    fails leaves all four as they were."""
    assert "outcome" not in inspect.signature(JobStore.finalize_node).parameters
    out = tmp_path / "n"
    run_id = await _node(store, "n", out)
    await store.insert_node_run(NodeRun(
        run_id="nr-n", node_id="n", version=1, params={"k": 1}, status="RUNNING",
        submitted_at="2026-01-01T00:00:00Z", output_dir=str(out)))
    before = await _generation(store)

    if breaks is None:
        assert await store.finalize_node(
            "n", _result(out, run_id), expected_run_id=run_id, mirror_run=True) is True
        want = ("COMPLETED", ["COMPLETED"], False, before + 1)
    else:
        module, name = {
            "_mirror_latest_run_locked": (node_runs, "mirror_latest_run"),
            "_bump_tree_generation_for_node_locked": (lineage, "bump_tree_generation_for_node"),
        }[breaks]
        monkeypatch.setattr(module, name, _boom)
        with pytest.raises(sqlite3.OperationalError):
            await store.finalize_node(
                "n", _result(out, run_id), expected_run_id=run_id, mirror_run=True)
        want = ("RUNNING", ["RUNNING"], True, before)

    node = await store.get_node("n")
    assert node is not None
    got = (node.status, [r.status for r in await store.list_node_runs("n")],
           await store.get_active_run("n") is not None, await _generation(store))
    assert got == want


@pytest.mark.asyncio
async def test_a_completed_run_with_metrics_finishes_without_the_run_ledger(
    manager: JobManager, store: JobStore, tmp_path: Path,
) -> None:
    """The live finish of a run that reports metrics writes nothing outside the node's own
    tables, so a database without run_outcomes does not roll it back."""
    out = tmp_path / "n"
    run_id = await _node(store, "n", out)
    meta = {"analysis": {"metrics": [{"id": "prsm_count", "value": 42}]}}
    assert await manager._finalize_node("n", _result(out, run_id, metadata=meta),
                                        expected_run_id=run_id) is True
    node = await store.get_node("n")
    assert node is not None and node.status == "COMPLETED"
    assert node.metadata.get("analysis") == meta["analysis"]
    assert await store.get_active_run("n") is None


# ── B4: watcher dead, process alive (real child process) ────────────────────

@pytest.mark.asyncio
async def test_b4_watcher_dead_process_alive_is_ended_and_lost(
    manager: JobManager, store: JobStore, tmp_path: Path, process_layer,
) -> None:
    sp = await process_layer()
    ident = sp.ident
    out = tmp_path / "n4"
    run_id = await _node(store, "n4", out)
    assert await store.set_active_run_identity("n4", run_id, ident)
    _write_complete_outputs(out)

    async def _done() -> None:
        return
    t = asyncio.ensure_future(_done())
    await asyncio.sleep(0)
    manager._watchers["n4"] = t

    report = await manager.reconcile_orphans()

    assert "n4" in report.lost
    n = await store.get_node("n4")
    assert n is not None and (n.status, n.error_code) == ("FAILED", "LOST")
    assert "已按身份核对后终止" in (n.error_message or "")
    sp.wait_gone()
    assert await store.get_active_run("n4") is None             # gone, so the row goes


def _write_complete_outputs(out: Path) -> None:
    (out / "x_toppic_prsm.tsv").write_text("x")
    (out / "x_toppic_proteoform.tsv").write_text("x")


@pytest.mark.asyncio
async def test_b4_reused_pid_is_not_ended(
    manager: JobManager, store: JobStore, tmp_path: Path, process_layer,
) -> None:
    """The identity is not the process's: same pid, another creation time."""
    sp = await process_layer()
    ident = sp.ident
    out = tmp_path / "n"
    run_id = await _node(store, "n", out)
    await store.set_active_run_identity("n", run_id, {**ident, "tool_ctime": ident["tool_ctime"] - 3600})
    await manager.recover_jobs()
    assert sp.alive()                                           # still running
    n = await store.get_node("n")
    assert n is not None and n.error_code == "LOST"        # identity does not match: not ours, not touched


@pytest.mark.asyncio
async def test_no_process_layer_means_nothing_is_ended(
    manager: JobManager, store: JobStore, tmp_path: Path, monkeypatch,
) -> None:
    """Until identities can be checked: an identity is "cannot verify", nothing is
    terminated, the node still ends (LOST) and its row stays for the monitor."""
    import topdown_agent.platform_layer as pl
    monkeypatch.setattr(pl, "is_alive", None, raising=False)
    monkeypatch.setattr(pl, "terminate_residual", None, raising=False)
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        out = tmp_path / "n"
        run_id = await _node(store, "n", out)
        await store.set_active_run_identity("n", run_id, {"platform": "x", "pid": proc.pid, "ctime": 1.0})
        await manager.recover_jobs()
        assert proc.poll() is None
        n = await store.get_node("n")
        assert n is not None and n.error_code == "LOST" and "无法核对进程身份" in (n.error_message or "")
        assert await store.get_active_run("n") is not None
    finally:
        proc.kill()
        proc.wait()


# ── B5: submit and monitor at the same time ─────────────────────────────────

@pytest.mark.asyncio
async def test_b5_a_node_being_submitted_is_not_an_orphan(
    manager: JobManager, store: JobStore, svc: _Svc, tmp_path: Path,
) -> None:
    out = tmp_path / "n5"
    handle = _Handle(_result(out, "run-5"))
    svc.handles["toppic"] = handle
    svc.gate = asyncio.Event()                              # the submit hangs inside the service
    sub = asyncio.create_task(manager.submit_step(
        tool="toppic", input_specs=[InputSpec(path="/x.msalign", input_type=InputType.PRIMARY, name="m")],
        output_dir=str(out), params={}, thread_id=TH))
    for _ in range(50):
        await asyncio.sleep(0.02)
        if await store.list_non_terminal_nodes():
            break
    pending = await store.list_non_terminal_nodes()
    assert pending and pending[0].status == "PENDING"
    report = await manager.reconcile_orphans()
    assert not report.lost and not report.force_failed
    assert (await store.get_node(pending[0].node_id)).status == "PENDING"      # type: ignore[union-attr]
    svc.gate.set()
    ref = await sub
    assert (await store.get_node(ref.node_id)).status == "RUNNING"             # type: ignore[union-attr]
    handle.complete()
    await asyncio.sleep(0.2)


# ── B6: a stale callback of an earlier run ───────────────────────────────────

@pytest.mark.asyncio
async def test_b6_a_stale_callback_does_not_finish_the_newer_run(
    manager: JobManager, store: JobStore, tmp_path: Path,
) -> None:
    out = tmp_path / "n6"
    await _node(store, "n6", out, run_id="run-old")
    await store.update_node_running("n6", "run-new")        # the node was run again
    await store.upsert_active_run("n6", "run-new")
    old = _Handle(_result(out, "run-old"))
    await manager._finalizer(old)("n6", _result(out, "run-old"))
    n = await store.get_node("n6")
    assert n is not None and n.status == "RUNNING" and n.run_id == "run-new" and n.frozen_at is None
    assert await store.get_active_run("n6") is not None
    assert not (out / ".run" / "status.json").exists()


@pytest.mark.asyncio
async def test_identity_report_of_an_earlier_run_is_ignored(store: JobStore, tmp_path: Path) -> None:
    await _node(store, "n", tmp_path / "n", run_id="run-new")
    assert not await store.set_active_run_identity("n", "run-old", {"platform": "x", "pid": 1})
    assert (await store.get_active_run("n"))["identity"] is None            # type: ignore[index]


# ── B10: watcher error — never started vs supervision lost ──────────────────

@pytest.mark.asyncio
async def test_b10_watcher_error_before_start_is_a_plain_failure(
    manager: JobManager, store: JobStore, tmp_path: Path,
) -> None:
    out = tmp_path / "n"
    await _node(store, "n", out)
    await manager._on_watcher_error("n", RuntimeError("spawn exploded"))
    n = await store.get_node("n")
    assert n is not None and n.status == "FAILED" and n.error_code == "EXECUTION_ERROR"
    assert "spawn exploded" in (n.error_message or "")


@pytest.mark.asyncio
async def test_b10_watcher_error_after_start_ends_the_process_and_is_lost(
    manager: JobManager, store: JobStore, tmp_path: Path, process_layer,
) -> None:
    sp = await process_layer()
    ident = sp.ident
    out = tmp_path / "n"
    run_id = await _node(store, "n", out)
    manager._active_handles["n"] = _Handle(_result(out, run_id), identity=ident)
    await manager._on_watcher_error("n", RuntimeError("watcher blew up"))
    n = await store.get_node("n")
    assert n is not None and (n.status, n.error_code) == ("FAILED", "LOST")
    assert "watcher blew up" in (n.error_message or "")
    sp.wait_gone()
    assert "n" not in manager._active_handles


@pytest.mark.asyncio
async def test_b10_watcher_error_after_the_run_finished_uses_its_record(
    manager: JobManager, store: JobStore, tmp_path: Path,
) -> None:
    """The run was done and recorded; the watcher then failed (say the database
    was busy): the record decides, not a failure."""
    out = tmp_path / "n"
    run_id = await _node(store, "n", out)
    _write_record(out, _result(out, run_id))
    await manager._on_watcher_error("n", RuntimeError("db busy"))
    assert (await store.get_node("n")).status == "COMPLETED"                  # type: ignore[union-attr]


# ── B11: finished in the database, files not booked ─────────────────────────

@pytest.mark.asyncio
async def test_b11_frozen_but_unbooked_node_is_booked_at_next_start(
    manager: JobManager, store: JobStore, tmp_path: Path,
) -> None:
    out = tmp_path / "n"
    await _node(store, "n", out, run_id="run-n", group="g", step="s1")
    base = out.parent
    (base / ".run").mkdir(exist_ok=True)
    (base / ".run" / "run.json").write_text(json.dumps(
        {"job_group_id": "g", "steps": [{"step_id": "s1", "tool": "toppic", "status": "PENDING"}]}))
    # the process died right after this transaction: node frozen, files not written
    assert await store.finalize_node("n", _result(out, "run-n"), expected_run_id="run-n",
                                     mirror_run=True, keep_active_run=True)
    assert not (out / ".run" / "status.json").exists()
    assert await store.get_active_run("n") is not None

    await manager.recover_jobs()

    assert json.loads((out / ".run" / "status.json").read_text())["status"] == "COMPLETED"
    step = json.loads((base / ".run" / "run.json").read_text())["steps"][0]
    assert step["status"] == "COMPLETED" and step["node_id"] == "n"
    assert await store.get_active_run("n") is None
    await manager.recover_jobs()                     # replaying changes nothing
    assert (await store.get_node("n")).status == "COMPLETED"                  # type: ignore[union-attr]


# ── DEC-012d ─────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_d6_startup_recovery_and_monitor_do_not_double_close(
    manager: JobManager, store: JobStore, tmp_path: Path,
) -> None:
    for i in range(5):
        await _node(store, f"n{i}", tmp_path / f"n{i}")
    a, b = await asyncio.gather(manager.recover_jobs(), manager.reconcile_orphans())
    assert sorted(a.lost + b.lost) == [f"n{i}" for i in range(5)]


@pytest.mark.asyncio
async def test_d7_only_the_recorded_run_id_finds_a_record(
    manager: JobManager, store: JobStore, tmp_path: Path,
) -> None:
    out = tmp_path / "n"
    await _node(store, "n", out, status="PENDING")           # no run id in the database
    _write_record(out, _result(out, "some-other-run"))
    await manager.recover_jobs()
    n = await store.get_node("n")
    assert n is not None and (n.status, n.error_code) == ("FAILED", "LOST")


@pytest.mark.asyncio
async def test_d8_cancel_pending_at_restart_is_cancelled_not_lost(
    manager: JobManager, store: JobStore, tmp_path: Path,
) -> None:
    await _node(store, "n", tmp_path / "n", status="CANCEL_REQUESTED")
    await manager.recover_jobs()
    n = await store.get_node("n")
    assert n is not None and n.status == "CANCELLED"
    assert "后端重启时取消尚未完成" in (n.error_message or "")


@pytest.mark.asyncio
async def test_d9_a_damaged_record_is_lost_and_says_so(
    manager: JobManager, store: JobStore, tmp_path: Path,
) -> None:
    out = tmp_path / "n"
    run_id = await _node(store, "n", out)
    run_records.result_record_path(out, run_id).parent.mkdir(parents=True, exist_ok=True)
    run_records.result_record_path(out, run_id).write_text("")
    await manager.recover_jobs()
    n = await store.get_node("n")
    assert n is not None and n.error_code == "LOST" and "判定记录已损坏" in (n.error_message or "")


@pytest.mark.asyncio
async def test_d10_row_of_a_finished_node_is_swept_while_its_process_lives(
    manager: JobManager, store: JobStore, tmp_path: Path, process_layer,
) -> None:
    sp = await process_layer()
    ident = sp.ident
    out = tmp_path / "n"
    run_id = await _node(store, "n", out)
    await store.set_active_run_identity("n", run_id, ident)
    await store.finalize_node("n", _result(out, run_id), keep_active_run=True)     # finished, row kept
    assert sp.alive()
    await manager.reconcile_orphans()
    sp.wait_gone()
    assert await store.get_active_run("n") is None


@pytest.mark.asyncio
async def test_d11_another_live_backend_is_not_overridden(
    manager: JobManager, store: JobStore, tmp_path: Path, process_layer,
) -> None:
    owner_p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"])   # the other backend
    owner = owner_p
    owner_ident = {"ctime": psutil.Process(owner_p.pid).create_time()}
    worker = await process_layer()
    worker_ident = worker.ident
    out = tmp_path / "n"
    run_id = await _node(store, "n", out)
    await store.upsert_active_run("n", run_id, owner_pid=owner.pid, owner_ctime=owner_ident["ctime"])
    await store.set_active_run_identity("n", run_id, worker_ident)
    await manager.recover_jobs()
    assert worker.alive() and (await store.get_node("n")).status == "RUNNING"   # type: ignore[union-attr]
    owner.kill()
    owner.wait()
    await manager.recover_jobs()                            # now the owner is gone
    worker.wait_gone()
    assert (await store.get_node("n")).error_code == "LOST"                            # type: ignore[union-attr]


@pytest.mark.asyncio
async def test_lost_keeps_params_output_dir_and_start(
    manager: JobManager, store: JobStore, tmp_path: Path,
) -> None:
    out = tmp_path / "n"
    await _node(store, "n", out)
    before = await store.get_node("n")
    await manager.recover_jobs()
    after = await store.get_node("n")
    assert before is not None and after is not None
    assert after.params == {"k": 1} and after.output_dir == str(out)
    assert after.started_at == before.started_at and after.exit_code is None


# ── B12: prompt and digest ───────────────────────────────────────────────────

def test_b12_prompt_and_digest_text() -> None:
    root = Path(__file__).resolve().parents[2] / "topdown_agent"
    for rel in ("agent/prompts.py", "agent/adapter.py", "runtime/tree_builder.py"):
        assert "export_job_context" not in (root / rel).read_text(encoding="utf-8"), rel
    prompts = (root / "agent/prompts.py").read_text(encoding="utf-8")
    assert "detach_reason" not in prompts and "DETACHED" not in prompts and "LOST" in prompts and "后端重启" in prompts
    assert "该步中途失败、已脱离谱系" not in prompts            # the old, wrong cause


def test_concise_error_lost_carries_no_detach_reason() -> None:
    from topdown_agent.runtime.tree_builder import concise_error
    n = NodeFact(node_id="n", root_id="r", parent_node_id=None, job_group_id=None, tool="toppic",
                 params={}, status="FAILED", error_code="LOST")
    ce = concise_error(n)
    assert "detach_reason" not in ce and ce["error_code"] == "LOST"


# ── DEC-012d §13: the record comes after facts and analysis (real runner) ───

@pytest.mark.asyncio
async def test_d13_runner_writes_the_record_last_with_facts_and_removes_stale_ones(tmp_path: Path) -> None:
    from topdown_agent.service.models import ToolServiceConfig
    from topdown_agent.service.runner import run_tool_process
    from topdown_agent.service.specs import OutputDecl, ToolSpec
    out = tmp_path / "node"
    run_records.write_result_record(out, "an-earlier-run", dataclasses.asdict(_result(out, "an-earlier-run")))
    spec = ToolSpec(
        name="claimtest", default_binary="/usr/bin/python3", version="0", supported_input_extensions=(),
        param_defs={}, expected_output_patterns=("*.out",),
        build_command=lambda p, i, o: ["python3", "-c", "open('a.out','w').write('x')"],
        hooks={"parse_progress": lambda *a: None, "validate_inputs": lambda i, p: None},
        outputs=(OutputDecl("*.out", required=True),))
    res = await run_tool_process(spec, (), out, {"binary_path": "/usr/bin/python3", "run_id": "run-d13"},
                                 ToolServiceConfig())
    assert res.status == "completed"
    state, rec, _ = run_records.read_result_record(out, "run-d13")
    assert state == "ok" and rec is not None
    assert rec["status"] == "completed" and rec["output_files"] == list(res.output_files)
    assert "execution" in rec["metadata"] and "facts" in rec["metadata"]["execution"]   # facts are in
    assert [p.name for p in (out / ".run").glob("result-*.json")] == ["result-run-d13.json"]


# ── a record made by the kill itself is not a finished run ──────────────────

@pytest.mark.asyncio
async def test_a_record_written_after_the_close_out_ended_the_process_is_ignored(
    manager: JobManager, store: JobStore, tmp_path: Path, process_layer,
) -> None:
    """The watcher died but the runner task lives: ending its tool makes the runner
    write a "failed, killed" record. That is the close-out's own doing, not the run
    finishing — the node is LOST."""
    sp = await process_layer()
    ident = sp.ident
    out = tmp_path / "n"
    run_id = await _node(store, "n", out)
    await store.set_active_run_identity("n", run_id, ident)
    late = _result(out, run_id)
    _write_record(out, dataclasses.replace(late, finished_at="2999-01-01T00:00:00+00:00"))
    await manager.recover_jobs()
    n = await store.get_node("n")
    assert n is not None and (n.status, n.error_code) == ("FAILED", "LOST")
    sp.wait_gone()


@pytest.mark.asyncio
async def test_a_record_written_before_the_process_was_ended_is_used(
    manager: JobManager, store: JobStore, tmp_path: Path, process_layer,
) -> None:
    """The run finished and recorded in the instant before the close-out ended the
    (just exiting) process: the record decides."""
    sp = await process_layer()
    ident = sp.ident
    out = tmp_path / "n"
    run_id = await _node(store, "n", out)
    await store.set_active_run_identity("n", run_id, ident)
    _write_record(out, _result(out, run_id))                  # finished_at 2026-01-01
    await manager.recover_jobs()
    assert (await store.get_node("n")).status == "COMPLETED"                  # type: ignore[union-attr]
    sp.wait_gone()
