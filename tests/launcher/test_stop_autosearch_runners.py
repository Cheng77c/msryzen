"""Tests for stopping detached AutoSearch runners during ``msryzen stop``."""
from __future__ import annotations

import asyncio
import contextlib
import io
import json
import logging
import sqlite3
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import pytest

from tests.helpers.state import seed_thread
from tests.launcher.conftest import FakeClock, FakeProcessRunner, make_fake_runtime, make_test_paths
from topdown_agent.db import bootstrap
from topdown_agent.launcher.autosearch_stop import (
    ActiveAutoSearchRun,
    MarkOutcome,
    RealAutoSearchRunnerOps,
    SQLiteAutoSearchRunsSource,
    _load_workspace_maps,
    stop_autosearch_runners,
)
from topdown_agent.launcher.commands import CommandDeps, cmd_stop
from topdown_agent.launcher.state import SupervisorPhase
from topdown_agent.launcher.supervisor import SupervisorController, SupervisorDeps
from topdown_agent.platform_layer import file_lock, launcher_posix, process_ops, supervisor
from topdown_agent.runtime import backend_lock, run_table
from topdown_agent.runtime.experimentalist import runner_proc, runner_terminate
from topdown_agent.runtime.experimentalist.runner_proc import (
    RunnerTerminationResult,
    terminate_verified_runner,
)
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore
from topdown_agent.runtime.store import JobStore


@dataclass
class FakeAutoSearchRunsSource:
    """In-memory single source of truth for active AutoSearch runs."""

    runs: list[ActiveAutoSearchRun] = field(default_factory=list)
    marked: list[tuple[str, str]] = field(default_factory=list)
    mark_outcomes: dict[str, MarkOutcome] = field(default_factory=dict)

    @contextlib.contextmanager
    def hold_session(self, state_dir: Path) -> Iterator[None]:
        del state_dir
        yield

    def list_active(self, state_dir: Path) -> Sequence[ActiveAutoSearchRun]:
        del state_dir
        return tuple(self.runs)

    def mark_stopped_batch(
        self,
        state_dir: Path,
        items: Sequence[tuple[ActiveAutoSearchRun, str]],
    ) -> dict[str, MarkOutcome]:
        del state_dir
        out: dict[str, MarkOutcome] = {}
        for run, reason in items:
            self.marked.append((run.run_id, reason))
            out[run.run_id] = self.mark_outcomes.get(run.run_id, MarkOutcome(marked=True, observed_state="INTERRUPTED"))
        return out


@dataclass
class FakeAutoSearchRunnerOps:
    """Deterministic fake runner termination returning scripted outcomes per outputs_dir."""

    outcomes: dict[Path, RunnerTerminationResult] = field(default_factory=dict)
    calls: list[tuple[Path, tuple[Path, ...]]] = field(default_factory=list)

    def terminate_runner(
        self,
        outputs_dir: Path,
        anchors: tuple[Path, ...],
    ) -> RunnerTerminationResult:
        self.calls.append((outputs_dir, anchors))
        return self.outcomes.get(
            outputs_dir,
            RunnerTerminationResult(status="skipped", pid=None, reason="unexpected_outputs_dir"),
        )


def _start_fake_instance(
    tmp_path: Path,
    runner: FakeProcessRunner,
    clock: FakeClock,
) -> tuple[SupervisorController, Path]:
    paths = make_test_paths(tmp_path)
    runtime = make_fake_runtime(paths.data_dir)
    workspace = tmp_path / "ws"
    workspace.mkdir(exist_ok=True)
    deps = SupervisorDeps(
        runner=runner,
        port_probe=lambda _p: True,
        clock=clock,
        sleep_fn=clock.sleep,
        token_factory=lambda: "fixed-token",
        probe_viewer=lambda _p: True,
        probe_backend=lambda _p: True,
        probe_frontend=lambda _p, _t: True,
        home=tmp_path / "home",
        username="tester",
        service_start_timeout=5.0,
        stop_grace_seconds=1.0,
        poll_interval=0.1,
    )
    ctrl = SupervisorController(runtime, paths, workspace, deps=deps)
    status = ctrl.start_all()
    assert status.phase is SupervisorPhase.RUNNING
    return ctrl, workspace


def test_active_verified_runner_terminated_and_run_marked(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = FakeProcessRunner()
    clock = FakeClock()
    ctrl, workspace = _start_fake_instance(tmp_path, runner, clock)
    status = ctrl._status
    assert status is not None
    sup_ident = status.supervisor_identity()
    runner.register_identity(sup_ident)

    orig_signal = runner.signal_process

    def _signal_and_exit(identity: launcher_posix.ProcessIdentity, sig_name: str) -> bool:
        ok = orig_signal(identity, sig_name)
        if identity.pid == sup_ident.pid and sig_name == "SIGTERM":
            runner.live_identities.pop(sup_ident.pid, None)
        return ok

    monkeypatch.setattr(runner, "signal_process", _signal_and_exit)

    run_dir = workspace / ".msryzen" / "runs" / "as-live-1"
    runs_source = FakeAutoSearchRunsSource(
        runs=[
            ActiveAutoSearchRun(
                run_id="as-live-1",
                thread_id="thread-1",
                state="RUNNING",
                outputs_dir=run_dir,
                workspace_anchors=(workspace,),
            )
        ]
    )
    runner_ops = FakeAutoSearchRunnerOps(
        outcomes={run_dir: RunnerTerminationResult(status="stopped", pid=41234, reason="sigterm")}
    )
    out, err = io.StringIO(), io.StringIO()
    with caplog.at_level(logging.INFO):
        rc = cmd_stop(
            ctrl.paths,
            deps=CommandDeps(
                runner=runner,
                clock=clock,
                sleep_fn=clock.sleep,
                out=out,
                err=err,
                autosearch_runs=runs_source,
                autosearch_ops=runner_ops,
            ),
        )

    assert rc == 0
    assert runner_ops.calls == [(run_dir, (workspace,))]
    assert runs_source.marked == [("as-live-1", "BACKEND_SHUTDOWN")]
    lines = out.getvalue().splitlines()
    assert any("as-live-1" in line and "41234" in line and "Stopped" in line for line in lines)
    assert lines[-1] == "MSRyzen stopped."
    assert err.getvalue() == ""
    assert "run_id=as-live-1" in caplog.text


def test_pid_reused_by_unrelated_process_not_killed_and_skipped(tmp_path: Path) -> None:
    runner = FakeProcessRunner()
    clock = FakeClock()
    ctrl, workspace = _start_fake_instance(tmp_path, runner, clock)
    run_dir = workspace / ".msryzen" / "runs" / "as-reused"
    runs_source = FakeAutoSearchRunsSource(
        runs=[
            ActiveAutoSearchRun(
                run_id="as-reused",
                thread_id="thread-2",
                state="RUNNING",
                outputs_dir=run_dir,
                workspace_anchors=(workspace,),
            )
        ]
    )
    runner_ops = FakeAutoSearchRunnerOps(
        outcomes={run_dir: RunnerTerminationResult(status="skipped", pid=55555, reason="identity_mismatch")}
    )
    out = io.StringIO()
    rc = cmd_stop(
        ctrl.paths,
        deps=CommandDeps(
            runner=runner,
            clock=clock,
            sleep_fn=clock.sleep,
            out=out,
            autosearch_runs=runs_source,
            autosearch_ops=runner_ops,
        ),
    )

    assert rc == 0
    assert runner_ops.calls == [(run_dir, (workspace,))]
    assert runs_source.marked == []
    assert 55555 not in runner.terminated_order
    lines = out.getvalue().splitlines()
    assert any("Skipped" in line and "as-reused" in line and "55555" in line for line in lines)
    assert lines[-1] == "MSRyzen stopped."


def test_no_active_runs_keeps_stop_output_unchanged(tmp_path: Path) -> None:
    paths = make_test_paths(tmp_path)
    out_idle = io.StringIO()
    empty_runs = FakeAutoSearchRunsSource(runs=[])
    ops = FakeAutoSearchRunnerOps()

    rc_idle = cmd_stop(
        paths,
        deps=CommandDeps(
            runner=FakeProcessRunner(),
            out=out_idle,
            autosearch_runs=empty_runs,
            autosearch_ops=ops,
        ),
    )
    assert rc_idle == 0
    assert out_idle.getvalue() == "MSRyzen is not running.\n"
    assert ops.calls == []

    runner = FakeProcessRunner()
    clock = FakeClock()
    ctrl, _ = _start_fake_instance(tmp_path, runner, clock)
    out_running = io.StringIO()
    rc_running = cmd_stop(
        ctrl.paths,
        deps=CommandDeps(
            runner=runner,
            clock=clock,
            sleep_fn=clock.sleep,
            out=out_running,
            autosearch_runs=empty_runs,
            autosearch_ops=ops,
        ),
    )
    assert rc_running == 0
    assert out_running.getvalue() == "MSRyzen stopped.\n"
    assert ops.calls == []


def test_supervisor_already_dead_still_stops_detached_runners(tmp_path: Path) -> None:
    paths = make_test_paths(tmp_path)
    workspace = tmp_path / "ws"
    workspace.mkdir()
    run_dir = workspace / ".msryzen" / "runs" / "as-orphan"
    runs_source = FakeAutoSearchRunsSource(
        runs=[
            ActiveAutoSearchRun(
                run_id="as-orphan",
                thread_id="thread-3",
                state="CREATED",
                outputs_dir=run_dir,
                workspace_anchors=(workspace,),
            )
        ]
    )
    runner_ops = FakeAutoSearchRunnerOps(
        outcomes={run_dir: RunnerTerminationResult(status="stopped", pid=49999, reason="sigterm")}
    )
    out = io.StringIO()
    rc = cmd_stop(
        paths,
        deps=CommandDeps(
            runner=FakeProcessRunner(),
            out=out,
            autosearch_runs=runs_source,
            autosearch_ops=runner_ops,
        ),
    )

    assert rc == 0
    assert runner_ops.calls == [(run_dir, (workspace,))]
    assert runs_source.marked == [("as-orphan", "BACKEND_SHUTDOWN")]
    lines = out.getvalue().splitlines()
    assert any("Stopped" in line and "as-orphan" in line and "49999" in line for line in lines)
    assert lines[-1] == "MSRyzen stopped."


def test_runner_without_verified_workspace_anchor_skipped_fail_closed(tmp_path: Path) -> None:
    paths = make_test_paths(tmp_path)
    run_dir = tmp_path / "foreign" / "as-foreign"
    runs_source = FakeAutoSearchRunsSource(
        runs=[
            ActiveAutoSearchRun(
                run_id="as-foreign",
                thread_id="thread-x",
                state="RUNNING",
                outputs_dir=run_dir,
                workspace_anchors=(),
            )
        ]
    )
    runner_ops = FakeAutoSearchRunnerOps()
    out = io.StringIO()
    rc = cmd_stop(
        paths,
        deps=CommandDeps(
            runner=FakeProcessRunner(),
            out=out,
            autosearch_runs=runs_source,
            autosearch_ops=runner_ops,
        ),
    )

    assert rc == 0
    assert runner_ops.calls == []
    assert runs_source.marked == []
    lines = out.getvalue().splitlines()
    assert any("Skipped" in line and "as-foreign" in line and "unverified_workspace" in line for line in lines)


def test_already_dead_runner_marked_interrupted_without_signalling(tmp_path: Path) -> None:
    paths = make_test_paths(tmp_path)
    workspace = tmp_path / "ws"
    workspace.mkdir()
    run_dir = workspace / ".msryzen" / "runs" / "as-dead"
    runs_source = FakeAutoSearchRunsSource(
        runs=[
            ActiveAutoSearchRun(
                run_id="as-dead",
                thread_id="thread-4",
                state="RUNNING",
                outputs_dir=run_dir,
                workspace_anchors=(workspace,),
            )
        ]
    )
    runner_ops = FakeAutoSearchRunnerOps(
        outcomes={run_dir: RunnerTerminationResult(status="already_dead", pid=48888, reason="process_not_running")}
    )
    out = io.StringIO()
    rc = cmd_stop(
        paths,
        deps=CommandDeps(
            runner=FakeProcessRunner(),
            out=out,
            autosearch_runs=runs_source,
            autosearch_ops=runner_ops,
        ),
    )

    assert rc == 0
    assert runs_source.marked == [("as-dead", "dead_process")]
    assert "as-dead" in out.getvalue()


def test_sqlite_source_enumerates_marks_and_releases_backend_lock(tmp_path: Path) -> None:
    paths = make_test_paths(tmp_path)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    active_dir = workspace / ".msryzen" / "runs" / "as-active"
    queued_dir = workspace / ".msryzen" / "runs" / "as-queued"
    done_dir = workspace / ".msryzen" / "runs" / "as-done"
    for d in (active_dir, queued_dir, done_dir):
        d.mkdir(parents=True)

    async def _seed() -> None:
        db = await bootstrap.open_state(paths.state_dir)
        js = JobStore(db)
        try:
            await seed_thread(js, "t-1", workspace.resolve())
            exp = ExperimentalistStore(js)
            cfg = json.dumps({"run_id": "as-active"})
            await exp.insert_run("as-active", cfg, state="CREATED", thread_id="t-1", outputs_dir=str(active_dir))
            await exp.mark_started("as-active")
            await exp.insert_run(
                "as-queued", json.dumps({"run_id": "as-queued"}), state="CREATED",
                thread_id="t-1", outputs_dir=str(queued_dir),
            )
            await exp.insert_run(
                "as-done", json.dumps({"run_id": "as-done"}), state="CREATED",
                thread_id="t-1", outputs_dir=str(done_dir),
            )
            await exp.update_run_state("as-done", "COMPLETED", expected_state="CREATED", finished_at=True)
        finally:
            await js.close()
            backend_lock.release_data_dir(paths.state_dir)

    asyncio.run(_seed())
    assert not backend_lock.holds_data_dir(paths.state_dir)

    runner_ops = FakeAutoSearchRunnerOps(
        outcomes={
            active_dir.resolve(): RunnerTerminationResult(status="stopped", pid=31001, reason="sigterm"),
            queued_dir.resolve(): RunnerTerminationResult(status="stopped", pid=31002, reason="sigterm"),
        }
    )
    out = io.StringIO()
    rc = cmd_stop(
        paths,
        deps=CommandDeps(
            runner=FakeProcessRunner(),
            out=out,
            autosearch_ops=runner_ops,
        ),
    )

    assert rc == 0
    assert not backend_lock.holds_data_dir(paths.state_dir)
    assert {call[0].resolve() for call in runner_ops.calls} == {active_dir.resolve(), queued_dir.resolve()}

    async def _verify() -> tuple[dict[str, tuple[str, str | None]], dict[str, tuple[str, str | None]]]:
        db = await bootstrap.open_state(paths.state_dir)
        try:
            async with db.read() as conn:
                sweeps_rows = await (await conn.execute(
                    "SELECT run_id, state, interrupt_reason FROM sweep_runs"
                )).fetchall()
                runs_rows = await (await conn.execute(
                    "SELECT run_id, state, error_code FROM runs WHERE kind = 'autosearch'"
                )).fetchall()
            return (
                {str(r[0]): (str(r[1]), r[2]) for r in sweeps_rows},
                {str(r[0]): (str(r[1]), r[2]) for r in runs_rows},
            )
        finally:
            await db.close()
            backend_lock.release_data_dir(paths.state_dir)

    sweeps_state, runs_state = asyncio.run(_verify())
    assert sweeps_state["as-active"] == ("INTERRUPTED", "BACKEND_SHUTDOWN")
    assert sweeps_state["as-queued"] == ("INTERRUPTED", "BACKEND_SHUTDOWN")
    assert sweeps_state["as-done"] == ("COMPLETED", None)
    assert runs_state["as-active"] == ("INTERRUPTED", "BACKEND_SHUTDOWN")
    assert runs_state["as-queued"] == ("INTERRUPTED", "BACKEND_SHUTDOWN")
    assert runs_state["as-done"] == ("COMPLETED", None)


def test_sqlite_source_missing_db_returns_empty_without_creating_files(tmp_path: Path) -> None:
    paths = make_test_paths(tmp_path)
    source = SQLiteAutoSearchRunsSource()
    assert source.list_active(paths.state_dir) == ()
    assert not paths.state_dir.exists()


def test_terminate_verified_runner_grace_escalates_to_sigkill_with_injected_clock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = tmp_path / "run-grace"
    run_dir.mkdir()
    (run_dir / "config.yaml").write_text("run_id: run-grace\n", encoding="utf-8")
    (run_dir / "runner.pid").write_text("42424", encoding="ascii")

    sigterms: list[int] = []
    sigkills: list[tuple[int, bool]] = []
    clock = FakeClock()

    monkeypatch.setattr(process_ops, "pid_alive", lambda pid: pid == 42424)
    monkeypatch.setattr(process_ops, "process_group_id", lambda pid: 42424 if pid == 42424 else None)
    monkeypatch.setattr(supervisor, "_start_ticks", lambda pid: 999 if pid == 42424 else None)
    monkeypatch.setattr(
        "topdown_agent.runtime.experimentalist.runner_terminate._verified_runner_cmdline",
        lambda _out, pid: pid == 42424,
    )
    monkeypatch.setattr(process_ops, "terminate_process_group", lambda pgid: (sigterms.append(pgid), True)[1])
    monkeypatch.setattr(
        process_ops,
        "kill_process_group",
        lambda pid, *, leader_only=False: (sigkills.append((pid, leader_only)), True)[1],
    )

    from topdown_agent.service import beneath_io

    with beneath_io.anchor_scope(tmp_path):
        result = terminate_verified_runner(
            run_dir,
            grace_seconds=1.0,
            poll_interval=0.25,
            clock=clock,
            sleep_fn=clock.sleep,
        )

    assert result == RunnerTerminationResult(status="stopped", pid=42424, reason="sigkill")
    assert sigterms == [42424]
    assert sigkills == [(42424, True)]
    assert clock.sleeps


def test_terminate_verified_runner_windows_is_safe_noop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("topdown_agent.runtime.experimentalist.runner_terminate.IS_WINDOWS", True)
    result = terminate_verified_runner(tmp_path)
    assert result == RunnerTerminationResult(status="skipped", pid=None, reason="unsupported_platform")


def test_data_dir_locked_by_another_holder_skips_termination_and_warns(tmp_path: Path) -> None:
    paths = make_test_paths(tmp_path)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    active_dir = workspace / ".msryzen" / "runs" / "as-busy"
    active_dir.mkdir(parents=True)

    async def _seed() -> None:
        db = await bootstrap.open_state(paths.state_dir)
        js = JobStore(db)
        try:
            await seed_thread(js, "t-busy", workspace.resolve())
            exp = ExperimentalistStore(js)
            await exp.insert_run(
                "as-busy", json.dumps({"run_id": "as-busy"}), state="CREATED",
                thread_id="t-busy", outputs_dir=str(active_dir),
            )
            await exp.mark_started("as-busy")
        finally:
            await js.close()
            backend_lock.release_data_dir(paths.state_dir)

    asyncio.run(_seed())
    runner_ops = FakeAutoSearchRunnerOps(
        outcomes={active_dir.resolve(): RunnerTerminationResult(status="stopped", pid=32001, reason="sigterm")}
    )
    out, err = io.StringIO(), io.StringIO()
    with file_lock.exclusive(paths.state_dir / backend_lock.LOCK_NAME, timeout=1.0):
        rc = cmd_stop(
            paths,
            deps=CommandDeps(
                runner=FakeProcessRunner(),
                out=out,
                err=err,
                autosearch_ops=runner_ops,
            ),
        )

    assert rc == 0
    assert runner_ops.calls == []
    assert "Warning:" in err.getvalue()
    assert not backend_lock.holds_data_dir(paths.state_dir)


def test_awaiting_approval_sweep_and_needs_decision_run_transition_to_terminal(tmp_path: Path) -> None:
    paths = make_test_paths(tmp_path)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    run_dir = workspace / ".msryzen" / "runs" / "as-decision"
    run_dir.mkdir(parents=True)

    async def _seed() -> None:
        db = await bootstrap.open_state(paths.state_dir)
        js = JobStore(db)
        try:
            await seed_thread(js, "t-dec", workspace.resolve())
            exp = ExperimentalistStore(js)
            await exp.insert_run(
                "as-decision", json.dumps({"run_id": "as-decision"}), state="CREATED",
                thread_id="t-dec", outputs_dir=str(run_dir),
            )
            await exp.mark_started("as-decision")
            await exp.update_run_state("as-decision", "AWAITING_APPROVAL", expected_state="RUNNING")
        finally:
            await js.close()
            backend_lock.release_data_dir(paths.state_dir)

    asyncio.run(_seed())
    runner_ops = FakeAutoSearchRunnerOps(
        outcomes={run_dir.resolve(): RunnerTerminationResult(status="stopped", pid=33001, reason="sigterm")}
    )
    records = stop_autosearch_runners(paths.state_dir, runner_ops=runner_ops)
    assert len(records) == 1
    assert records[0].status == "stopped"
    assert records[0].marked is True

    async def _read_states() -> tuple[str, str]:
        db = await bootstrap.open_state(paths.state_dir)
        try:
            async with db.read() as conn:
                sw = await (await conn.execute(
                    "SELECT state FROM sweep_runs WHERE run_id = ?", ("as-decision",)
                )).fetchone()
                rn = await (await conn.execute(
                    "SELECT state FROM runs WHERE run_id = ?", ("as-decision",)
                )).fetchone()
            assert sw is not None and rn is not None
            return str(sw[0]), str(rn[0])
        finally:
            await db.close()
            backend_lock.release_data_dir(paths.state_dir)

    sweep_state, run_state = asyncio.run(_read_states())
    assert sweep_state == "ABORTED"
    assert run_state == "FAILED"


def test_cancel_requested_orphan_run_transitions_to_cancelled(tmp_path: Path) -> None:
    paths = make_test_paths(tmp_path)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    run_dir = workspace / ".msryzen" / "runs" / "as-cancel-orphan"
    run_dir.mkdir(parents=True)

    async def _seed() -> None:
        db = await bootstrap.open_state(paths.state_dir)
        js = JobStore(db)
        try:
            await seed_thread(js, "t-can", workspace.resolve())
            async with js.transaction() as tx:
                await run_table.insert_run(
                    tx,
                    run_id="as-cancel-orphan",
                    thread_id="t-can",
                    kind="autosearch",
                    state=run_table.QUEUED,
                    metadata={"outputs_dir": str(run_dir)},
                )
                await run_table.apply_transition(
                    tx, "as-cancel-orphan", run_table.CANCEL_REQUESTED, expect=run_table.QUEUED, reason="user",
                )
        finally:
            await js.close()
            backend_lock.release_data_dir(paths.state_dir)

    asyncio.run(_seed())
    runner_ops = FakeAutoSearchRunnerOps(
        outcomes={run_dir: RunnerTerminationResult(status="stopped", pid=33002, reason="sigterm")}
    )
    records = stop_autosearch_runners(paths.state_dir, runner_ops=runner_ops)
    assert len(records) == 1
    assert records[0].status == "stopped"
    assert records[0].marked is True

    async def _read_state() -> str:
        db = await bootstrap.open_state(paths.state_dir)
        try:
            async with db.read() as conn:
                rn = await (await conn.execute(
                    "SELECT state FROM runs WHERE run_id = ?", ("as-cancel-orphan",)
                )).fetchone()
            assert rn is not None
            return str(rn[0])
        finally:
            await db.close()
            backend_lock.release_data_dir(paths.state_dir)

    assert asyncio.run(_read_state()) == "CANCELLED"


def test_unupdated_run_state_reports_marked_false_with_observed_state(tmp_path: Path) -> None:
    paths = make_test_paths(tmp_path)
    workspace = tmp_path / "ws"
    workspace.mkdir()
    run_dir = workspace / ".msryzen" / "runs" / "as-stuck"
    runs_source = FakeAutoSearchRunsSource(
        runs=[
            ActiveAutoSearchRun(
                run_id="as-stuck",
                thread_id="t-stuck",
                state="RUNNING",
                outputs_dir=run_dir,
                workspace_anchors=(workspace,),
            )
        ],
        mark_outcomes={"as-stuck": MarkOutcome(marked=False, observed_state="NEEDS_DECISION")},
    )
    runner_ops = FakeAutoSearchRunnerOps(
        outcomes={run_dir: RunnerTerminationResult(status="stopped", pid=33003, reason="sigterm")}
    )
    out = io.StringIO()
    rc = cmd_stop(
        paths,
        deps=CommandDeps(
            runner=FakeProcessRunner(),
            out=out,
            autosearch_runs=runs_source,
            autosearch_ops=runner_ops,
        ),
    )

    assert rc == 0
    assert "run state not updated (NEEDS_DECISION)" in out.getvalue()


def _patch_fake_proc_layer(
    monkeypatch: pytest.MonkeyPatch,
    *,
    pid: int,
    pgid: int,
    cmdline: bytes,
) -> tuple[list[int], list[tuple[int, bool]]]:
    sigterms: list[int] = []
    sigkills: list[tuple[int, bool]] = []
    monkeypatch.setattr(process_ops, "pid_alive", lambda p: p == pid)
    monkeypatch.setattr(runner_proc, "_is_zombie_pid", lambda _p: False)
    monkeypatch.setattr(process_ops, "process_group_id", lambda p: pgid if p == pid else None)
    monkeypatch.setattr(supervisor, "_start_ticks", lambda p: 777 if p == pid else None)
    monkeypatch.setattr(runner_terminate, "_read_cmdline_bytes", lambda p: cmdline if p == pid else None)
    monkeypatch.setattr(process_ops, "terminate_process_group", lambda g: (sigterms.append(g), True)[1])
    monkeypatch.setattr(
        process_ops,
        "kill_process_group",
        lambda p, *, leader_only=False: (sigkills.append((p, leader_only)), True)[1],
    )
    return sigterms, sigkills


def test_terminate_verified_runner_rejects_unrelated_cmdline_without_signalling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.service import beneath_io

    run_dir = tmp_path / "run-a"
    run_dir.mkdir()
    (run_dir / "config.yaml").write_text("run_id: run-a\n", encoding="utf-8")
    (run_dir / "runner.pid").write_text("43210", encoding="ascii")
    sigterms, sigkills = _patch_fake_proc_layer(
        monkeypatch, pid=43210, pgid=43210, cmdline=b"python\x00other.py\x00",
    )

    with beneath_io.anchor_scope(tmp_path):
        result = terminate_verified_runner(run_dir)

    assert result == RunnerTerminationResult(status="skipped", pid=43210, reason="identity_mismatch")
    assert sigterms == []
    assert sigkills == []


def test_terminate_verified_runner_rejects_other_run_config_without_signalling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.service import beneath_io

    run_dir = tmp_path / "run-a"
    other_dir = tmp_path / "run-b"
    run_dir.mkdir()
    other_dir.mkdir()
    (run_dir / "config.yaml").write_text("run_id: run-a\n", encoding="utf-8")
    (other_dir / "config.yaml").write_text("run_id: run-b\n", encoding="utf-8")
    (run_dir / "runner.pid").write_text("43211", encoding="ascii")
    cmdline = b"\x00".join(
        [b"python", b"-m", b"topdown_agent.cli.run", b"start", b"--config", str(other_dir / "config.yaml").encode()]
    )
    sigterms, sigkills = _patch_fake_proc_layer(monkeypatch, pid=43211, pgid=43211, cmdline=cmdline)

    with beneath_io.anchor_scope(tmp_path):
        result = terminate_verified_runner(run_dir)

    assert result == RunnerTerminationResult(status="skipped", pid=43211, reason="identity_mismatch")
    assert sigterms == []
    assert sigkills == []


def test_terminate_verified_runner_rejects_non_leader_pgid_without_signalling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.service import beneath_io

    run_dir = tmp_path / "run-c"
    run_dir.mkdir()
    (run_dir / "config.yaml").write_text("run_id: run-c\n", encoding="utf-8")
    (run_dir / "runner.pid").write_text("43212", encoding="ascii")
    cmdline = b"\x00".join(
        [b"python", b"-m", b"topdown_agent.cli.run", b"start", b"--config", str(run_dir / "config.yaml").encode()]
    )
    sigterms, sigkills = _patch_fake_proc_layer(monkeypatch, pid=43212, pgid=99999, cmdline=cmdline)

    with beneath_io.anchor_scope(tmp_path):
        result = terminate_verified_runner(run_dir)

    assert result == RunnerTerminationResult(status="skipped", pid=43212, reason="not_group_leader")
    assert sigterms == []
    assert sigkills == []


def test_real_runner_ops_rejects_outputs_dir_outside_workspace_anchors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = tmp_path / "ws"
    outside = tmp_path / "outside" / "run-out"
    workspace.mkdir()
    outside.mkdir(parents=True)
    (outside / "config.yaml").write_text("run_id: run-out\n", encoding="utf-8")
    (outside / "runner.pid").write_text("43213", encoding="ascii")
    cmdline = b"\x00".join(
        [b"python", b"-m", b"topdown_agent.cli.run", b"start", b"--config", str(outside / "config.yaml").encode()]
    )
    sigterms, sigkills = _patch_fake_proc_layer(monkeypatch, pid=43213, pgid=43213, cmdline=cmdline)

    result = RealAutoSearchRunnerOps().terminate_runner(outside, (workspace,))

    assert result == RunnerTerminationResult(status="skipped", pid=None, reason="outside_workspace")
    assert sigterms == []
    assert sigkills == []


def test_missing_thread_workspace_returns_no_anchors_and_skips_run(tmp_path: Path) -> None:
    paths = make_test_paths(tmp_path)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    run_dir = workspace / ".msryzen" / "runs" / "as-no-thread-ws"
    run_dir.mkdir(parents=True)

    async def _seed() -> None:
        db = await bootstrap.open_state(paths.state_dir)
        js = JobStore(db)
        try:
            await seed_thread(js, "t-unlinked", workspace.resolve())
            exp = ExperimentalistStore(js)
            await exp.insert_run(
                "as-no-thread-ws", json.dumps({"run_id": "as-no-thread-ws"}), state="CREATED",
                thread_id="t-unlinked", outputs_dir=str(run_dir),
            )
            async with js.transaction() as tx:
                await tx.execute("DELETE FROM threads WHERE thread_id = ?", ("t-unlinked",))
        finally:
            await js.close()
            backend_lock.release_data_dir(paths.state_dir)

    asyncio.run(_seed())
    runs = SQLiteAutoSearchRunsSource().list_active(paths.state_dir)
    assert len(runs) == 1
    assert runs[0].workspace_anchors == ()

    runner_ops = FakeAutoSearchRunnerOps()
    out = io.StringIO()
    rc = cmd_stop(paths, deps=CommandDeps(runner=FakeProcessRunner(), out=out, autosearch_ops=runner_ops))
    assert rc == 0
    assert runner_ops.calls == []
    assert "unverified_workspace" in out.getvalue()


def test_workspace_map_db_error_fails_closed_with_no_anchors() -> None:
    class _BrokenConn:
        def execute(self, sql: str) -> object:
            if "WHERE kind = 'workspace'" in sql:
                raise sqlite3.OperationalError("simulated db error")
            return _FakeCursor([{"thread_id": "t-1", "abs_path": "/tmp/ws"}])

    class _FakeCursor:
        def __init__(self, rows: list[dict[str, str]]) -> None:
            self._rows = rows

        def fetchall(self) -> list[dict[str, str]]:
            return self._rows

    thread_ws, registered = _load_workspace_maps(cast(sqlite3.Connection, _BrokenConn()))
    assert thread_ws == {}
    assert registered == set()
