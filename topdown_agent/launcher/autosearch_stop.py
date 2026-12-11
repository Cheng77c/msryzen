"""Stop detached AutoSearch runner processes during ``msryzen stop``."""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import sqlite3
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

from topdown_agent.obs import log_context

if TYPE_CHECKING:
    from topdown_agent.runtime.experimentalist.runner_terminate import RunnerTerminationResult

logger = logging.getLogger(__name__)

_ACTIVE_SWEEP_STATES = ("CREATED", "RUNNING", "AWAITING_APPROVAL", "FALLBACK_TAKEN")
_ACTIVE_RUN_STATES = ("QUEUED", "RUNNING", "CANCEL_REQUESTED", "NEEDS_DECISION")
_TERMINAL_SWEEP_STATES = frozenset({"INTERRUPTED", "COMPLETED", "ABORTED"})
_RUNNER_STOP_GRACE_S = 5.0
_RUNNER_POLL_INTERVAL_S = 0.1
_SHUTDOWN_REASON = "BACKEND_SHUTDOWN"
_DEAD_REASON = "dead_process"


class AutoSearchStopError(RuntimeError):
    """Raised when the instance's AutoSearch state database cannot be locked or inspected safely."""


@dataclass(frozen=True)
class ActiveAutoSearchRun:
    """One active AutoSearch run discovered from this instance's SQLite database."""

    run_id: str
    thread_id: str
    state: str
    outputs_dir: Path | None
    workspace_anchors: tuple[Path, ...] = ()
    has_sweep_row: bool = True


@dataclass(frozen=True)
class MarkOutcome:
    """Verified post-write DB state for one stopped or exited AutoSearch run."""

    marked: bool
    observed_state: str | None = None


@dataclass(frozen=True)
class AutoSearchStopRecord:
    """Per-run outcome produced while stopping detached AutoSearch runners."""

    run_id: str
    thread_id: str
    status: Literal["stopped", "already_dead", "skipped"]
    pid: int | None
    reason: str
    marked: bool
    observed_state: str | None = None


@dataclass(frozen=True)
class _TerminationAttempt:
    run: ActiveAutoSearchRun
    status: Literal["stopped", "already_dead", "skipped"]
    pid: int | None
    reason: str


class AutoSearchRunsSource(Protocol):
    """Single source of truth for locking, enumerating, and marking active AutoSearch runs."""

    def hold_session(self, state_dir: Path) -> contextlib.AbstractContextManager[None]:
        ...

    def list_active(self, state_dir: Path) -> Sequence[ActiveAutoSearchRun]:
        ...

    def mark_stopped_batch(
        self,
        state_dir: Path,
        items: Sequence[tuple[ActiveAutoSearchRun, str]],
    ) -> dict[str, MarkOutcome]:
        ...


class AutoSearchRunnerOps(Protocol):
    """Identity-verified termination of one detached AutoSearch runner."""

    def terminate_runner(
        self,
        outputs_dir: Path,
        anchors: tuple[Path, ...],
    ) -> RunnerTerminationResult:
        ...


def _parse_metadata(raw: str | None) -> dict[str, object]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _ro_connect(db_path: Path) -> sqlite3.Connection | None:
    from topdown_agent.db.bootstrap import sqlite_uri_path

    try:
        resolved = db_path.resolve(strict=True)
    except OSError:
        return None
    conn = sqlite3.connect(f"{sqlite_uri_path(resolved).as_uri()}?mode=ro", uri=True, timeout=2)
    conn.row_factory = sqlite3.Row
    return conn


def _load_workspace_maps(conn: sqlite3.Connection) -> tuple[dict[str, Path], set[str]]:
    thread_ws: dict[str, Path] = {}
    registered: set[str] = set()
    try:
        rows = conn.execute(
            "SELECT t.thread_id, r.abs_path FROM threads t "
            "JOIN roots r ON r.root_id = t.workspace_root_id"
        ).fetchall()
        for row in rows:
            if row["thread_id"] and row["abs_path"]:
                ws_path = Path(str(row["abs_path"]))
                thread_ws[str(row["thread_id"])] = ws_path
                registered.add(os.path.realpath(ws_path))
        ws_rows = conn.execute("SELECT abs_path FROM roots WHERE kind = 'workspace'").fetchall()
        registered.update(os.path.realpath(str(r["abs_path"])) for r in ws_rows if r["abs_path"])
    except sqlite3.Error as exc:
        logger.warning("workspace map query failed; refusing all anchors: %s", exc)
        return {}, set()
    return thread_ws, registered


def _derive_verified_anchors(
    ws_db: Path | None,
    outputs_dir: Path | None,
    registered: set[str],
) -> tuple[Path, ...]:
    if ws_db is None or outputs_dir is None or not registered:
        return ()
    if os.path.realpath(ws_db) not in registered:
        return ()
    from topdown_agent.runtime.experimentalist.runner_proc import derive_workspace_candidates

    return derive_workspace_candidates(ws_db, outputs_dir, registered_workspaces=registered)


def _collect_active_sweeps(
    conn: sqlite3.Connection,
    thread_ws: dict[str, Path],
    registered: set[str],
) -> tuple[list[ActiveAutoSearchRun], set[str]]:
    from topdown_agent.repos.threads import root_join

    placeholders = ", ".join("?" for _ in _ACTIVE_SWEEP_STATES)
    rows = conn.execute(
        "SELECT s.run_id, s.thread_id, s.state, r.abs_path AS outputs_root, s.outputs_rel "
        "FROM sweep_runs s LEFT JOIN roots r ON r.root_id = s.outputs_root_id "
        f"WHERE s.state IN ({placeholders}) ORDER BY s.created_at ASC, s.run_id ASC",
        _ACTIVE_SWEEP_STATES,
    ).fetchall()
    active: list[ActiveAutoSearchRun] = []
    seen: set[str] = set()
    for row in rows:
        run_id = str(row["run_id"])
        thread_id = str(row["thread_id"])
        out_root, out_rel = row["outputs_root"], row["outputs_rel"]
        outputs_dir = Path(root_join(str(out_root), str(out_rel))) if out_root and out_rel is not None else None
        anchors = _derive_verified_anchors(thread_ws.get(thread_id), outputs_dir, registered)
        active.append(
            ActiveAutoSearchRun(
                run_id=run_id,
                thread_id=thread_id,
                state=str(row["state"]),
                outputs_dir=outputs_dir,
                workspace_anchors=anchors,
                has_sweep_row=True,
            )
        )
        seen.add(run_id)
    return active, seen


def _has_sweep_row(conn: sqlite3.Connection, sweep_id: str) -> bool:
    row = conn.execute("SELECT 1 FROM sweep_runs WHERE run_id = ?", (sweep_id,)).fetchone()
    return row is not None


def _collect_orphan_runs(
    conn: sqlite3.Connection,
    seen_sweeps: set[str],
    thread_ws: dict[str, Path],
    registered: set[str],
) -> list[ActiveAutoSearchRun]:
    placeholders = ", ".join("?" for _ in _ACTIVE_RUN_STATES)
    rows = conn.execute(
        "SELECT run_id, thread_id, state, metadata_json FROM runs "
        f"WHERE kind = 'autosearch' AND state IN ({placeholders}) ORDER BY submitted_at ASC, run_id ASC",
        _ACTIVE_RUN_STATES,
    ).fetchall()
    orphans: list[ActiveAutoSearchRun] = []
    for row in rows:
        run_id = str(row["run_id"])
        meta = _parse_metadata(row["metadata_json"])
        sweep_id = str(meta.get("sweep_run_id") or run_id)
        if sweep_id in seen_sweeps or _has_sweep_row(conn, sweep_id):
            continue
        thread_id = str(row["thread_id"])
        raw_out = meta.get("outputs_dir")
        outputs_dir = Path(raw_out) if isinstance(raw_out, str) and raw_out else None
        anchors = _derive_verified_anchors(thread_ws.get(thread_id), outputs_dir, registered)
        orphans.append(
            ActiveAutoSearchRun(
                run_id=run_id,
                thread_id=thread_id,
                state=str(row["state"]),
                outputs_dir=outputs_dir,
                workspace_anchors=anchors,
                has_sweep_row=False,
            )
        )
    return orphans


async def _transition_sweep_run(job_store: Any, exp: Any, run: ActiveAutoSearchRun, reason: str) -> None:
    from topdown_agent.runtime import run_table
    from topdown_agent.runtime.experimentalist.store import find_autosearch_run

    sweep_row = await exp.get_run(run.run_id)
    if sweep_row is None or str(sweep_row["state"]) not in _ACTIVE_SWEEP_STATES:
        return
    cur_sweep = str(sweep_row["state"])
    async with job_store.read() as conn:
        runs_row = await find_autosearch_run(conn, run.run_id)
    cur_run = str(runs_row["state"]) if runs_row is not None else None
    needs_abort = cur_sweep == "AWAITING_APPROVAL" or cur_run in (
        run_table.NEEDS_DECISION,
        run_table.CANCEL_REQUESTED,
    )
    if needs_abort:
        await exp.update_run_state(run.run_id, "ABORTED", expected_state=cur_sweep, finished_at=True)
        return
    await exp.mark_interrupted(run.run_id, reason, expected_state=cur_sweep)


async def _transition_orphan_run(job_store: Any, exp: Any, run: ActiveAutoSearchRun, reason: str) -> None:
    from topdown_agent.runtime import run_table

    async with job_store.read() as conn:
        runs_row = await run_table.get_run(conn, run_id=run.run_id)
    if runs_row is None:
        return
    cur_run = str(runs_row["state"])
    if cur_run in (run_table.QUEUED, run_table.RUNNING):
        await exp.reap_orphan_run(run.run_id, reason)
        return
    if cur_run == run_table.CANCEL_REQUESTED:
        async with job_store.transaction() as tx:
            await run_table.apply_transition(tx, run.run_id, run_table.CANCELLED, expect=run_table.CANCEL_REQUESTED)
        return
    if cur_run == run_table.NEEDS_DECISION:
        async with job_store.transaction() as tx:
            await run_table.apply_transition(
                tx, run.run_id, run_table.FAILED, expect=run_table.NEEDS_DECISION, error_code=reason,
            )


async def _verify_marked_state(job_store: Any, exp: Any, run: ActiveAutoSearchRun) -> MarkOutcome:
    from topdown_agent.runtime import run_table
    from topdown_agent.runtime.experimentalist.store import find_autosearch_run

    sweep_row = await exp.get_run(run.run_id) if run.has_sweep_row else None
    async with job_store.read() as conn:
        runs_row = (
            await find_autosearch_run(conn, run.run_id)
            if run.has_sweep_row
            else await run_table.get_run(conn, run_id=run.run_id)
        )
    non_active_runs = run_table.FINAL_STATES | run_table.RESUMABLE_STATES
    sweep_ok = (not run.has_sweep_row) or (
        sweep_row is not None and str(sweep_row["state"]) in _TERMINAL_SWEEP_STATES
    )
    if run.has_sweep_row:
        runs_ok = runs_row is None or str(runs_row["state"]) in non_active_runs
    else:
        runs_ok = runs_row is not None and str(runs_row["state"]) in non_active_runs
    if sweep_ok and runs_ok:
        state_val = str(runs_row["state"]) if runs_row is not None else str(sweep_row["state"])
        return MarkOutcome(marked=True, observed_state=state_val)
    if runs_row is not None and str(runs_row["state"]) not in non_active_runs:
        return MarkOutcome(marked=False, observed_state=str(runs_row["state"]))
    if sweep_row is not None and str(sweep_row["state"]) not in _TERMINAL_SWEEP_STATES:
        return MarkOutcome(marked=False, observed_state=str(sweep_row["state"]))
    return MarkOutcome(marked=False, observed_state="missing")


async def _mark_one_async(job_store: Any, exp: Any, run: ActiveAutoSearchRun, reason: str) -> MarkOutcome:
    try:
        if run.has_sweep_row:
            await _transition_sweep_run(job_store, exp, run, reason)
        else:
            await _transition_orphan_run(job_store, exp, run, reason)
    except (OSError, RuntimeError, sqlite3.Error) as exc:
        logger.warning("failed transitioning autosearch run_id=%s thread_id=%s: %s", run.run_id, run.thread_id, exc)
    return await _verify_marked_state(job_store, exp, run)


async def _mark_batch_async(
    state_dir: Path,
    items: Sequence[tuple[ActiveAutoSearchRun, str]],
) -> dict[str, MarkOutcome]:
    from topdown_agent.db import bootstrap
    from topdown_agent.runtime import backend_lock
    from topdown_agent.runtime.experimentalist.store import ExperimentalistStore
    from topdown_agent.runtime.store import JobStore

    already_held = backend_lock.holds_data_dir(state_dir)
    job_store: JobStore | None = None
    try:
        db = await bootstrap.open_state(state_dir)
        job_store = JobStore(db)
        exp = ExperimentalistStore(job_store)
        outcomes: dict[str, MarkOutcome] = {}
        for run, reason in items:
            outcomes[run.run_id] = await _mark_one_async(job_store, exp, run, reason)
        return outcomes
    finally:
        if job_store is not None:
            await job_store.close()
        if not already_held:
            backend_lock.release_data_dir(state_dir)


class SQLiteAutoSearchRunsSource:
    """Lock ``state_dir``, read active runs from SQLite, and mark stopped runs in one batch."""

    @contextlib.contextmanager
    def hold_session(self, state_dir: Path) -> Iterator[None]:
        from topdown_agent.db.bootstrap import data_dir_of
        from topdown_agent.runtime import backend_lock

        db_path = data_dir_of(state_dir) / "jobs.db"
        if not db_path.is_file():
            yield
            return
        already_held = backend_lock.holds_data_dir(state_dir)
        try:
            backend_lock.hold_data_dir(state_dir, role="launcher-stop")
        except backend_lock.DataDirBusy as exc:
            raise AutoSearchStopError(
                f"state directory {state_dir} is busy; leaving AutoSearch runners for startup reap ({exc})"
            ) from exc
        try:
            yield
        finally:
            if not already_held:
                backend_lock.release_data_dir(state_dir)

    def list_active(self, state_dir: Path) -> Sequence[ActiveAutoSearchRun]:
        from topdown_agent.db.bootstrap import data_dir_of

        db_path = data_dir_of(state_dir) / "jobs.db"
        if not db_path.is_file():
            return ()
        try:
            conn = _ro_connect(db_path)
            if conn is None:
                return ()
        except sqlite3.Error as exc:
            raise AutoSearchStopError(f"could not open state database {db_path}: {exc}") from exc
        try:
            return self._read_active_rows(conn)
        except sqlite3.Error as exc:
            raise AutoSearchStopError(f"could not query active AutoSearch runs: {exc}") from exc
        finally:
            conn.close()

    def _read_active_rows(self, conn: sqlite3.Connection) -> tuple[ActiveAutoSearchRun, ...]:
        sweep_ph = ", ".join("?" for _ in _ACTIVE_SWEEP_STATES)
        run_ph = ", ".join("?" for _ in _ACTIVE_RUN_STATES)
        has_sweeps = conn.execute(
            f"SELECT 1 FROM sweep_runs WHERE state IN ({sweep_ph}) LIMIT 1",
            _ACTIVE_SWEEP_STATES,
        ).fetchone()
        has_runs = conn.execute(
            f"SELECT 1 FROM runs WHERE kind = 'autosearch' AND state IN ({run_ph}) LIMIT 1",
            _ACTIVE_RUN_STATES,
        ).fetchone()
        if has_sweeps is None and has_runs is None:
            return ()
        thread_ws, registered = _load_workspace_maps(conn)
        sweeps, seen = _collect_active_sweeps(conn, thread_ws, registered)
        orphans = _collect_orphan_runs(conn, seen, thread_ws, registered)
        return tuple((*sweeps, *orphans))

    def mark_stopped_batch(
        self,
        state_dir: Path,
        items: Sequence[tuple[ActiveAutoSearchRun, str]],
    ) -> dict[str, MarkOutcome]:
        if not items:
            return {}
        return asyncio.run(_mark_batch_async(state_dir, items))


class RealAutoSearchRunnerOps:
    """Production runner terminator delegating to ``runner_proc.terminate_verified_runner``."""

    def __init__(
        self,
        *,
        grace_seconds: float = _RUNNER_STOP_GRACE_S,
        poll_interval: float = _RUNNER_POLL_INTERVAL_S,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._grace_seconds = grace_seconds
        self._poll_interval = poll_interval
        self._clock = clock
        self._sleep_fn = sleep_fn

    def terminate_runner(
        self,
        outputs_dir: Path,
        anchors: tuple[Path, ...],
    ) -> RunnerTerminationResult:
        from topdown_agent.runtime.experimentalist.runner_proc import (
            RunnerTerminationResult,
            matching_anchor,
            multi_anchor_scope,
            terminate_verified_runner,
        )

        if not anchors or matching_anchor(outputs_dir, anchors) is None:
            return RunnerTerminationResult(status="skipped", pid=None, reason="outside_workspace")
        with multi_anchor_scope(anchors):
            return terminate_verified_runner(
                outputs_dir,
                grace_seconds=self._grace_seconds,
                poll_interval=self._poll_interval,
                clock=self._clock,
                sleep_fn=self._sleep_fn,
            )


def _log_record(record: AutoSearchStopRecord) -> None:
    tok = log_context.bind(
        component="launcher.stop",
        run_id=record.run_id,
        thread_id=record.thread_id,
        pid=record.pid,
        status=record.status,
        reason=record.reason,
        marked=record.marked,
        observed_state=record.observed_state,
    )
    try:
        log_fn = logger.warning if record.status == "skipped" or not record.marked else logger.info
        log_fn(
            "autosearch runner stop run_id=%s thread_id=%s pid=%s status=%s reason=%s marked=%s state=%s",
            record.run_id,
            record.thread_id,
            record.pid,
            record.status,
            record.reason,
            record.marked,
            record.observed_state,
        )
    finally:
        log_context.reset(tok)


def _terminate_one_run(run: ActiveAutoSearchRun, ops: AutoSearchRunnerOps) -> _TerminationAttempt:
    if run.outputs_dir is None:
        return _TerminationAttempt(run, "skipped", None, "missing_outputs_dir")
    if not run.workspace_anchors:
        return _TerminationAttempt(run, "skipped", None, "unverified_workspace")
    result = ops.terminate_runner(run.outputs_dir, run.workspace_anchors)
    return _TerminationAttempt(run, result.status, result.pid, result.reason)


def _try_mark_batch(
    source: AutoSearchRunsSource,
    state_dir: Path,
    items: Sequence[tuple[ActiveAutoSearchRun, str]],
) -> dict[str, MarkOutcome]:
    try:
        return source.mark_stopped_batch(state_dir, items)
    except (OSError, RuntimeError, sqlite3.Error) as exc:
        logger.warning("failed marking stopped autosearch runs state_dir=%s: %s", state_dir, exc)
        return {run.run_id: MarkOutcome(marked=False, observed_state=run.state) for run, _ in items}


def _build_record(attempt: _TerminationAttempt, outcomes: dict[str, MarkOutcome]) -> AutoSearchStopRecord:
    if attempt.status == "skipped":
        return AutoSearchStopRecord(
            attempt.run.run_id, attempt.run.thread_id, "skipped", attempt.pid, attempt.reason, False,
        )
    outcome = outcomes.get(attempt.run.run_id, MarkOutcome(marked=False, observed_state=attempt.run.state))
    return AutoSearchStopRecord(
        attempt.run.run_id,
        attempt.run.thread_id,
        attempt.status,
        attempt.pid,
        attempt.reason,
        outcome.marked,
        outcome.observed_state,
    )


def _unmarked_suffix(record: AutoSearchStopRecord) -> str:
    if record.marked:
        return ""
    if record.observed_state:
        return f", run state not updated ({record.observed_state})"
    return ", run state not updated"


def format_stop_record(record: AutoSearchStopRecord) -> str:
    """Format one launcher stdout line describing a stopped, cleaned-up, or skipped runner."""
    if record.status == "stopped":
        return f"Stopped AutoSearch runner {record.run_id} (pid {record.pid}{_unmarked_suffix(record)})."
    pid_part = f"pid {record.pid}, " if record.pid is not None else ""
    if record.status == "already_dead":
        return f"Stopped AutoSearch runner {record.run_id} ({pid_part}already exited{_unmarked_suffix(record)})."
    return f"Skipped AutoSearch runner {record.run_id} ({pid_part}{record.reason})."


def stop_autosearch_runners(
    state_dir: Path,
    *,
    runs_source: AutoSearchRunsSource | None = None,
    runner_ops: AutoSearchRunnerOps | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[AutoSearchStopRecord, ...]:
    """Lock ``state_dir``, enumerate active AutoSearch runs, stop verified runners, and record state."""
    source = runs_source or SQLiteAutoSearchRunsSource()
    ops = runner_ops or RealAutoSearchRunnerOps(clock=clock, sleep_fn=sleep_fn)
    with source.hold_session(state_dir):
        active_runs = source.list_active(state_dir)
        if not active_runs:
            return ()
        attempts = [_terminate_one_run(run, ops) for run in active_runs]
        to_mark = [
            (item.run, _SHUTDOWN_REASON if item.status == "stopped" else _DEAD_REASON)
            for item in attempts
            if item.status in ("stopped", "already_dead")
        ]
        outcomes = _try_mark_batch(source, state_dir, to_mark) if to_mark else {}
        records = [_build_record(item, outcomes) for item in attempts]
    for record in records:
        _log_record(record)
    return tuple(records)
