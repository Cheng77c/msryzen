"""SweepManager — agent-facing API for sweep run lifecycle.

Wraps the runner CLI as a detached subprocess so the agent process can:
- start a sweep with one call (returns immediately with run_id)
- query status / pause / abort across agent process lifetimes (DB-backed)
- read scratch + checkpoint summaries inline in chat responses

The actual sweep loop runs in its own python process, a TASK of
``platform_layer.proc`` (see ``_launch_runner``). On POSIX that is its own
session, so it survives if the agent (LangGraph) is restarted. On Windows it
runs in a job whose control channel is this backend: a backend that goes away
takes the runner's tree with it (``parent_lost``), and the run is resumed.
Recovery uses the existing crash-resume protocol (see CheckpointManager).
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import stat
import sys
import time
import uuid
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from topdown_agent.path_bounds import PathBoundsError, check_ident
from topdown_agent.platform_layer import IS_WINDOWS as IS_WINDOWS
from topdown_agent.platform_layer import proc as proc
from topdown_agent.platform_layer import windows_required_env
from topdown_agent.runtime import deletion_gate, run_io, task_lifecycle
from topdown_agent.runtime.backend_lock import holds_data_dir
from topdown_agent.runtime.presets.evidence import attach_autosearch_eligibility
from topdown_agent.service import beneath_io

from .bridge_views import (
    ABORT_REASON_FILE as ABORT_REASON_FILE,
)
from .bridge_views import (
    CYCLE_STAGES as CYCLE_STAGES,
)
from .bridge_views import (
    DEFAULT_ABORT_REASON as DEFAULT_ABORT_REASON,
)
from .bridge_views import (
    _cycle_trials_done as _cycle_trials_done,
)
from .bridge_views import (
    _evidence_view as _evidence_view,
)
from .bridge_views import (
    _list_summary as _list_summary,
)
from .bridge_views import (
    _load_latest_safe,
    _load_world_state_safe,
)
from .bridge_views import (
    _load_yaml as _load_yaml,
)
from .bridge_views import (
    _read_abort_reason as _read_abort_reason,
)
from .bridge_views import (
    _read_json_file as _read_json_file,
)
from .bridge_views import (
    _run_overview as _run_overview,
)
from .bridge_views import (
    _stage_resource_records as _stage_resource_records,
)
from .bridge_views import (
    _stop_reason as _stop_reason,
)
from .bridge_views import (
    _trials_view as _trials_view,
)
from .bridge_views import (
    _v2_results_enrichment as _v2_results_enrichment,
)
from .bridge_views import (
    _wall_clock_overview as _wall_clock_overview,
)
from .bridge_views import (
    _world_state_view as _world_state_view,
)
from .bridge_views import (
    _write_abort_reason as _write_abort_reason,
)
from .checkpoint import CheckpointManager
from .heartbeat import STALE_THRESHOLD as STALE_THRESHOLD
from .runner_proc import (
    _RUNNERS as _RUNNERS,
)
from .runner_proc import (
    _WAITERS as _WAITERS,
)
from .runner_proc import (
    _created_runner_pid_state as _created_runner_pid_state,
)
from .runner_proc import (
    _is_queued as _is_queued,
)
from .runner_proc import (
    _launch_runner as _launch_runner,
)
from .runner_proc import (
    _reap_orphan_autosearch_row as _reap_orphan_autosearch_row,
)
from .runner_proc import (
    _respawn_runner as _respawn_runner,
)
from .runner_proc import (
    _runner_pid_state as _runner_pid_state,
)
from .runner_proc import (
    _runner_pid_state_details as _runner_pid_state_details,
)
from .runner_proc import (
    _runner_pid_state_for_run as _runner_pid_state_for_run,
)
from .runner_proc import (
    _seconds_since as _seconds_since,
)
from .runner_proc import (
    _spawn_runner as _spawn_runner,
)
from .runner_proc import (
    _stale_or_dead_reason as _stale_or_dead_reason,
)
from .runner_proc import (
    _stop_runner as _stop_runner,
)
from .runner_proc import (
    _strict_runner_pid_state as _strict_runner_pid_state,
)
from .runner_proc import (
    _terminate_runner as _terminate_runner,
)
from .runner_proc import (
    _wait_runner_gone as _wait_runner_gone,
)
from .runner_proc import (
    _watch_unregistered_autosearch as _watch_unregistered_autosearch,
)
from .runner_proc import (
    call_with_anchors,
    crosses_other_workspace,
    derive_workspace_candidates,
    host_read_scope_for_run,
    list_registered_workspaces,
    matching_anchor,
    multi_anchor_scope,
    resolve_registered_workspace_for_path,
    resolve_run_anchors,
)
from .runner_proc import (
    reap_dead_autosearch_runs as reap_dead_autosearch_runs,
)
from .scratch import ScratchPad, split_evidence
from .store import ExperimentalistStore, RunState

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class StartResult:
    run_id: str
    pid: int
    outputs_dir: Path
    log_path: Path
    config_path: Path


REGISTER_WAIT_SECONDS = 30.0  #: ceiling for a live runner to register (~5x its 5.7 s cold start); death ends it early
AUTOSEARCH_REGISTER_TIMEOUT_SECONDS = 15.0

#: How long resume lets a paused run's old runner reach its next cycle boundary
#: and leave on its own before it is stopped.
RESUME_GRACE_SECONDS = 30.0


class SweepManager:
    """High-level facade for agent tools.

    Concurrency:
    - Only one in-flight subprocess per run_id (subprocess survives agent restart)
    - Multiple runs can be active concurrently (different run_ids)
    """

    def __init__(self, store: ExperimentalistStore, db_path: Path, outputs_root: Path) -> None:
        self._store, self._db_path, self._outputs_root = store, db_path, outputs_root
        self._resume_locks, self._interrupted_spawns = {}, {}

    def pop_interrupted_spawn(self, thread_id: str) -> tuple[str, Path] | None:
        """Pop any detached spawn interrupted while waiting for DB registration."""
        return self._interrupted_spawns.pop(thread_id, None) if thread_id else None

    async def _anchors_for(
        self,
        *,
        thread_id: str | None = None,
        outputs_dir: Path | str | None = None,
        outputs_root: Path | str | None = None,
    ) -> tuple[Path, ...]:
        return await resolve_run_anchors(
            self._store, thread_id, outputs_root, outputs_dir, self._outputs_root,
        )

    async def _to_thread_anchored(
        self,
        fn: Callable[..., Any],
        *args: Any,
        thread_id: str | None = None,
        outputs_dir: Path | str | None = None,
        outputs_root: Path | str | None = None,
    ) -> Any:
        anchors = await self._anchors_for(
            thread_id=thread_id, outputs_dir=outputs_dir, outputs_root=outputs_root,
        )
        return await asyncio.to_thread(call_with_anchors, anchors, fn, *args)

    async def _require_config(
        self, run_id: str, outputs_dir: Path, *, thread_id: str | None = None,
    ) -> Path:
        def _check() -> bool:
            try:
                st = beneath_io.stat_beneath(outputs_dir, "config.yaml")
            except FileNotFoundError:
                return False
            return stat.S_ISREG(st.st_mode)

        if not await self._to_thread_anchored(_check, thread_id=thread_id, outputs_dir=outputs_dir):
            raise FileNotFoundError(f"original config missing: {outputs_dir / 'config.yaml'}")
        return outputs_dir / "config.yaml"

    async def _track_spawn_wait(
        self, thread_id: str, run_id: str, outputs_dir: Path, wait_coro: Awaitable[None],
    ) -> None:
        """Record ``(run_id, outputs_dir)`` if cancelled while waiting for a spawned runner."""
        try:
            await wait_coro
        except asyncio.CancelledError:
            if thread_id:
                self._interrupted_spawns[thread_id] = (run_id, outputs_dir)
            raise

    async def _poll_registered(
        self, run_id: str, outputs_dir: Path, log_path: Path, *, anchors: tuple[Path, ...] = (),
    ) -> None:
        deadline = time.monotonic() + REGISTER_WAIT_SECONDS
        while time.monotonic() < deadline:
            dead = await asyncio.to_thread(
                call_with_anchors, anchors, _runner_pid_state, outputs_dir,
            ) == "dead"  # "absent" is not death
            if await self._store.get_run(run_id) is not None:
                return
            if dead:
                break
            await asyncio.sleep(0.1)
        with multi_anchor_scope(anchors):
            await _stop_runner(outputs_dir)
        tail = await asyncio.to_thread(call_with_anchors, anchors, _log_tail, log_path, 20)
        raise RuntimeError(f"sweep runner did not register run {run_id}:\n{tail}")

    async def _await_registered(
        self, run_id: str, outputs_dir: Path, log_path: Path, *, thread_id: str,
        anchors: tuple[Path, ...] = (),
    ) -> None:
        """Wait for the spawned runner to register its row, preserving spawn info on cancel."""
        await self._track_spawn_wait(
            thread_id, run_id, outputs_dir,
            self._poll_registered(run_id, outputs_dir, log_path, anchors=anchors),
        )

    async def _await_respawn_queued(
        self, run_id: str, outputs_dir: Path, *, anchors: tuple[Path, ...] = (),
    ) -> None:
        """Wait for a respawned runner to leave CREATED, enter the queue, or exit."""
        deadline = time.monotonic() + REGISTER_WAIT_SECONDS
        while time.monotonic() < deadline:
            row = await self._store.get_run(run_id)
            if (row and row["state"] != "CREATED") or await asyncio.to_thread(
                call_with_anchors, anchors, _is_queued, outputs_dir,
            ):
                return
            if await asyncio.to_thread(call_with_anchors, anchors, _runner_pid_state, outputs_dir) == "dead":
                raise RuntimeError(f"sweep runner exited before queuing run {run_id}")
            await asyncio.sleep(0.1)
        with multi_anchor_scope(anchors):
            await _stop_runner(outputs_dir)
        raise RuntimeError(f"sweep runner did not queue run {run_id}")

    def _dir_for(self, run_id: str, row: dict[str, Any] | None) -> Path:
        """Resolve a run's output dir. New runs store an absolute outputs_dir
        (which may live under a per-thread workspace); legacy runs predate the
        column and fall back to this manager's global outputs_root."""
        if row and row.get("outputs_dir"):
            return Path(row["outputs_dir"])
        # run_id becomes a path component: the HTTP layer checks it, the agent tools do not
        # go through HTTP, so the check is repeated here, before any use of the path.
        return self._outputs_root / check_ident(run_id, "run_id")

    def _legacy_safe_dir(self, r: dict[str, Any]) -> Path | None:
        """The run's directory for the listing; a legacy row whose id the rule refuses is
        still listed (without a summary) instead of failing the whole list."""
        try:
            return self._dir_for(r["run_id"], r)
        except PathBoundsError:
            return None

    def _store_args(self) -> list[str]:
        """How the spawned runner reaches the sweep tables.

        Design §2: jobs.db has one holding process. When this process is the
        backend (it holds the data directory) the runner must not open jobs.db
        itself; it calls back into this backend (``--backend``, see
        remote_store.py). ``langgraph dev`` exports its own URL as
        LANGGRAPH_API_URL. Outside a backend (tests, a standalone user) nobody
        holds the directory and the runner opens jobs.db directly.
        """
        if not holds_data_dir(self._db_path.parent.parent):
            return ["--db", str(self._db_path)]
        url = os.environ.get("LANGGRAPH_API_URL")
        if not url:
            raise RuntimeError(
                "后端持有数据目录，但没有 LANGGRAPH_API_URL，AutoSearch 进程无法回连后端"
            )
        return ["--backend", url]

    async def _run_dir(self, run_id: str) -> Path:
        return self._dir_for(run_id, await self._store.get_run(run_id))

    async def _resolve_start_scope(
        self, *, thread_id: str, root: Path, outputs_dir: Path,
    ) -> tuple[tuple[Path, ...], set[str], Path | None, Path | None]:
        from .config import scope_ws_for_run

        anchors = await self._anchors_for(thread_id=thread_id, outputs_root=root, outputs_dir=outputs_dir)
        registered = await list_registered_workspaces(self._store)
        ws_db = await run_io.resolve_workspace_root(self._store, thread_id) if thread_id else None
        db_real = os.path.realpath(ws_db) if ws_db is not None else None
        if crosses_other_workspace(outputs_dir, db_real, registered):
            raise beneath_io.BeneathPathError(f"outputs directory crosses another workspace: {outputs_dir}")
        ws_anchor = matching_anchor(outputs_dir, anchors)
        scope_ws = scope_ws_for_run(ws_db, ws_anchor) or ws_anchor
        return anchors, registered, scope_ws, (outputs_dir if ws_anchor is not None else None)

    async def _parse_start_config(
        self, *, thread_id: str, root: Path, outputs_dir: Path, config_yaml: str,
    ) -> None:
        import yaml

        from .config import RunConfig

        anchors, registered, scope_ws, scope_out = await self._resolve_start_scope(
            thread_id=thread_id, root=root, outputs_dir=outputs_dir,
        )

        def _parse() -> None:
            with (multi_anchor_scope(anchors), host_read_scope_for_run(
                scope_ws, scope_out, db_path=self._db_path, registered_workspaces=registered,
            )):
                cfg = RunConfig.from_dict(yaml.safe_load(config_yaml))
                if cfg.harness == "v2" or cfg.program_name or cfg.pipeline or cfg.template or cfg.phases:
                    from topdown_agent.runtime.search_harness.runner_bridge import preflight_v2_run_config

                    preflight_v2_run_config(cfg, anchor=scope_ws)

        await asyncio.to_thread(_parse)

    async def _launch_and_register(
        self, *, run_id: str, thread_id: str, root: Path, outputs_dir: Path,
        config_yaml: str, max_cycles: int | None,
    ) -> tuple[int, Path, Path]:
        config_path, log_path = outputs_dir / "config.yaml", outputs_dir / "runner.log"
        anchors, registered, scope_ws, scope_out = await self._resolve_start_scope(
            thread_id=thread_id, root=root, outputs_dir=outputs_dir,
        )
        cmd = [sys.executable, "-u", "-m", "topdown_agent.cli.run", *self._queue_store_args(),
               "start", "--config", str(config_path), "--outputs", str(root), *_cli_anchor_args(anchors)]
        if thread_id:
            cmd.extend(["--thread", thread_id])
        if max_cycles is not None:
            cmd.extend(["--max-cycles", str(max_cycles)])
        with (multi_anchor_scope(anchors), host_read_scope_for_run(
            scope_ws, scope_out, db_path=self._db_path, registered_workspaces=registered,
        )):
            proc_pid = await _spawn_runner(
                outputs_dir=outputs_dir, config_path=config_path, config_yaml=config_yaml,
                log_path=log_path, cmd=cmd, cwd=str(Path(__file__).resolve().parents[3]),
            )
        await self._await_registered(run_id, outputs_dir, log_path, thread_id=thread_id, anchors=anchors)
        return proc_pid, config_path, log_path

    async def start_run(
        self,
        *,
        dataset_path: str = "",
        fasta_path: str,
        goal: dict[str, Any] | None,
        max_cpu_hours: float,
        max_wall_clock_hours: float,
        max_disk_gb: float = 50.0,
        max_cycles: int | None = None,
        run_id: str | None = None,
        aggregate: str = "median",
        feature_path: str | None = None,
        mzml_path: str | None = None,
        confirmation_runs: int = 1,
        thread_id: str = "",
        outputs_root: Path | str | None = None,
        mode: str | None = None, objective: str | None = None,
        validation: str | None = None, fixed_params: dict[str, dict[str, Any]] | None = None,
        depth_gate: int | None = None, proposer: str | None = None, split_salt: str | None = None,
        request_id: str | None = None, notify: int = 0, ui_lang: str | None = None,
        idempotency_key: str | None = None,
        program_name: str | None = None, harness: str | None = None,
        pipeline: dict[str, Any] | None = None, template: str | None = None,
        phases: list[dict[str, Any]] | None = None, variant_table_path: str | None = None,
    ) -> StartResult:
        """Spawn a detached sweep process. Returns immediately."""
        deletion_gate.ensure_not_deleting(thread_id)   # P0-11
        run_id = run_id or "autosearch-" + uuid.uuid4().hex[:10]
        check_ident(run_id, "run_id")
        folded = run_id.casefold()
        if any(r["run_id"].casefold() == folded for r in await self._store.list_runs(include_deleted=True)):
            raise ValueError(
                f"run_id '{run_id}' 已存在（可能在另一个对话里创建过）；请换一个唯一的 run_id，或不指定让系统自动生成。"
            )
        root = Path(outputs_root) if outputs_root is not None else self._outputs_root
        outputs_dir = root / run_id
        config_yaml = _build_config_yaml(
            run_id=run_id, dataset_path=dataset_path, fasta_path=fasta_path, feature_path=feature_path,
            goal=goal, max_cpu_hours=max_cpu_hours, max_wall_clock_hours=max_wall_clock_hours,
            max_disk_gb=max_disk_gb, aggregate=aggregate, mzml_path=mzml_path,
            confirmation_runs=confirmation_runs, thread_id=thread_id, mode=mode, objective=objective,
            validation=validation, fixed_params=fixed_params, depth_gate=depth_gate, proposer=proposer,
            split_salt=split_salt, program_name=program_name, harness=harness,
            pipeline=pipeline, template=template, phases=phases, variant_table_path=variant_table_path,
        )
        # Parse before spawning: an invalid config must not leave a dead process and success receipt.
        await self._parse_start_config(
            thread_id=thread_id, root=root, outputs_dir=outputs_dir, config_yaml=config_yaml,
        )
        proc_pid, config_path, log_path = await self._launch_and_register(
            run_id=run_id, thread_id=thread_id, root=root, outputs_dir=outputs_dir,
            config_yaml=config_yaml, max_cycles=max_cycles,
        )
        if (request_id is not None or notify or ui_lang or idempotency_key) and hasattr(self._store, "set_wake_target"):
            await self._store.set_wake_target(
                run_id, notify=notify or None, request_id=request_id,
                update_request_id=(request_id is not None), ui_lang=ui_lang, idempotency_key=idempotency_key,
            )
        return StartResult(
            run_id=run_id, pid=proc_pid, outputs_dir=outputs_dir, log_path=log_path, config_path=config_path,
        )

    async def _maybe_reap(self, r: dict[str, Any]) -> dict[str, Any]:
        """If a registered runner is dead or its heartbeat is stale, flip it
        to INTERRUPTED (lazy reaper). Returns the row dict, mutated if reaped."""
        if r["state"] not in {"CREATED", "RUNNING"}:
            return r
        outputs_dir = self._legacy_safe_dir(r)
        if outputs_dir is None:      # a legacy id the rule refuses: no directory to look at, leave the row alone
            return r
        reason = await self._to_thread_anchored(
            _stale_or_dead_reason, r, outputs_dir,
            thread_id=r.get("thread_id"), outputs_dir=outputs_dir,
        )
        if reason:
            exp = "CREATED" if r["state"] == "CREATED" else "RUNNING"
            if await self._store.mark_interrupted(r["run_id"], reason, expected_state=exp):
                return {**r, "state": "INTERRUPTED", "interrupt_reason": reason}
        return r

    async def get_status(self, run_id: str) -> dict[str, Any] | None:
        """Return rich status dict for the chat UI."""
        r = await self._store.get_run(run_id)
        if r is None:
            return None
        r = await self._maybe_reap(r)
        cycles = await self._store.get_cycles(run_id)
        latest = cycles[-1] if cycles else None

        outputs_dir = self._dir_for(run_id, r)
        anchors = await self._anchors_for(thread_id=r.get("thread_id"), outputs_dir=outputs_dir)
        latest_state = await asyncio.to_thread(call_with_anchors, anchors, _load_latest_safe, outputs_dir)
        best_pfm = (
            latest_state.best_metric_values.get("proteoform_pass_count")
            if latest_state else None
        )
        metric_history = (
            latest_state.metric_history.get("proteoform_pass_count", [])
            if latest_state else []
        )

        out = {
            "run_id": r["run_id"],
            "state": r["state"],
            "queued": r["state"] == "CREATED" and await asyncio.to_thread(
                call_with_anchors, anchors, _is_queued, outputs_dir,
            ),
            "interrupt_reason": r.get("interrupt_reason"),
            "created_at": r["created_at"],
            "started_at": r["started_at"],
            "finished_at": r["finished_at"],
            "heartbeat_at": r.get("heartbeat_at"),
            "comparability_uncertain": bool(r["comparability_uncertain"]),
            "cycles_total": len(cycles),
            "cycles_completed": len([c for c in cycles if c["finished_at"]]),
            "latest_cycle_id": latest["cycle_id"] if latest else None,
            "latest_cycle_status": latest["status"] if latest else None,
            "best_proteoform_pass_count": best_pfm,
            "trajectory_proteoform_pass_count": metric_history,
            "outputs_dir": str(outputs_dir),
            "log_path": str(outputs_dir / "runner.log"),
        }
        out.update(await asyncio.to_thread(call_with_anchors, anchors, _run_overview, outputs_dir, latest_state))
        if out.get("harness") == "v2" and out["best_proteoform_pass_count"] is None:
            out["best_proteoform_pass_count"] = out.get("best_pfm")
        out["cycle_progress"] = await self._cycle_progress(r, cycles, out, outputs_dir, anchors=anchors)
        if latest and latest.get("status") == "degraded":
            records = await self._store.get_stage_outputs_for_cycle(run_id, latest["cycle_id"])
            for record in reversed(records):
                meta = record.get("metadata") or {}
                if meta.get("failed_stage"):
                    out["failed_stage"] = meta["failed_stage"]
                    out["failure_reason"] = out.get("failure_reason") or (
                        f"{meta['failed_stage']}: {meta.get('error') or meta.get('error_type') or record['summary']}")
                    break
        return out

    async def _cycle_progress(
        self, run: dict[str, Any], cycles: list[dict[str, Any]],
        overview: dict[str, Any], outputs_dir: Path, *, anchors: tuple[Path, ...] = (),
    ) -> dict[str, Any] | None:
        """Where a RUNNING run stands inside its current round (read-only).

        Stage records are written when a stage ends, so the current stage is the
        first one without a record. Trials finished so far are the distinct
        proposal directories of this round in the stage-diagnostics log.
        """
        if run["state"] != "RUNNING":
            return None
        if overview.get("harness") == "v2":
            return await self._v2_cycle_progress(cycles, overview, outputs_dir, anchors=anchors)
        latest = cycles[-1] if cycles else None
        if latest is not None and not latest["finished_at"]:
            phase = "cycle"
        elif latest is None and not overview.get("baseline_id"):
            phase = "baseline"
        else:
            max_cycles = (overview.get("budget") or {}).get("max_cycles")
            phase = "wrapup" if max_cycles and len(cycles) >= max_cycles else "between"
        out: dict[str, Any] = {"phase": phase, "cycle_id": None, "stages": list(CYCLE_STAGES),
                               "stages_done": [], "stage_current": None, "stage_since": None,
                               "block": None, "trials_planned": None, "trials_done": 0,
                               "trial_changes": []}
        if phase != "cycle":
            return out
        cycle_id = latest["cycle_id"]
        records = await self._store.get_stage_outputs_for_cycle(run["run_id"], cycle_id)
        done = [rec["stage_name"] for rec in records]
        stages = list(CYCLE_STAGES) + [n for n in done if n not in CYCLE_STAGES]
        out.update(cycle_id=cycle_id, stages=stages, stages_done=done,
                   stage_current=next((n for n in stages if n not in done), None),
                   stage_since=(records[-1]["emitted_at"] if records else latest["started_at"]))
        for rec in records:
            if rec["stage_name"] != "acquire":
                continue
            meta = rec.get("metadata") or {}
            picked = [c.get("changes") or {} for c in meta.get("pool") or [] if c.get("status") == "selected"]
            out.update(block=meta.get("block"), trials_planned=len(picked), trial_changes=picked)
        out["trials_done"] = await asyncio.to_thread(
            call_with_anchors, anchors, _cycle_trials_done, outputs_dir, cycle_id,
        )
        return out

    async def _v2_cycle_progress(
        self, cycles: list[dict[str, Any]], overview: dict[str, Any], outputs_dir: Path, *,
        anchors: tuple[Path, ...] = (),
    ) -> dict[str, Any]:
        meta = overview.get("program_metadata") or {}
        phases = list(meta.get("phase_names") or ())
        if not phases and overview.get("program_name"):
            phases = [str(overview["program_name"])]
        completed = list(overview.get("completed_phases") or ())
        cur_phase = overview.get("phase") or (phases[0] if phases else "running")
        ws = await asyncio.to_thread(call_with_anchors, anchors, _load_world_state_safe, outputs_dir)
        latest = cycles[-1] if cycles else None
        return {
            "harness": "v2",
            "phase": cur_phase,
            "completed_phases": completed,
            "cycle_id": latest["cycle_id"] if latest else (ws.cycle if ws is not None else 0),
            "stages": phases,
            "stages_done": completed,
            "stage_current": cur_phase,
            "stage_since": latest["started_at"] if latest else None,
            "block": cur_phase,
            "trials_planned": None,
            "trials_done": len(ws.query_trials()) if ws is not None else 0,
            "trial_changes": [],
        }

    async def _row_anchors(
        self, cache: dict[str | None, Path | None], row: dict[str, Any], run_dir: Path | None,
    ) -> tuple[Path, ...]:
        from .runner_proc import derive_workspace_candidates

        tid = row.get("thread_id")
        if tid not in cache:
            cache[tid] = await run_io.resolve_workspace_root(self._store, tid) if tid else None
        return derive_workspace_candidates(cache[tid], run_dir, self._outputs_root)

    async def list_runs(
        self, state_filter: str | None = None, limit: int = 20,
        *, thread_id: str | None = None, include_thread_id: bool = False,
    ) -> list[dict[str, Any]]:
        rows = await self._store.list_runs(
            state=state_filter, thread_id=thread_id,  # type: ignore[arg-type]
        )
        ws_cache: dict[str | None, Path | None] = {}
        out: list[dict[str, Any]] = []
        for r in rows[:limit]:
            r = await self._maybe_reap(r)
            run_dir = self._legacy_safe_dir(r)
            summary: dict[str, Any] = {}
            if run_dir:
                anchors = await self._row_anchors(ws_cache, r, run_dir)
                summary = await asyncio.to_thread(call_with_anchors, anchors, _list_summary, run_dir)
            out.append({
                "run_id": r["run_id"],
                "state": r["state"],
                "created_at": r["created_at"],
                "started_at": r["started_at"],
                "finished_at": r["finished_at"],
                **summary,
                **({"thread_id": r.get("thread_id")} if include_thread_id else {}),
            })
        return out

    async def thread_activity(self) -> dict[str, dict[str, Any]]:
        """Per owning thread: runs still RUNNING, and when the latest one ended
        and in which state — the sidebar's activity badges. Dead runners are
        reaped first, so a crashed run reads as ended, not running."""
        out: dict[str, dict[str, Any]] = {}
        last_order: dict[str, str] = {}
        ws_cache: dict[str | None, Path | None] = {}
        for r in await self._store.list_runs():
            tid = r.get("thread_id")
            if not tid:
                continue
            r = await self._maybe_reap(r)
            e = out.setdefault(tid, {"running": 0, "finished_at": None, "last_state": None})
            run_dir = self._legacy_safe_dir(r)
            if r["state"] == "RUNNING":
                e["running"] += 1
            elif r["state"] == "CREATED" and run_dir is not None:
                anchors = await self._row_anchors(ws_cache, r, run_dir)
                if (
                    await asyncio.to_thread(call_with_anchors, anchors, _is_queued, run_dir)
                    and await asyncio.to_thread(call_with_anchors, anchors, _runner_pid_state, run_dir) == "alive"
                ):
                    e["running"] += 1
            elif r["state"] in ("COMPLETED", "ABORTED", "INTERRUPTED"):
                # A reaped run has no finished_at; its last heartbeat is when it stopped.
                ended = r.get("finished_at") or r.get("heartbeat_at") or r.get("started_at")
                order = ended or r.get("created_at")
                if order and (tid not in last_order or order > last_order[tid]):
                    last_order[tid] = order
                    e["finished_at"], e["last_state"] = ended, r["state"]
        return out

    async def pause(self, run_id: str) -> dict[str, Any]:
        return await self._signal_state(run_id, "PAUSED", finished_at=False)

    async def abort(self, run_id: str, reason: str | None = None) -> dict[str, Any]:
        """Stop the run for good. ``reason`` (the caller's own words; none given means an
        external cancel) is kept in the run folder so status, results and the end notice say why."""
        res = await self._signal_state(run_id, "ABORTED", finished_at=True)
        # The cooperative flag is only observed at a cycle boundary, so a run
        # stuck mid-cycle (e.g. inside a long or failing LLM call) would keep
        # running and the UI would still show RUNNING. Forcefully stop the
        # detached runner so abort takes effect immediately.
        if not res.get("ok") or (r := await self._store.get_run(run_id)) is None:
            return res
        d = self._dir_for(run_id, r)
        anchors = await self._anchors_for(thread_id=r.get("thread_id"), outputs_dir=d)
        await asyncio.to_thread(call_with_anchors, anchors, _write_abort_reason, d, reason)
        if res.get("previous_state") != "CREATED" or not await asyncio.to_thread(
            call_with_anchors, anchors, _is_queued, d,
        ):
            with multi_anchor_scope(anchors):
                await _stop_runner(d)
        return res

    async def finish(self, run_id: str) -> dict[str, Any]:
        """Ask the run to stop exploring and conclude (verify, adopt) at its next cycle boundary.

        Unlike pause and abort the run ends with a conclusion. A run with no live
        runner (paused or interrupted) only records the request: it is carried out
        by the first cycle boundary of the next resume.
        """
        from .steering import request_finish
        r = await self._store.get_run(run_id)
        if r is None:
            raise ValueError(f"run not found: {run_id}")
        if r["state"] in ("COMPLETED", "ABORTED"):
            return {"ok": False, "reason": f"already terminal: {r['state']}"}
        outputs_dir = self._dir_for(run_id, r)
        anchors = await self._anchors_for(thread_id=r.get("thread_id"), outputs_dir=outputs_dir)
        await asyncio.to_thread(call_with_anchors, anchors, request_finish, outputs_dir)
        pid_state = await asyncio.to_thread(call_with_anchors, anchors, _runner_pid_state, outputs_dir)
        alive = pid_state == "alive" or (r["state"] == "RUNNING" and pid_state == "absent")
        return {
            "ok": True, "previous_state": r["state"], "new_state": r["state"],
            "runner_alive": alive,
            "note": ("the cycle in flight completes, then the run verifies on the held-out "
                     "half and concludes" if alive else
                     "no runner is running; the finish takes effect when the run is resumed"),
        }

    async def _kill_anchors(
        self, d: Path, thread_id: str | None, workspace_root: Path | str | None,
    ) -> tuple[Path, ...]:
        ws_root = workspace_root
        if ws_root is None and thread_id:
            ws_root = await run_io.resolve_workspace_root(self._store, thread_id)
        if ws_root is None:
            ws_root = await resolve_registered_workspace_for_path(self._store, d)
        if ws_root is None:
            return ()
        registered = await list_registered_workspaces(self._store)
        return derive_workspace_candidates(Path(ws_root), d, registered_workspaces=registered)

    async def kill_runner(
        self,
        outputs_dir: str | Path,
        timeout: float = 30.0,
        *,
        thread_id: str | None = None,
        workspace_root: Path | str | None = None,
    ) -> bool:
        """Session deletion: end the runner of a run whose rows are already deleted, and wait
        until it has exited. True when it is gone (``absent`` is not proof of a live one);
        False when it is still alive after ``timeout`` or when anchor/path checks refuse."""
        d = Path(outputs_dir)
        anchors = await self._kill_anchors(d, thread_id, workspace_root)
        if matching_anchor(d, anchors) is None:
            logger.warning("refusing kill_runner for %s: no verified anchor covers directory", d)
            return False
        try:
            if await asyncio.to_thread(call_with_anchors, anchors, _strict_runner_pid_state, d) == "alive":
                with multi_anchor_scope(anchors):
                    await _stop_runner(d)
            deadline = time.monotonic() + timeout
            while await asyncio.to_thread(call_with_anchors, anchors, _strict_runner_pid_state, d) == "alive":
                if time.monotonic() >= deadline:
                    return False
                await asyncio.sleep(0.2)
        except beneath_io.BeneathPathError as exc:
            logger.warning("refusing kill_runner for %s: %s", d, exc)
            return False
        return True

    async def restore_paused(self, run_id: str) -> str:
        """Session deletion refused: put back a run that the stop phase paused.

        A pause is only a flag the runner reads at its next cycle boundary, so the old
        runner may still be alive (mid-cycle). Then the state goes back to RUNNING and
        NOTHING is started: a second runner on the same run would repeat tools and break
        the checkpoint. Only a runner that has already exited is started again. The
        runner is looked at again after the state change, for one that left in between.
        Returns ``kept`` | ``respawned`` | ``skipped``."""
        r = await self._store.get_run(run_id)
        if r is None or r["state"] != "PAUSED":
            return "skipped"
        d = self._dir_for(run_id, r)
        anchors = await self._anchors_for(thread_id=r.get("thread_id"), outputs_dir=d)
        if await asyncio.to_thread(call_with_anchors, anchors, _runner_pid_state, d) == "alive":
            await self._store.update_run_state(run_id, "RUNNING", expected_state="PAUSED")
            if await asyncio.to_thread(call_with_anchors, anchors, _runner_pid_state, d) == "alive":
                return "kept"
        await self.resume(run_id)
        return "respawned"

    async def resume(
        self, run_id: str, max_cycles: int | None = None, *,
        request_id: str | None = None, notify: int | None = None, ui_lang: str | None = None,
    ) -> StartResult:
        """Re-spawn the runner; CLI handles checkpoint resume."""
        r = await self._store.get_run(run_id)
        if r is None:
            raise ValueError(f"run not found: {run_id}")
        r = await self._maybe_reap(r)
        if r["state"] not in ("PAUSED", "RUNNING", "INTERRUPTED"):
            raise ValueError(f"cannot resume from state={r['state']}")
        deletion_gate.ensure_not_deleting(r.get("thread_id"))   # P0-11
        outputs_dir = self._dir_for(run_id, r)
        cfg = await self._require_config(run_id, outputs_dir, thread_id=r.get("thread_id"))
        res = await self._locked_resume(run_id, outputs_dir, cfg, max_cycles)
        if hasattr(self._store, "mark_resumed_in_runs"):
            await self._store.mark_resumed_in_runs(run_id, notify=notify, request_id=request_id,
                                                   update_request_id=(request_id is not None), ui_lang=ui_lang)
        return res

    async def _ensure_old_runner_stopped(
        self, run_id: str, outputs_dir: Path, *, state: str, anchors: tuple[Path, ...] = (),
    ) -> None:
        if await asyncio.to_thread(
            call_with_anchors, anchors, _runner_pid_state_for_run, outputs_dir, run_id,
        ) != "alive":
            return
        if state == "RUNNING":
            raise ValueError("run already has a live runner")
        with multi_anchor_scope(anchors):
            if await _wait_runner_gone(outputs_dir, RESUME_GRACE_SECONDS, run_id=run_id):
                return
            await _stop_runner(outputs_dir)
            if not await _wait_runner_gone(outputs_dir, RESUME_GRACE_SECONDS, run_id=run_id):
                raise RuntimeError("old runner did not exit; not starting a second one")

    async def _locked_resume(self, run_id: str, outputs_dir: Path, cfg: Path, max_cycles: int | None) -> StartResult:
        async with self._resume_lock(run_id):
            r = await self._store.get_run(run_id)
            if r is None or r["state"] not in ("PAUSED", "RUNNING", "INTERRUPTED"):
                raise ValueError(f"cannot resume from state={r['state'] if r else 'missing'}")
            tid = str(r.get("thread_id") or "")
            anchors = await self._anchors_for(thread_id=tid or None, outputs_dir=outputs_dir)
            await self._ensure_old_runner_stopped(run_id, outputs_dir, state=r["state"], anchors=anchors)
            return await self._respawn(
                run_id, outputs_dir, cfg, max_cycles,
                thread_id=tid, expected_state=r["state"],
            )

    def _resume_lock(self, run_id: str) -> asyncio.Lock:
        return self._resume_locks.setdefault(run_id, asyncio.Lock())

    async def register_end_notice(
        self, result: StartResult, *, request_id: str | None = None, notify: int = 1,
        ui_lang: str | None = None, idempotency_key: str | None = None,
    ) -> bool:
        """Persist autosearch wake targeting on ``runs`` (panel sets notify=0)."""
        from topdown_agent.agent import run_wake

        if hasattr(self._store, "set_wake_target"):
            await self._store.set_wake_target(
                result.run_id, notify=notify, request_id=request_id, update_request_id=True,
                ui_lang=ui_lang, idempotency_key=idempotency_key,
            )
        return bool(notify and run_wake.available())

    async def finish_cancelled_wake(self, thread_id: str, info: dict[str, Any]) -> None:
        """Persist autosearch wake targeting after cancellation mid-start or mid-resume."""
        if not thread_id or not hasattr(self._store, "ensure_autosearch_wake"):
            return
        if info.get("resumed"):
            rid = str(info["run_id"])
            await self._store.mark_resumed_in_runs(
                rid, notify=1, request_id=info.get("request_id"), update_request_id=True,
                ui_lang=info.get("ui_lang"), idempotency_key=info.get("idempotency_key"))
            return
        target = self._resolve_cancelled_target(thread_id, info.get("res"))
        if target is None and info.get("before_ids") is not None:
            target = await self._find_new_thread_run(thread_id, info["before_ids"])
        if target is None:
            return
        rid, out_dir = target
        created_placeholder = await self._store.ensure_autosearch_wake(
            rid, thread_id=thread_id, outputs_dir=out_dir, wake={
                "request_id": info.get("request_id"), "notify": 1,
                "ui_lang": info.get("ui_lang"), "idempotency_key": info.get("idempotency_key")})
        if created_placeholder and out_dir:
            task_lifecycle.track(asyncio.create_task(_watch_unregistered_autosearch(
                self._store, rid, Path(out_dir), AUTOSEARCH_REGISTER_TIMEOUT_SECONDS,
                thread_id=thread_id,
            )))

    def _resolve_cancelled_target(self, thread_id: str, started_res: Any) -> tuple[str, str] | None:
        if started_res is not None:
            return str(started_res.run_id), str(getattr(started_res, "outputs_dir", "") or "")
        popped = self.pop_interrupted_spawn(thread_id)
        return (str(popped[0]), str(popped[1])) if popped is not None else None

    async def _find_new_thread_run(self, thread_id: str, before_ids: set[str]) -> tuple[str, str] | None:
        for row in await self._store.list_runs(thread_id=thread_id):
            if row["run_id"] not in before_ids:
                return str(row["run_id"]), str(row.get("outputs_dir") or "")
        return None

    async def _respawn(
        self, run_id: str, outputs_dir: Path, cfg: Path, max_cycles: int | None,
        *, thread_id: str = "", expected_state: RunState,
    ) -> StartResult:
        log_path = outputs_dir / "runner.log"
        anchors = await self._anchors_for(thread_id=thread_id or None, outputs_dir=outputs_dir)
        cmd = [sys.executable, "-u", "-m", "topdown_agent.cli.run", *self._queue_store_args(),
               "resume", run_id, "--from-bridge", "--config", str(cfg), "--outputs", str(outputs_dir.parent),
               *_cli_anchor_args(anchors)]
        if max_cycles is not None:
            cmd.extend(["--max-cycles", str(max_cycles)])
        _RUNNERS.pop(str(outputs_dir), None)
        await asyncio.to_thread(call_with_anchors, anchors, _clear_run_markers, outputs_dir)
        await self._store.update_run_state(
            run_id, "CREATED", expected_state=expected_state, clear_finished_at=True,
        )
        try:
            with multi_anchor_scope(anchors):
                proc_pid = await _respawn_runner(
                    log_path=log_path, cmd=cmd, cwd=str(Path(__file__).resolve().parents[3]),
                )
        except Exception as exc:
            if getattr(exc, "not_started", False):
                try:
                    await self._store.mark_interrupted(run_id, "spawn_failed", expected_state="CREATED")
                except Exception:
                    logger.exception("failed to restore interrupted state after runner launch failed")
            raise
        await self._track_spawn_wait(
            thread_id, run_id, outputs_dir, self._await_respawn_queued(run_id, outputs_dir, anchors=anchors),
        )
        return StartResult(run_id=run_id, pid=proc_pid, outputs_dir=outputs_dir, log_path=log_path, config_path=cfg)

    def _queue_store_args(self) -> list[str]:
        args = self._store_args()
        # A backend runner uses RPC, but still needs the common DB directory
        # to share the queue across different workspaces.
        return ["--db", str(self._db_path), *args] if "--backend" in args else args

    async def retry_latest_degraded(self, run_id: str) -> StartResult:
        """Re-run the most recent cycle when it degraded.

        Only valid when the run is stopped (not RUNNING) and its latest cycle
        is degraded. Rewinds exactly one cycle: deletes that cycle's DB row,
        per-stage outputs, and checkpoint file, then resumes — the runner's
        load_latest now returns the previous cycle's state, so it re-runs the
        degraded cycle. Nothing after it is discarded (it is the last cycle).
        """
        r = await self._store.get_run(run_id)
        if r is None:
            raise ValueError(f"run not found: {run_id}")
        if r["state"] == "RUNNING":
            raise ValueError("cannot retry a running run")
        cycles = await self._store.get_cycles(run_id)
        if not cycles or cycles[-1]["status"] != "degraded":
            raise ValueError("latest cycle is not degraded; nothing to retry")
        n = cycles[-1]["cycle_id"]
        outputs_dir = self._dir_for(run_id, r)
        await self._require_config(run_id, outputs_dir, thread_id=r.get("thread_id"))
        # Acquire state via CAS before removing the degraded cycle or checkpoint.
        await self._store.update_run_state(run_id, "PAUSED", expected_state=r["state"])
        await self._store.delete_cycle(run_id, n)
        ckpt = CheckpointManager(outputs_dir)
        await self._to_thread_anchored(ckpt.delete_cycle, n, thread_id=r.get("thread_id"), outputs_dir=outputs_dir)
        return await self.resume(run_id)

    async def _signal_state(self, run_id: str, target: str, finished_at: bool) -> dict[str, Any]:
        if (r := await self._store.get_run(run_id)) is None:
            raise ValueError(f"run not found: {run_id}")
        if r["state"] in ("COMPLETED", "ABORTED"):
            return {"ok": False, "reason": f"already terminal: {r['state']}"}
        await self._store.update_run_state(
            run_id, target, expected_state=r["state"], finished_at=finished_at,  # type: ignore[arg-type] -- caller guarantees RunState string
        )
        return {"ok": True, "previous_state": r["state"], "new_state": target,
                "note": "signal observed at next cycle boundary"}

    async def _run_dir_ctx(self, run_id: str) -> tuple[Path, str | None]:
        r = await self._store.get_run(run_id)
        return self._dir_for(run_id, r), (r.get("thread_id") if r else None)

    async def read_scratch(self, run_id: str) -> list[dict[str, Any]]:
        outputs_dir, tid = await self._run_dir_ctx(run_id)
        sp = ScratchPad(outputs_dir, run_id)
        entries = await self._to_thread_anchored(sp.list, thread_id=tid, outputs_dir=outputs_dir)
        return [
            {
                "entry_id": e.entry_id,
                "cycle_id": e.cycle_id,
                "tool": e.tool,
                "section": e.section,
                "content": e.content,
                # The note and its evidence line, separated (content keeps both).
                "body": split_evidence(e.content)[0],
                "evidence": split_evidence(e.content)[1],
            }
            for e in entries
        ]

    async def list_trials(self, run_id: str) -> dict[str, Any]:
        """The trial ledger (engine 3) with single-knob paired effects and the
        measured evidence the reasoning stages read. Empty for older runs."""
        outputs_dir, tid = await self._run_dir_ctx(run_id)
        return await self._to_thread_anchored(_trials_view, outputs_dir, thread_id=tid, outputs_dir=outputs_dir)

    async def list_steering(self, run_id: str) -> list[dict[str, Any]]:
        outputs_dir, tid = await self._run_dir_ctx(run_id)
        return await self._to_thread_anchored(
            _read_steering_records, outputs_dir, thread_id=tid, outputs_dir=outputs_dir,
        )

    # ── extended methods for the frontend panel ──────────────────────────
    async def list_cycles(self, run_id: str) -> list[dict[str, Any]]:
        """Cycle history with stage_outputs decoded from JSON."""
        rows = await self._store.get_cycles(run_id)
        out: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            raw = d.pop("stage_outputs_json", None)
            try:
                d["stage_outputs"] = json.loads(raw) if raw else {}
            except (json.JSONDecodeError, TypeError):
                d["stage_outputs"] = {}
            out.append(d)
        return out

    async def list_cycle_stages(
        self, run_id: str, cycle_id: int,
    ) -> list[dict[str, Any]]:
        """Per-stage outputs for one cycle (Reasoning UI)."""
        return await self._store.get_stage_outputs_for_cycle(run_id, cycle_id)

    async def list_hypotheses(self, run_id: str) -> list[dict[str, Any]]:
        """All hypotheses emitted across the run, each with its verdict trail."""
        return await self._store.get_hypotheses_for_run(run_id)

    async def get_hypothesis_detail(
        self, run_id: str, hypothesis_id: str,
    ) -> dict[str, Any] | None:
        hyps = await self._store.get_hypotheses_for_run(run_id)
        for h in hyps:
            if h.get("hypothesis_id") == hypothesis_id:
                return h
        return None

    async def read_config(self, run_id: str) -> dict[str, Any]:
        """Return raw yaml text + parsed dict for the run's saved config."""
        outputs_dir, tid = await self._run_dir_ctx(run_id)
        import yaml

        text = await self._to_thread_anchored(
            _read_config_yaml_text, outputs_dir, run_id, thread_id=tid, outputs_dir=outputs_dir,
        )
        return {"yaml_text": text, "parsed": yaml.safe_load(text)}

    async def get_param_axes(self, run_id: str) -> list[dict[str, Any]]:
        """Derive parameter axes from sweep_proposals.op_args_json.

        Returns one entry per parameter that has at least 2 distinct values,
        e.g. [{"name": "mass_error_tolerance", "values": [10, 15, 20]}].
        """
        async with self._store.read() as db, db.execute(
            "SELECT op_args_json FROM sweep_proposals WHERE run_id = ?",
            (run_id,),
        ) as cur:
            rows = await cur.fetchall()
        seen: dict[str, list[Any]] = {}
        for r in rows:
            try:
                args = json.loads(r["op_args_json"])
            except (json.JSONDecodeError, TypeError):
                continue
            if not isinstance(args, dict):
                continue
            for k, v in args.items():
                if isinstance(v, (dict, list)):
                    continue
                bucket = seen.setdefault(k, [])
                if v not in bucket:
                    bucket.append(v)
        return [{"name": k, "values": v} for k, v in seen.items() if len(v) >= 2]

    async def soft_delete(self, run_id: str) -> dict[str, Any]:
        """Mark run deleted_at; UI hides it. Outputs/ files are kept."""
        r = await self._store.get_run(run_id)
        if r is None:
            raise ValueError(f"run not found: {run_id}")
        await self._store.mark_deleted(run_id)
        return {"ok": True, "run_id": run_id}

    async def read_log_tail(self, run_id: str, n_lines: int = 50) -> str:
        outputs_dir, tid = await self._run_dir_ctx(run_id)
        return await self._to_thread_anchored(
            _read_log_tail_beneath, outputs_dir, n_lines, thread_id=tid, outputs_dir=outputs_dir,
        )

    # ---- result interfaces (P5): structured outputs for agent / UI ----
    async def get_results(self, run_id: str, *, workspace_root: str | None = None) -> dict[str, Any] | None:
        """Structured final results (best params + PFM@1%FDR + diagnostics), or None until finalized."""
        row = await self._store.get_run(run_id)
        d = self._dir_for(run_id, row)
        anchors = await self._anchors_for(thread_id=row.get("thread_id") if row else None, outputs_dir=d)
        results = await asyncio.to_thread(call_with_anchors, anchors, self._read_json, d, "results.json")
        if results is None:
            reason = await asyncio.to_thread(call_with_anchors, anchors, _read_abort_reason, d)
            if reason:
                results = {"run_id": run_id, "stop_reason": reason, "final": None, "verification": None}
        elif isinstance(results, dict):
            reason = await asyncio.to_thread(call_with_anchors, anchors, _stop_reason, d, results)
            if reason != results.get("stop_reason"):
                results = {**results, "stop_reason": reason}
            results = await asyncio.to_thread(call_with_anchors, anchors, _v2_results_enrichment, d, results)
        return attach_autosearch_eligibility(row, results, workspace_root=workspace_root)

    async def get_world_state(self, run_id: str) -> dict[str, Any] | None:
        """Return confined Search Harness v2 WorldState dict for *run_id*, or None if absent."""
        row = await self._store.get_run(run_id)
        if row is None:
            return None
        d = self._dir_for(run_id, row)
        return await self._to_thread_anchored(_world_state_view, d, thread_id=row.get("thread_id"), outputs_dir=d)

    async def get_evidence(self, run_id: str, *, kind: str | None = None) -> dict[str, Any] | None:
        """Return confined faceted Search Harness v2 evidence for *run_id*, optionally filtered by *kind*."""
        row = await self._store.get_run(run_id)
        if row is None:
            return None
        d = self._dir_for(run_id, row)
        ev = await self._to_thread_anchored(_evidence_view, d, kind, thread_id=row.get("thread_id"), outputs_dir=d)
        if ev is not None:
            return ev
        return {
            "run_id": run_id,
            "program_name": None,
            "kind_filter": kind,
            "count": 0,
            "total_count": 0,
            "by_kind": {},
            "evidence": [],
        }

    async def get_candidate_modifications(self, run_id: str) -> dict[str, Any] | None:
        """Open-search output (FR-6): recovered known PTMs + candidate-novel masses."""
        d, tid = await self._run_dir_ctx(run_id)
        return await self._to_thread_anchored(
            self._read_json, d, "candidate_modifications.json", thread_id=tid, outputs_dir=d,
        )

    def _read_json(self, run_dir: Path, name: str) -> dict[str, Any] | None:
        return run_io.read_json_beneath(run_dir, name)

    async def inject_steering(self, run_id: str, directive: str) -> dict[str, Any]:
        """Non-blocking human steering (FR-13): the running loop picks the
        directive up at its next cycle boundary."""
        from .steering import inject_steering as _inject

        d, tid = await self._run_dir_ctx(run_id)
        await self._to_thread_anchored(_inject, d, directive, thread_id=tid, outputs_dir=d)
        return {"run_id": run_id, "directive": directive, "status": "queued"}


def _cli_anchor_args(anchors: tuple[Path, ...]) -> list[str]:
    return [arg for anchor in anchors for arg in ("--anchor", str(anchor))]


def _clear_run_markers(outputs_dir: Path) -> None:
    for name in ("runner.pid", "queue.json"):
        with suppress(FileNotFoundError):
            beneath_io.drop_entry(outputs_dir, name)


def _read_steering_records(outputs_dir: Path) -> list[dict[str, Any]]:
    try:
        text = run_io.read_text_beneath(outputs_dir, "steering.jsonl")
    except FileNotFoundError:
        return []
    out: list[dict[str, Any]] = []
    for line in text.splitlines():
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if isinstance(d, dict) and d.get("directive"):
            out.append({"ts": d.get("ts"), "directive": d["directive"]})
    return out


def _read_config_yaml_text(outputs_dir: Path, run_id: str) -> str:
    try:
        return run_io.read_text_beneath(outputs_dir, "config.yaml")
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"config not found: {run_id}") from exc


def _read_log_tail_beneath(outputs_dir: Path, n_lines: int) -> str:
    try:
        text = run_io.read_text_beneath(outputs_dir, "runner.log", errors="replace")
    except (OSError, beneath_io.BeneathPathError):
        return ""
    return "\n".join(text.splitlines()[-n_lines:])


def _runner_env() -> dict[str, str]:
    """Build runner subprocess environment (isolated here for lint baseline)."""
    return {**os.environ, **windows_required_env()}


def _build_config_yaml(
    *,
    run_id: str,
    dataset_path: str = "",
    fasta_path: str,
    feature_path: str | None,
    goal: dict[str, Any] | None,
    max_cpu_hours: float,
    max_wall_clock_hours: float,
    max_disk_gb: float,
    aggregate: str,
    mzml_path: str | None = None,
    confirmation_runs: int = 1,
    thread_id: str = "",
    mode: str | None = None,
    objective: str | None = None,
    validation: str | None = None,
    fixed_params: dict[str, dict[str, Any]] | None = None,
    depth_gate: int | None = None,
    proposer: str | None = None,
    split_salt: str | None = None,
    program_name: str | None = None, harness: str | None = None,
    pipeline: dict[str, Any] | None = None, template: str | None = None,
    phases: list[dict[str, Any]] | None = None, variant_table_path: str | None = None,
) -> str:
    """Render YAML from validated params. Goal is a dict matching goal_dsl parser."""
    import yaml

    payload: dict[str, Any] = {
        "run_id": run_id,
        "fasta_path": fasta_path,
        "budget": {
            "max_cpu_hours": max_cpu_hours,
            "max_wall_clock_hours": max_wall_clock_hours,
            "max_disk_gb": max_disk_gb,
        },
        "aggregate": aggregate,
        "confirmation_runs": confirmation_runs,
        "validation": validation or "holdout",
    }
    implies_v2 = bool(
        program_name is not None or pipeline is not None or template is not None or phases is not None
    )
    optional_truthy = (
        ("thread_id", thread_id), ("dataset_path", dataset_path), ("feature_path", feature_path),
        ("mzml_path", mzml_path), ("mode", mode), ("objective", objective),
        ("fixed_params", fixed_params), ("proposer", proposer), ("split_salt", split_salt),
        ("harness", harness or ("v2" if implies_v2 else None)),
        ("variant_table_path", variant_table_path),
    )
    for key, val in optional_truthy:
        if val:
            payload[key] = val
    for key, val in (
        ("goal", goal), ("depth_gate", depth_gate), ("program_name", program_name),
        ("pipeline", pipeline), ("template", template), ("phases", phases),
    ):
        if val is not None:
            payload[key] = val
    return yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)


def _log_tail(path: Path, n: int) -> str:
    try:
        root, rel = run_io.beneath_loc(path)
        text = run_io.read_text_beneath(root, rel, errors="replace")
        return "\n".join(text.splitlines()[-n:])
    except (OSError, beneath_io.BeneathPathError):
        return "(no runner log)"
