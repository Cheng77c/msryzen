"""SQLite access layer for sweep_runs / sweep_cycles / sweep_proposals.

Wraps the JobStore so we share the same state database. Adds typed
inserts/queries for the Auto-Sweep Runner tables. The run's output directory is
stored as a root id plus a path relative to it (``repos.threads.locate``); rows
are returned with it rebuilt as ``outputs_dir`` (and ``final_report_path``).

See docs/superpowers/specs/2026-05-17-auto-sweep-runner-design.md (removed in X-TIDY1; see git history) §9.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from typing import Any, Literal

from topdown_agent.repos import sweeps
from topdown_agent.repos.sweeps import CycleStatus as CycleStatus
from topdown_agent.repos.sweeps import ProposalDecision as ProposalDecision
from topdown_agent.repos.sweeps import RunState as RunState
from topdown_agent.repos.sweeps import SweepConflictError as SweepConflictError
from topdown_agent.repos.threads import realpaths, root_join, root_paths
from topdown_agent.runtime import run_table, thread_events
from topdown_agent.runtime.store import JobStore

_log = logging.getLogger(__name__)

_SWEEP_STATE_MAP: dict[str, tuple[str, bool]] = {
    "CREATED": (run_table.QUEUED, False),
    "RUNNING": (run_table.RUNNING, False),
    "FALLBACK_TAKEN": (run_table.RUNNING, False),
    "AWAITING_APPROVAL": (run_table.NEEDS_DECISION, False),
    "PAUSED": (run_table.INTERRUPTED, False),
    "INTERRUPTED": (run_table.INTERRUPTED, True),
    "COMPLETED": (run_table.COMPLETED, True),
    "ABORTED": (run_table.FAILED, True),
}


def parse_run_metadata(raw: str | None) -> dict[str, Any]:
    """Decode a ``runs.metadata_json`` blob into a dict (empty dict on malformed JSON)."""
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


async def find_autosearch_run(db: Any, run_id: str) -> dict[str, Any] | None:
    """Return the latest ``runs`` row mirroring ``run_id`` (including resumed attempt rows)."""
    async with db.execute(
        "SELECT run_id, kind, thread_id, request_id, notify, state, attempt, "
        "backgrounded_at, idempotency_key, metadata_json FROM runs "
        "WHERE run_id = ? OR (kind = 'autosearch' AND json_extract(metadata_json, '$.sweep_run_id') = ?) "
        "ORDER BY attempt DESC, rowid DESC LIMIT 1",
        (run_id, run_id),
    ) as cur:
        r = await cur.fetchone()
    return dict(r) if r is not None else None


async def autosearch_latest_and_sweep(conn: Any, run_id: str) -> tuple[str, int | None]:
    """Return ``(logical_sweep_id, latest_attempt)`` for an autosearch ``runs.run_id``."""
    async with conn.execute("SELECT metadata_json FROM runs WHERE run_id = ?", (run_id,)) as cur:
        row = await cur.fetchone()
    sweep_id = str(parse_run_metadata(row["metadata_json"] if row is not None else None).get("sweep_run_id") or run_id)
    latest = await find_autosearch_run(conn, sweep_id)
    return sweep_id, (int(latest["attempt"]) if latest is not None else None)


async def resolve_autosearch_run_id(store: Any, run_id: str) -> str:
    """Resolve the active/latest ``runs.run_id`` for ``run_id`` from ``JobStore``."""
    if not hasattr(store, "read"):
        return run_id
    async with store.read() as db:
        row = await find_autosearch_run(db, run_id)
    return str(row["run_id"]) if row is not None else run_id


async def resolve_autosearch_replay_meta(store: Any, run_id: str) -> tuple[str, str | None]:
    """Return ``(logical_sweep_id, outputs_dir)`` for a replayed autosearch ``runs.run_id``."""
    if not hasattr(store, "read"):
        return run_id, None
    async with store.read() as db:
        row = await find_autosearch_run(db, run_id)
    if row is None:
        return run_id, None
    meta = parse_run_metadata(row["metadata_json"])
    return str(meta.get("sweep_run_id") or row["run_id"]), meta.get("outputs_dir")


async def _open_autosearch_attempt(db: Any, row: Any, *, sweep_id: str) -> str:
    """Insert a fresh RUNNING ``runs`` attempt row when resuming a finalized autosearch."""
    meta = parse_run_metadata(row["metadata_json"])
    logical_id = str(meta.get("sweep_run_id") or sweep_id)
    next_attempt = int(row["attempt"] or 1) + 1
    new_id = f"{logical_id}:a{next_attempt}"
    while await run_table.get_run(db, run_id=new_id) is not None:
        next_attempt += 1
        new_id = f"{logical_id}:a{next_attempt}"
    await run_table.insert_run(
        db, run_id=new_id, thread_id=str(row["thread_id"]), request_id=row["request_id"],
        kind="autosearch", state=run_table.RUNNING, notify=int(row["notify"]), attempt=next_attempt,
        backgrounded_at=None, metadata={**meta, "sweep_run_id": logical_id},
    )
    return new_id


async def _sync_autosearch_insert(
    db: Any, run_id: str, sweep_state: str, thread_id: str, *,
    outputs_dir: str | None = None, wake: dict[str, Any] | None = None,
) -> None:
    target = _SWEEP_STATE_MAP.get(sweep_state, (run_table.RUNNING, False))[0]
    if (existing := await find_autosearch_run(db, run_id)) is not None:
        if existing["state"] == run_table.QUEUED and target != run_table.QUEUED:
            await run_table.apply_transition(
                db, str(existing["run_id"]), target, expect=run_table.QUEUED, _enqueue_notice=False,
            )
        return
    w, init = wake or {}, run_table.QUEUED if sweep_state == "CREATED" else run_table.RUNNING
    meta = {k: v for k, v in (("outputs_dir", outputs_dir), ("ui_lang", w.get("ui_lang"))) if v} or None
    await run_table.insert_run(
        db, run_id=run_id, thread_id=thread_id or "_standalone", request_id=w.get("request_id"),
        kind="autosearch", idempotency_key=w.get("idempotency_key"),
        state=init, notify=w.get("notify", 0), backgrounded_at=w.get("backgrounded_at"), metadata=meta,
    )
    if target != init:
        await run_table.apply_transition(db, run_id, target, expect=init, _enqueue_notice=False)


async def _sync_autosearch_state(
    db: Any, run_id: str, sweep_state: str, *, error_code: str | None = None,
    error_message: str | None = None, _allow_same_interrupted: bool = False,
) -> str | None:
    row, mapped = await find_autosearch_run(db, run_id), _SWEEP_STATE_MAP.get(sweep_state)
    if row is None or mapped is None:
        return None
    target_id, (to, enqueue), cur_state = str(row["run_id"]), mapped, row["state"]
    if cur_state == to:
        if _allow_same_interrupted and to == run_table.INTERRUPTED:
            return await run_table.set_autosearch_wake(db, target_id)
        return None
    if to == run_table.QUEUED:
        _log.warning("skipping autosearch mirror re-queue %s: %s -> %s (sweep=%s)", target_id, cur_state, to, run_id)
        return None
    if cur_state in run_table.FINAL_STATES:
        if to == run_table.RUNNING:
            new_id = await _open_autosearch_attempt(db, row, sweep_id=run_id)
            _log.info("opened new autosearch mirror attempt %s from terminal %s (%s)", new_id, target_id, cur_state)
        else:
            _log.warning(
                "skipping autosearch mirror terminal %s: %s -> %s (sweep=%s)", target_id, cur_state, to, run_id,
            )
        return None
    if sweep_state == "PAUSED" and cur_state not in run_table.ACTIVE_STATES:
        _log.warning("skipping PAUSED mirror on non-active %s (%s, sweep=%s)", target_id, cur_state, run_id)
        return None
    if cur_state == run_table.QUEUED and to not in run_table.TRANSITIONS[run_table.QUEUED]:
        await run_table.apply_transition(
            db, target_id, run_table.RUNNING, expect=run_table.QUEUED, _enqueue_notice=False,
        )
        cur_state = run_table.RUNNING
    if to not in run_table.TRANSITIONS.get(cur_state, frozenset()):
        _log.warning("skipping illegal autosearch mirror %s: %s -> %s (sweep=%s)", target_id, cur_state, to, run_id)
        return None
    code = None if to == run_table.RUNNING else error_code
    moved = await run_table.apply_transition(
        db, target_id, to, expect=cur_state, error_code=code, error_message=error_message, _enqueue_notice=enqueue,
    )
    return str(row["thread_id"]) if moved and enqueue else None


async def _with_paths(db: Any, rows: list[Any]) -> list[dict[str, Any]]:
    """Rows as dicts with ``outputs_dir`` and ``final_report_path`` rebuilt from the root."""
    roots = await root_paths(db, [r["outputs_root_id"] for r in rows])
    out = []
    for r in rows:
        d = dict(r)
        root_abs = roots.get(d.pop("outputs_root_id")) if r["outputs_root_id"] else None
        rel, report = d.pop("outputs_rel"), d.pop("final_report_rel")
        d["outputs_dir"] = root_join(root_abs, rel) if root_abs is not None else None
        d["final_report_path"] = root_join(root_abs, report) if root_abs is not None and report else None
        out.append(d)
    return out


def _notify_outbox(kick_tid: str | None) -> None:
    if kick_tid:
        run_table.kick_outbox(kick_tid)
        thread_events.publish(kick_tid, "jobs")


class ExperimentalistStore:
    """Thin typed wrapper over JobStore for sweep_* tables.

    Concurrency: relies on JobStore's existing connection serialization (the
    underlying aiosqlite connection is single-writer).
    """

    def __init__(self, job_store: JobStore) -> None:
        self._js = job_store

    @property
    def job_store(self) -> JobStore:
        """The JobStore this wraps (the runner reads the thread table through its database)."""
        return self._js

    def read(self) -> Any:
        """Locked read access to the shared connection (JobStore.read())."""
        return self._js.read()

    # ---- runs ----
    async def insert_run(
        self,
        run_id: str,
        config_json: str,
        state: RunState = "CREATED",
        *,
        thread_id: str | None = None,
        outputs_dir: str | None = None,
        wake: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Insert a run of ``thread_id``; return the existing row on exact replay.

        Raises:
            WorkspaceNotSelectedError: The thread has no workspace (an output
                directory cannot be stored, and every run belongs to a thread).
            SweepConflictError: ``run_id`` exists with different parameters.
        """
        reals = await realpaths([outputs_dir])
        async with self._js.transaction() as db:
            replayed = await sweeps.insert_run(
                db, run_id, config_json, state, thread_id, (outputs_dir, reals),
            )
            if replayed is not None:
                return (await _with_paths(db, [replayed]))[0]
            await _sync_autosearch_insert(
                db, run_id, state, thread_id or "_standalone", outputs_dir=outputs_dir, wake=wake,
            )
        return None

    async def update_run_state(
        self,
        run_id: str,
        state: RunState,
        *,
        expected_state: RunState | Sequence[RunState],
        finished_at: bool = False,
        clear_finished_at: bool = False,
        final_report_path: str | None = None,
        last_user_response: bool = False,
        comparability_uncertain: bool | None = None,
    ) -> None:
        async with self._js.transaction() as db:
            await sweeps.update_run_state(
                db, run_id, state, expected_state=expected_state,
                finished_at=finished_at, clear_finished_at=clear_finished_at,
                final_report_path=final_report_path, last_user_response=last_user_response,
                comparability_uncertain=comparability_uncertain,
            )
            kick_tid = await _sync_autosearch_state(db, run_id, state)
        _notify_outbox(kick_tid)

    async def mark_started(self, run_id: str) -> None:
        async with self._js.transaction() as db:
            await sweeps.mark_started(db, run_id)
            await _sync_autosearch_state(db, run_id, "RUNNING")

    async def update_run_flags(
        self,
        run_id: str,
        *,
        comparability_uncertain: bool | None = None,
    ) -> None:
        if comparability_uncertain is None:
            return
        async with self._js.transaction() as db:
            await sweeps.update_run_flags(db, run_id, comparability_uncertain)

    async def mark_interrupted(self, run_id: str, reason: str, *, expected_state: str = "RUNNING") -> bool:
        """Atomically flip the observed state to INTERRUPTED (lazy reaper).

        Guarded by the observed state so it does not overwrite a later state
        change. Returns True iff a row was flipped.
        """
        kick_tid: str | None = None
        async with self._js.transaction() as db:
            cur = await sweeps.mark_interrupted(db, run_id, reason, expected_state=expected_state)
            if cur.rowcount > 0:
                kick_tid = await _sync_autosearch_state(
                    db, run_id, "INTERRUPTED", error_code=reason, _allow_same_interrupted=True,
                )
        _notify_outbox(kick_tid)
        return cur.rowcount > 0

    async def set_wake_target(
        self, run_id: str, *, notify: int | None = None, request_id: str | None = None,
        update_request_id: bool = False, ui_lang: str | None = None,
        idempotency_key: str | None = None,
    ) -> None:
        """Persist wake target metadata (``notify``, ``request_id``, ``ui_lang``) on ``runs``."""
        async with self._js.transaction() as db:
            row = await find_autosearch_run(db, run_id)
            target_id = str(row["run_id"]) if row is not None else run_id
            req_val = request_id if update_request_id else run_table._UNSET
            kick_tid = await run_table.set_autosearch_wake(
                db, target_id, notify=notify, request_id=req_val,
                ui_lang=ui_lang, idempotency_key=idempotency_key,
            )
        _notify_outbox(kick_tid)

    async def mark_resumed_in_runs(
        self, run_id: str, *, notify: int | None = None, request_id: str | None = None,
        update_request_id: bool = False, ui_lang: str | None = None, idempotency_key: str | None = None,
    ) -> None:
        """Advance an interrupted autosearch ``runs`` row to RUNNING and update wake targeting."""
        async with self._js.transaction() as db:
            await _sync_autosearch_state(db, run_id, "RUNNING")
            row = await find_autosearch_run(db, run_id)
            target_id = str(row["run_id"]) if row is not None else run_id
            req_val = request_id if update_request_id else run_table._UNSET
            kick_tid = await run_table.set_autosearch_wake(
                db, target_id, notify=notify, request_id=req_val,
                ui_lang=ui_lang, idempotency_key=idempotency_key,
            )
        _notify_outbox(kick_tid)

    async def ensure_autosearch_wake(
        self, run_id: str, *, thread_id: str, outputs_dir: str | None = None,
        wake: dict[str, Any] | None = None,
    ) -> bool:
        """Persist wake target on ``runs`` even if ``sweep_runs`` has not registered yet."""
        w = wake or {}
        notify, request_id = int(w.get("notify", 1)), w.get("request_id")
        ui_lang, idempotency_key = w.get("ui_lang"), w.get("idempotency_key")
        async with self._js.transaction() as db:
            if (existing := await find_autosearch_run(db, run_id)) is not None:
                req_val = request_id if request_id is not None else run_table._UNSET
                kick_tid = await run_table.set_autosearch_wake(
                    db, str(existing["run_id"]), notify=notify, request_id=req_val,
                    ui_lang=ui_lang, idempotency_key=idempotency_key,
                )
                placeholder = False
            else:
                meta = {k: v for k, v in (("outputs_dir", outputs_dir), ("ui_lang", ui_lang)) if v} or None
                await run_table.insert_run(
                    db, run_id=run_id, thread_id=thread_id or "_standalone", request_id=request_id,
                    kind="autosearch", idempotency_key=idempotency_key, state=run_table.QUEUED,
                    notify=notify, backgrounded_at=run_table._utcnow() if notify else None, metadata=meta,
                )
                kick_tid, placeholder = None, True
        _notify_outbox(kick_tid)
        return placeholder

    async def discard_unregistered_autosearch_run(self, run_id: str) -> bool:
        """Close an unregistered placeholder ``runs`` row as FAILED without emitting a wake."""
        async with self._js.transaction() as db:
            async with db.execute("SELECT 1 FROM sweep_runs WHERE run_id = ?", (run_id,)) as cur:
                if await cur.fetchone() is not None:
                    return False
            return await run_table.apply_transition(
                db, run_id, run_table.FAILED, expect=run_table.QUEUED,
                error_code="SPAWN_UNREGISTERED", _enqueue_notice=False,
            )

    async def sync_runs_from_sweep(self, sweep_row: dict[str, Any]) -> None:
        """Ensure ``runs`` reflects the current ``sweep_runs`` state."""
        async with self._js.transaction() as db:
            kick_tid = await _sync_autosearch_state(
                db, str(sweep_row["run_id"]), str(sweep_row["state"]),
                error_code=sweep_row.get("interrupt_reason"),
            )
        _notify_outbox(kick_tid)

    async def reap_orphan_run(self, run_id: str, error_code: str) -> None:
        """Mark an active autosearch ``runs`` row INTERRUPTED when its ``sweep_runs`` row is gone."""
        async with self._js.transaction() as db:
            kick_tid = await _sync_autosearch_state(db, run_id, "INTERRUPTED", error_code=error_code)
        _notify_outbox(kick_tid)

    async def touch_heartbeat(self, run_id: str) -> None:
        """Refresh ``heartbeat_at`` (the runner's liveness signal, see heartbeat.py)."""
        async with self._js.transaction() as db:
            await sweeps.touch_heartbeat(db, run_id)

    async def get_run(self, run_id: str) -> dict[str, Any] | None:
        async with self._js.read() as db:
            async with db.execute("SELECT * FROM sweep_runs WHERE run_id = ?", (run_id,)) as cur:
                row = await cur.fetchone()
            return (await _with_paths(db, [row]))[0] if row else None

    async def list_runs(
        self,
        state: RunState | None = None,
        *,
        include_deleted: bool = False,
        thread_id: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        args: list[Any] = []
        if state is not None:
            clauses.append("state = ?")
            args.append(state)
        if not include_deleted:
            clauses.append("hidden_at IS NULL")
        if thread_id:
            clauses.append("thread_id = ?")
            args.append(thread_id)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        q = f"SELECT * FROM sweep_runs{where} ORDER BY created_at DESC"
        async with self._js.read() as db:
            async with db.execute(q, args) as cur:
                rows = await cur.fetchall()
            return await _with_paths(db, rows)

    async def mark_deleted(self, run_id: str) -> None:
        """Hide the run in the list; its outputs are kept."""
        async with self._js.transaction() as db:
            await sweeps.mark_deleted(db, run_id)

    # ---- cycles ----
    async def insert_cycle(
        self,
        run_id: str,
        cycle_id: int,
        status: CycleStatus = "ok",
    ) -> None:
        async with self._js.transaction() as db:
            await sweeps.insert_cycle(db, run_id, cycle_id, status)

    async def finish_cycle(  # noqa: PLR0913 -- keep existing cycle fields alongside replace for resume
        self,
        run_id: str,
        cycle_id: int,
        *,
        status: CycleStatus,
        stage_outputs: dict[str, Any] | None = None,
        best_metric_value: float | None = None,
        notes: str | None = None,
        replace: bool = False,
    ) -> None:
        async with self._js.transaction() as db:
            await sweeps.finish_cycle(
                db, run_id, cycle_id, status=status, stage_outputs=stage_outputs,
                best_metric_value=best_metric_value, notes=notes, replace=replace,
            )

    async def get_cycles(self, run_id: str) -> list[dict[str, Any]]:
        async with self._js.read() as db, db.execute(
            "SELECT * FROM sweep_cycles WHERE run_id = ? ORDER BY cycle_id ASC",
            (run_id,),
        ) as cur:
            rows = await cur.fetchall()
        return [dict(r) for r in rows]

    async def delete_cycle(self, run_id: str, cycle_id: int) -> None:
        """Remove a single cycle's row + its per-stage outputs (used by
        retry-latest-degraded, which rewinds one cycle before re-running)."""
        async with self._js.transaction() as db:
            await sweeps.delete_cycle(db, run_id, cycle_id)

    # ---- proposals ----
    async def insert_proposal(
        self,
        proposal_id: str,
        run_id: str,
        cycle_id: int,
        stage: str,
        op_type: str,
        op_args: dict[str, Any],
        rationale: str,
        risk_assessment: dict[str, Any],
        decision: ProposalDecision = "pending",
    ) -> None:
        async with self._js.transaction() as db:
            await sweeps.insert_proposal(
                db, proposal_id, run_id, cycle_id, stage, op_type, op_args, rationale, risk_assessment, decision,
            )

    async def decide_proposal(
        self,
        proposal_id: str,
        *,
        decision: ProposalDecision,
        decided_by: Literal["user", "auto", "fallback"],
        fallback_action: str | None = None,
    ) -> None:
        async with self._js.transaction() as db:
            await sweeps.decide_proposal(
                db, proposal_id, decision=decision, decided_by=decided_by, fallback_action=fallback_action,
            )

    async def list_pending_proposals(self, run_id: str) -> list[dict[str, Any]]:
        async with self._js.read() as db, db.execute(
            """
            SELECT * FROM sweep_proposals
            WHERE run_id = ? AND decision = 'pending'
            ORDER BY proposal_id
            """,
            (run_id,),
        ) as cur:
            rows = await cur.fetchall()
        return [dict(r) for r in rows]

    # ---- cycle_stage_outputs (Reasoning UI) ----
    async def insert_stage_output(
        self,
        *,
        run_id: str,
        cycle_id: int,
        stage_order: int,
        stage_name: str,
        summary: str | None,
        metadata: dict[str, Any] | None,
        fallback_used: bool = False,
        fallback_reason: str | None = None,
        fallback_from: str | None = None,
        replace: bool = False,
    ) -> None:
        """Persist one stage output; pass ``replace=True`` only when resuming a cycle."""
        async with self._js.transaction() as db:
            await sweeps.insert_stage_output(
                db, run_id=run_id, cycle_id=cycle_id, stage_order=stage_order, stage_name=stage_name,
                summary=summary, metadata=metadata, fallback_used=fallback_used,
                fallback_reason=fallback_reason, fallback_from=fallback_from, replace=replace,
            )

    async def get_stage_outputs_for_cycle(
        self, run_id: str, cycle_id: int,
    ) -> list[dict[str, Any]]:
        async with self._js.read() as db, db.execute(
            """
            SELECT * FROM cycle_stage_outputs
            WHERE run_id = ? AND cycle_id = ?
            ORDER BY stage_order ASC
            """,
            (run_id, cycle_id),
        ) as cur:
            rows = await cur.fetchall()
        out = []
        for r in rows:
            d = dict(r)
            try:
                d["metadata"] = json.loads(d.pop("metadata_json") or "{}")
            except json.JSONDecodeError:
                d["metadata"] = {}
            d["fallback_used"] = bool(d["fallback_used"])
            out.append(d)
        return out

    async def get_hypotheses_for_run(self, run_id: str) -> list[dict[str, Any]]:
        """Return one row per (cycle, hypothesis) emitted by Hypothesize.

        Joins with Reflect outputs from the *same or later* cycle to attach
        the verdict for that hypothesis. Reflect attributes results to the
        first hypothesis only (v2 limitation), so non-active hypotheses get
        verdict=None.
        """
        async with self._js.read() as db:  # one lock hold: both selects see one state
            # All Hypothesize outputs
            async with db.execute(
                """
                SELECT cycle_id, metadata_json, emitted_at
                FROM cycle_stage_outputs
                WHERE run_id = ? AND stage_name = 'hypothesize'
                ORDER BY cycle_id ASC
                """,
                (run_id,),
            ) as cur:
                hyp_rows = await cur.fetchall()
            # All Reflect verdicts keyed by hypothesis_id
            async with db.execute(
                """
                SELECT cycle_id, metadata_json
                FROM cycle_stage_outputs
                WHERE run_id = ? AND stage_name = 'reflect'
                ORDER BY cycle_id ASC
                """,
                (run_id,),
            ) as cur:
                refl_rows = await cur.fetchall()
        verdicts_by_hyp: dict[str, list[dict[str, Any]]] = {}
        for r in refl_rows:
            try:
                m = json.loads(r["metadata_json"] or "{}")
            except json.JSONDecodeError:
                continue
            hid = m.get("hypothesis_id")
            if not hid:
                continue
            verdicts_by_hyp.setdefault(hid, []).append({
                "cycle_id": r["cycle_id"],
                "verdict": m.get("verdict"),
                "effect_size_pct": m.get("effect_size_pct"),
            })

        out: list[dict[str, Any]] = []
        for r in hyp_rows:
            try:
                m = json.loads(r["metadata_json"] or "{}")
            except json.JSONDecodeError:
                continue
            for h in (m.get("hypotheses") or []):
                hid = h.get("_id")
                out.append({
                    "hypothesis_id": hid,
                    "first_seen_cycle": r["cycle_id"],
                    "first_seen_at": r["emitted_at"],
                    "knob": h.get("knob"),
                    "claim": h.get("claim"),
                    "mechanism": h.get("mechanism"),
                    "expected_direction": h.get("expected_direction"),
                    "expected_pct": h.get("expected_pct"),
                    "falsifier": h.get("falsifier"),
                    "confidence": h.get("confidence"),
                    "verdicts": verdicts_by_hyp.get(hid, []) if hid else [],
                })
        return out

