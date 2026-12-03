"""AutoSearch sweep, cycle, proposal, and stage-output writes."""
from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from typing import Any, Literal, cast

from aiosqlite import Cursor

from topdown_agent.common.timeutil import utcnow
from topdown_agent.db.connection import WriteTx
from topdown_agent.repos.threads import locate, rel_under, root_paths
from topdown_agent.workspace import WorkspaceNotSelectedError

RunState = Literal[
    "CREATED", "RUNNING", "PAUSED",
    "AWAITING_APPROVAL", "FALLBACK_TAKEN",
    "INTERRUPTED",
    "COMPLETED", "ABORTED",
]
CycleStatus = Literal["ok", "degraded", "aborted"]
ProposalDecision = Literal["accepted", "rejected", "fallback_taken", "pending"]


class SweepConflictError(RuntimeError):
    """Raised on AutoSearch store idempotency mismatch or state CAS conflict."""


async def _has_workspace(db: WriteTx, thread_id: str | None) -> bool:
    async with db.execute("SELECT 1 FROM threads WHERE thread_id = ?", (thread_id,)) as cur:
        return await cur.fetchone() is not None


async def _resolve_output_location(
    db: WriteTx, thread_id: str | None, output: tuple[str | None, Mapping[str, str]],
) -> tuple[str | None, str | None]:
    outputs_dir, reals = output
    if outputs_dir:
        return await locate(db, thread_id, outputs_dir, reals)
    if not await _has_workspace(db, thread_id):
        raise WorkspaceNotSelectedError(
            f"conversation {thread_id!r} has no workspace; an AutoSearch run needs one"
        )
    return None, None


async def _report_rel(db: WriteTx, run_id: str, report: str) -> str:
    """The final report's path relative to the run's output root."""
    async with db.execute("SELECT outputs_root_id FROM sweep_runs WHERE run_id = ?", (run_id,)) as cur:
        row = await cur.fetchone()
    root_abs = (await root_paths(db, [row[0]])).get(row[0]) if row and row[0] else None
    rel = rel_under(root_abs, os.path.normpath(report)) if root_abs else None
    if rel is None:
        raise ValueError(f"final report {report} is not under the output root of run {run_id}")
    return rel


def _expected_states(expected_state: RunState | Sequence[RunState]) -> tuple[RunState, ...]:
    if isinstance(expected_state, str):
        return (cast(RunState, expected_state),)
    states = tuple(expected_state)
    if not states:
        raise ValueError("expected_state must not be empty")
    return states


async def _assert_run_state(
    db: WriteTx, run_id: str, expected: tuple[RunState, ...],
) -> None:
    async with db.execute("SELECT state FROM sweep_runs WHERE run_id = ?", (run_id,)) as cur:
        row = await cur.fetchone()
    actual = None if row is None else row["state"]
    if actual not in expected:
        raise SweepConflictError(
            f"run {run_id!r} state conflict: expected {expected!r}, got {actual!r}"
        )


async def insert_run(
    db: WriteTx, run_id: str, config_json: str, state: RunState, thread_id: str | None,
    output: tuple[str | None, Mapping[str, str]],
) -> dict[str, Any] | None:
    """Register the sweep idempotently; return the existing row on exact replay."""
    async with db.execute("SELECT * FROM sweep_runs WHERE run_id = ?", (run_id,)) as cur:
        existing = await cur.fetchone()
    if existing is not None:
        if existing["config_json"] != config_json or existing["thread_id"] != thread_id:
            raise SweepConflictError(f"run {run_id!r} already exists with different parameters")
        root_id, rel = await _resolve_output_location(db, thread_id, output)
        if (existing["outputs_root_id"], existing["outputs_rel"]) != (root_id, rel):
            raise SweepConflictError(f"run {run_id!r} already exists with different output root")
        return dict(existing)
    root_id, rel = await _resolve_output_location(db, thread_id, output)
    await db.execute(
        """
        INSERT INTO sweep_runs (run_id, config_json, state, created_at,
                                thread_id, outputs_root_id, outputs_rel)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (run_id, config_json, state, utcnow(), thread_id, root_id, rel),
    )
    return None


async def update_run_state(
    db: WriteTx,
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
    """Update the run state atomically when the current state matches expected_state."""
    expected = _expected_states(expected_state)
    await _assert_run_state(db, run_id, expected)
    sets = ["state = ?"]
    vals: list[Any] = [state]
    if finished_at:
        sets.append("finished_at = ?")
        vals.append(utcnow())
    elif clear_finished_at:
        sets.append("finished_at = NULL")
    if final_report_path is not None:
        sets.append("final_report_rel = ?")
        vals.append(await _report_rel(db, run_id, final_report_path))
    if last_user_response:
        sets.append("last_user_response_at = ?")
        vals.append(utcnow())
    if comparability_uncertain is not None:
        sets.append("comparability_uncertain = ?")
        vals.append(1 if comparability_uncertain else 0)
    placeholders = ", ".join("?" for _ in expected)
    cur = await db.execute(
        f"UPDATE sweep_runs SET {', '.join(sets)} WHERE run_id = ? AND state IN ({placeholders})",
        [*vals, run_id, *expected],
    )
    if cur.rowcount != 1:
        raise SweepConflictError(f"run {run_id!r} state conflict during update")


async def mark_started(db: WriteTx, run_id: str) -> None:
    """Stamp the first start time and move a ready sweep to running."""
    await db.execute(
        "UPDATE sweep_runs SET started_at = COALESCE(started_at, ?), "
        "state = 'RUNNING' WHERE run_id = ? AND state IN ('CREATED', 'RUNNING')",
        (utcnow(), run_id),
    )


async def update_run_flags(db: WriteTx, run_id: str, comparability_uncertain: bool) -> None:
    """Persist a supplied comparability flag."""
    await db.execute(
        "UPDATE sweep_runs SET comparability_uncertain = ? WHERE run_id = ?",
        (1 if comparability_uncertain else 0, run_id),
    )


async def mark_interrupted(db: WriteTx, run_id: str, reason: str, *, expected_state: str = "RUNNING") -> Cursor:
    """Update the run only if it is still in the observed state."""
    cur = await db.execute(
        "UPDATE sweep_runs SET state = 'INTERRUPTED', interrupt_reason = ? "
        "WHERE run_id = ? AND state = ?",
        (reason, run_id, expected_state),
    )
    return cur


async def touch_heartbeat(db: WriteTx, run_id: str) -> None:
    """Refresh the sweep heartbeat."""
    await db.execute(
        "UPDATE sweep_runs SET heartbeat_at = ? WHERE run_id = ?",
        (utcnow(), run_id),
    )


async def mark_deleted(db: WriteTx, run_id: str) -> None:
    """Hide the sweep while retaining its outputs."""
    await db.execute(
        "UPDATE sweep_runs SET hidden_at = ? WHERE run_id = ?",
        (utcnow(), run_id),
    )


async def insert_cycle(
    db: WriteTx,
    run_id: str,
    cycle_id: int,
    status: CycleStatus = "ok",
) -> None:
    """Record the start of a cycle, idempotently returning if already present."""
    async with db.execute(
        "SELECT 1 FROM sweep_cycles WHERE run_id = ? AND cycle_id = ?",
        (run_id, cycle_id),
    ) as cur:
        if await cur.fetchone() is not None:
            return
    await db.execute(
        """
        INSERT INTO sweep_cycles (run_id, cycle_id, started_at, status)
        VALUES (?, ?, ?, ?)
        """,
        (run_id, cycle_id, utcnow(), status),
    )


async def _is_finished_cycle_replay(
    db: WriteTx,
    key: tuple[str, int],
    incoming: tuple[CycleStatus, str, float | None, str | None],
) -> bool:
    run_id, cycle_id = key
    async with db.execute(
        "SELECT finished_at, status, stage_outputs_json, best_metric_value, notes "
        "FROM sweep_cycles WHERE run_id = ? AND cycle_id = ?",
        (run_id, cycle_id),
    ) as cur:
        existing = await cur.fetchone()
    if existing is None or existing["finished_at"] is None:
        return False
    status, payload_json, best_metric_value, notes = incoming
    current = (
        existing["status"],
        json.loads(existing["stage_outputs_json"] or "{}"),
        existing["best_metric_value"],
        existing["notes"],
    )
    expected = (status, json.loads(payload_json), best_metric_value, notes)
    if current != expected:
        raise SweepConflictError(f"cycle ({run_id!r}, {cycle_id}) already finished with different values")
    return True


async def finish_cycle(
    db: WriteTx,
    run_id: str,
    cycle_id: int,
    *,
    status: CycleStatus,
    stage_outputs: dict[str, Any] | None = None,
    best_metric_value: float | None = None,
    notes: str | None = None,
    replace: bool = False,
) -> None:
    """Write the final status and summary fields for a cycle."""
    payload_json = json.dumps(stage_outputs or {})
    if not replace and await _is_finished_cycle_replay(
        db, (run_id, cycle_id), (status, payload_json, best_metric_value, notes),
    ):
        return
    await db.execute(
        """
        UPDATE sweep_cycles
        SET finished_at = ?, status = ?, stage_outputs_json = ?,
            best_metric_value = ?, notes = ?
        WHERE run_id = ? AND cycle_id = ?
        """,
        (utcnow(), status, payload_json, best_metric_value, notes, run_id, cycle_id),
    )


async def delete_cycle(db: WriteTx, run_id: str, cycle_id: int) -> None:
    """Delete a cycle together with its stage outputs."""
    await db.execute(
        "DELETE FROM cycle_stage_outputs WHERE run_id = ? AND cycle_id = ?",
        (run_id, cycle_id),
    )
    await db.execute(
        "DELETE FROM sweep_cycles WHERE run_id = ? AND cycle_id = ?",
        (run_id, cycle_id),
    )


async def insert_proposal(
    db: WriteTx,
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
    """Record the proposal and its initial decision."""
    await db.execute(
        """
        INSERT INTO sweep_proposals
        (proposal_id, run_id, cycle_id, stage, op_type,
         op_args_json, rationale, risk_assessment_json, decision)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            proposal_id, run_id, cycle_id, stage, op_type,
            json.dumps(op_args), rationale, json.dumps(risk_assessment),
            decision,
        ),
    )


async def decide_proposal(
    db: WriteTx,
    proposal_id: str,
    *,
    decision: ProposalDecision,
    decided_by: Literal["user", "auto", "fallback"],
    fallback_action: str | None = None,
) -> None:
    """Store the decision and audit fields for a proposal."""
    await db.execute(
        """
        UPDATE sweep_proposals
        SET decision = ?, decided_at = ?, decided_by = ?, fallback_action = ?
        WHERE proposal_id = ?
        """,
        (decision, utcnow(), decided_by, fallback_action, proposal_id),
    )


async def _stage_write_action(
    db: WriteTx,
    key: tuple[str, int, str],
    incoming: tuple[int, str | None, Any, bool, str | None, str | None],
    *,
    replace: bool,
) -> Literal["insert", "update", "replay"]:
    run_id, cycle_id, stage_name = key
    async with db.execute(
        "SELECT stage_order, summary, metadata_json, fallback_used, fallback_reason, fallback_from "
        "FROM cycle_stage_outputs WHERE run_id = ? AND cycle_id = ? AND stage_name = ?",
        (run_id, cycle_id, stage_name),
    ) as cur:
        existing = await cur.fetchone()
    if existing is None:
        return "insert"
    if replace:
        return "update"
    current = (
        existing["stage_order"],
        existing["summary"],
        json.loads(existing["metadata_json"] or "{}"),
        bool(existing["fallback_used"]),
        existing["fallback_reason"],
        existing["fallback_from"],
    )
    if current != incoming:
        raise SweepConflictError(
            f"stage output ({run_id!r}, {cycle_id}, {stage_name!r}) already exists with different values"
        )
    return "replay"


async def insert_stage_output(
    db: WriteTx,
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
    """Store the resumable output for one stage of a sweep cycle."""
    meta_json = json.dumps(metadata or {})
    incoming = (
        stage_order, summary, json.loads(meta_json),
        bool(fallback_used), fallback_reason, fallback_from,
    )
    action = await _stage_write_action(db, (run_id, cycle_id, stage_name), incoming, replace=replace)
    if action == "replay":
        return
    if action == "update":
        await db.execute(
            """
            UPDATE cycle_stage_outputs
            SET stage_order = ?, summary = ?, metadata_json = ?,
                fallback_used = ?, fallback_reason = ?, fallback_from = ?, emitted_at = ?
            WHERE run_id = ? AND cycle_id = ? AND stage_name = ?
            """,
            (
                stage_order, summary, meta_json, 1 if fallback_used else 0,
                fallback_reason, fallback_from, utcnow(), run_id, cycle_id, stage_name,
            ),
        )
        return
    await db.execute(
        """
        INSERT INTO cycle_stage_outputs
        (run_id, cycle_id, stage_order, stage_name, summary,
         metadata_json, fallback_used, fallback_reason, fallback_from,
         emitted_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            run_id, cycle_id, stage_order, stage_name, summary,
            meta_json, 1 if fallback_used else 0,
            fallback_reason, fallback_from, utcnow(),
        ),
    )
