"""Single-writer repository for persisted tool acquisition tasks and crash reconciliation."""
from __future__ import annotations

from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, replace
from sqlite3 import Row
from typing import Any, Literal, cast

from topdown_agent.common.timeutil import utcnow
from topdown_agent.db.connection import ReadConn, WriteTx
from topdown_agent.repos import wake_outbox
from topdown_agent.repos._json import dump_json, load_json

TaskKind = Literal["module_install", "restricted_acquire", "pack_acquire"]
TaskStatus = Literal["queued", "running", "awaiting_user", "completed", "failed", "cancelled"]
TaskStage = Literal[
    "queued",
    "downloading",
    "verifying",
    "extracting",
    "installing_runtime",
    "reloading",
    "awaiting_user",
    "done",
    "error",
    "cancelled",
]

TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled"})
IN_FLIGHT_STATUSES = frozenset({"queued", "running"})
RUNNING_STAGES = frozenset({
    "queued",
    "downloading",
    "verifying",
    "extracting",
    "installing_runtime",
    "reloading",
})
#: Stages where a mid-flight crash left target install directories untouched (safe to retry).
RECOVERABLE_CRASH_STAGES = frozenset({"queued", "downloading", "verifying"})
#: Stages where a mid-flight crash may have left partial files (fail-closed; requires clean retry).
DIRTY_CRASH_STAGES = frozenset({"extracting", "installing_runtime", "reloading"})

ERROR_INTERRUPTED_RECOVERABLE = "TASK_INTERRUPTED_RECOVERABLE"
ERROR_INTERRUPTED_DIRTY = "TASK_INTERRUPTED_DIRTY"

#: The one status §6.5 adds: the task waits for the user (the single definition; others import it).
AWAITING_USER: TaskStatus = "awaiting_user"
# Task messages are i18n keys of the settings dictionary (agent-chat-ui/src/i18n/tool-setup.ts, D8-5).
PLACEHOLDER_AWAITING_USER_MESSAGE = "setup.task.awaitingUser"
PLACEHOLDER_CRASH_RECOVERABLE_MESSAGE = "setup.task.interruptedRecoverable"
PLACEHOLDER_CRASH_DIRTY_MESSAGE = "setup.task.interruptedDirty"


@dataclass(frozen=True)
class NewToolTask:
    """Initial fields for inserting a queued tool acquisition task."""

    task_id: str
    kind: TaskKind
    targets: tuple[str, ...]
    message: str = "Queued"
    thread_id: str | None = None
    request_id: str | None = None
    owner_pid: int | None = None
    created_at: str | None = None


@dataclass(frozen=True)
class ProgressPatch:
    """Running stage or byte-progress update applied to an in-flight task."""

    stage: TaskStage | None = None
    message: str | None = None
    downloaded_bytes: int | None = None
    total_bytes: int | None = None


@dataclass(frozen=True)
class AwaitingUserSpec:
    """Details recorded when an acquisition task pauses waiting for user action."""

    reason: str | None = None
    message: str | None = None
    payload: dict[str, Any] | None = None
    next_step: str | None = None
    official_url: str | None = None
    license_url: str | None = None


@dataclass(frozen=True)
class TerminalOutcome:
    """Terminal state fields written once when a tool task finishes."""

    status: Literal["completed", "failed", "cancelled"]
    stage: Literal["done", "error", "cancelled"]
    message: str
    result: dict[str, Any] | None = None
    error_code: str | None = None
    next_step: str | None = None
    official_url: str | None = None
    license_url: str | None = None
    recoverable: bool = False
    interrupted_stage: str | None = None
    downloaded_bytes: int | None = None
    total_bytes: int | None = None


@dataclass(frozen=True)
class ReconciledTask:
    """Summary of one interrupted tool task reconciled on process startup."""

    task_id: str
    thread_id: str | None
    request_id: str | None
    previous_stage: str
    error_code: str
    recoverable: bool
    wake_enqueued: bool


class TaskAwaitingUser(Exception):
    """Raised inside a worker when acquisition pauses waiting for user action."""

    def __init__(
        self,
        *,
        reason: str | None = None,
        message: str | None = None,
        payload: dict[str, Any] | None = None,
        next_step: str | None = None,
        official_url: str | None = None,
        license_url: str | None = None,
    ) -> None:
        super().__init__(message or reason or PLACEHOLDER_AWAITING_USER_MESSAGE)
        self.spec = AwaitingUserSpec(
            reason=reason,
            message=message,
            payload=payload,
            next_step=next_step,
            official_url=official_url,
            license_url=license_url,
        )


@dataclass(frozen=True)
class ToolTaskSnapshot:
    """Immutable view of a tool install or acquisition task."""

    task_id: str
    kind: TaskKind
    targets: tuple[str, ...]
    status: TaskStatus
    stage: TaskStage
    downloaded_bytes: int = 0
    total_bytes: int | None = None
    message: str = ""
    error_code: str | None = None
    next_step: str | None = None
    official_url: str | None = None
    license_url: str | None = None
    result: dict[str, Any] | None = None
    created_at: str = ""
    updated_at: str = ""
    finished_at: str | None = None
    thread_id: str | None = None
    request_id: str | None = None
    attempt: int = 1
    recoverable: bool = False
    awaiting_reason: str | None = None
    awaiting_payload: dict[str, Any] | None = None

    @classmethod
    def from_row(cls, row: Row) -> ToolTaskSnapshot:
        """Hydrate a snapshot from a persisted ``tool_tasks`` database row."""
        targets_raw = load_json(row["targets_json"], [])
        result_raw = load_json(row["result_json"], None)
        payload_raw = load_json(row["awaiting_payload_json"], None)
        return cls(
            task_id=str(row["task_id"]),
            kind=row["kind"],
            targets=tuple(str(t) for t in targets_raw) if isinstance(targets_raw, list) else (),
            status=row["status"],
            stage=row["stage"],
            downloaded_bytes=int(row["downloaded_bytes"]),
            total_bytes=row["total_bytes"],
            message=str(row["message"] or ""),
            error_code=row["error_code"],
            next_step=row["next_step"],
            official_url=row["official_url"],
            license_url=row["license_url"],
            result=result_raw if isinstance(result_raw, dict) else None,
            created_at=str(row["created_at"] or ""),
            updated_at=str(row["updated_at"] or ""),
            finished_at=row["finished_at"],
            thread_id=row["thread_id"],
            request_id=row["request_id"],
            attempt=int(row["attempt"]),
            recoverable=bool(row["recoverable"]),
            awaiting_reason=row["awaiting_reason"],
            awaiting_payload=payload_raw if isinstance(payload_raw, dict) else None,
        )

    def to_new_task(self, *, owner_pid: int | None = None) -> NewToolTask:
        """Build the ``NewToolTask`` insert spec matching this snapshot."""
        return NewToolTask(
            task_id=self.task_id, kind=self.kind, targets=self.targets, message=self.message,
            thread_id=self.thread_id, request_id=self.request_id, owner_pid=owner_pid, created_at=self.created_at,
        )

    def with_awaiting_user(self, spec: AwaitingUserSpec, *, now: str) -> ToolTaskSnapshot:
        """Return a new snapshot transitioned into ``awaiting_user``."""
        return replace(
            self, status="awaiting_user", stage="awaiting_user",
            message=spec.message if spec.message is not None else PLACEHOLDER_AWAITING_USER_MESSAGE,
            awaiting_reason=spec.reason, awaiting_payload=spec.payload,
            next_step=spec.next_step or self.next_step, official_url=spec.official_url or self.official_url,
            license_url=spec.license_url or self.license_url, recoverable=True, updated_at=now,
        )

    def with_terminal_outcome(self, outcome: TerminalOutcome, *, now: str) -> ToolTaskSnapshot:
        """Return a new snapshot transitioned into a terminal status."""
        return replace(
            self, status=outcome.status, stage=outcome.stage, message=outcome.message, result=outcome.result,
            error_code=outcome.error_code, next_step=outcome.next_step, official_url=outcome.official_url,
            license_url=outcome.license_url, recoverable=outcome.recoverable,
            awaiting_reason=None, awaiting_payload=None, updated_at=now, finished_at=now,
        )

    def with_resumed_attempt(self, *, message: str, now: str) -> ToolTaskSnapshot:
        """Return a new queued snapshot with an incremented attempt counter."""
        return replace(
            self, status="queued", stage="queued", attempt=self.attempt + 1, recoverable=False,
            awaiting_reason=None, awaiting_payload=None, message=message, updated_at=now,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize into the HTTP response shape."""
        return {
            "task_id": self.task_id,
            "kind": self.kind,
            "targets": list(self.targets),
            "status": self.status,
            "stage": self.stage,
            "downloaded_bytes": self.downloaded_bytes,
            "total_bytes": self.total_bytes,
            "message": self.message,
            "error_code": self.error_code,
            "next_step": self.next_step,
            "official_url": self.official_url,
            "license_url": self.license_url,
            "result": self.result,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "finished_at": self.finished_at,
            "recoverable": self.recoverable,
            "awaiting_reason": self.awaiting_reason,
            "awaiting_payload": self.awaiting_payload,
        }


def apply_row_task_id(facts: dict[str, Any], row: Mapping[str, Any] | Row) -> None:
    """Copy ``tool_task_id`` from an outbox row into wake facts when present."""
    if "tool_task_id" in row.keys() and row["tool_task_id"]:  # noqa: SIM118 — supports Row and Mapping
        tid = str(row["tool_task_id"])
        facts.setdefault("tool_task_id", tid)
        facts.setdefault("task_id", tid)
        facts.setdefault("job_id", tid)


def _require_tx(tx: WriteTx) -> None:
    if not isinstance(tx, WriteTx):
        raise TypeError("tool_tasks writes require a WriteTx from Database.write()")


def notice_id_for(task_id: str, attempt: int, event: str) -> str:
    """Return the deterministic outbox notice ID for one task attempt and event."""
    return f"tool-task-{task_id}-a{attempt}-{event}"


def _build_wake_facts(row: Row, event: str, *, interrupted_stage: str | None = None) -> dict[str, Any]:
    targets = load_json(row["targets_json"], [])
    payload = load_json(row["awaiting_payload_json"], None)
    facts: dict[str, Any] = {
        "event": event,
        "job_kind": "tool_acquire",
        "job_id": str(row["task_id"]),
        "tool_task_id": str(row["task_id"]),
        "task_id": str(row["task_id"]),
        "request_id": row["request_id"],
        "status": str(row["status"]),
        "stage": str(row["stage"]),
        "targets": targets if isinstance(targets, list) else [],
        "attempt": int(row["attempt"]),
        "recoverable": bool(row["recoverable"]),
    }
    for col in ("error_code", "next_step", "official_url", "license_url", "awaiting_reason"):
        if row[col] is not None:
            facts[col] = row[col]
    if payload is not None:
        facts["awaiting_payload"] = payload
    if interrupted_stage is not None:
        facts["interrupted_stage"] = interrupted_stage
    return facts


def apply_task_facts(facts: dict[str, Any], row: Mapping[str, Any] | None) -> None:
    """Populate missing acquisition wake facts from a persisted ``tool_tasks`` row."""
    facts.setdefault("job_kind", "tool_acquire")
    if row is None:
        return
    tid = str(row["task_id"])
    facts["tool_task_id"] = tid
    facts.setdefault("task_id", tid)
    facts["job_id"] = tid
    facts.setdefault("status", str(row["status"]))
    facts.setdefault("stage", str(row["stage"]))
    facts.setdefault("recoverable", bool(row["recoverable"]))
    for col in ("error_code", "awaiting_reason"):
        if row[col] is not None:
            facts.setdefault(col, str(row[col]))


async def _enqueue_task_wake(
    tx: WriteTx, row: Row, event: str, *, interrupted_stage: str | None = None,
) -> bool:
    thread_id = row["thread_id"]
    if not thread_id:
        return False
    facts = _build_wake_facts(row, event, interrupted_stage=interrupted_stage)
    return await wake_outbox.enqueue(
        tx,
        notice_id=notice_id_for(str(row["task_id"]), int(row["attempt"]), event),
        thread_id=str(thread_id),
        event=event,
        request_id=row["request_id"],
        run_id=None,
        tool_task_id=str(row["task_id"]),
        facts_json=dump_json(facts),
    )


async def insert(tx: WriteTx, spec: NewToolTask) -> Row:
    """Insert a new queued tool acquisition task and return its stored row."""
    _require_tx(tx)
    now = spec.created_at or utcnow()
    async with tx.execute(
        """
        INSERT INTO tool_tasks (
            task_id, kind, targets_json, thread_id, request_id,
            status, stage, message, owner_pid, created_at, updated_at
        )
        VALUES (?, ?, ?, ?, ?, 'queued', 'queued', ?, ?, ?, ?)
        RETURNING *
        """,
        (
            spec.task_id,
            spec.kind,
            dump_json(list(spec.targets)),
            spec.thread_id,
            spec.request_id,
            spec.message or "Queued",
            spec.owner_pid,
            now,
            now,
        ),
    ) as cursor:
        return cast(Row, await cursor.fetchone())


async def get(conn: ReadConn | WriteTx, task_id: str) -> Row | None:
    """Fetch a single tool task row by ``task_id``, or ``None`` if absent."""
    async with conn.execute("SELECT * FROM tool_tasks WHERE task_id = ?", (task_id,)) as cursor:
        return await cursor.fetchone()


async def list_recent(
    conn: ReadConn | WriteTx, *, limit: int = 50, thread_id: str | None = None,
) -> list[Row]:
    """Return recent tool tasks ordered newest first, optionally filtered by thread."""
    if thread_id is None:
        sql = "SELECT * FROM tool_tasks ORDER BY created_at DESC, rowid DESC LIMIT ?"
        args: tuple[Any, ...] = (limit,)
    else:
        sql = "SELECT * FROM tool_tasks WHERE thread_id = ? ORDER BY created_at DESC, rowid DESC LIMIT ?"
        args = (thread_id, limit)
    async with conn.execute(sql, args) as cursor:
        return list(await cursor.fetchall())


async def update_running(tx: WriteTx, task_id: str, patch: ProgressPatch) -> Row | None:
    """Update an in-flight task's running stage and byte counters; returns None if not in flight."""
    _require_tx(tx)
    if patch.stage is not None and patch.stage not in RUNNING_STAGES:
        raise ValueError(f"update_running requires a running stage, got {patch.stage!r}")
    async with tx.execute(
        """
        UPDATE tool_tasks
        SET status = 'running',
            stage = COALESCE(:stage, stage),
            message = COALESCE(:message, message),
            downloaded_bytes = COALESCE(:downloaded_bytes, downloaded_bytes),
            total_bytes = COALESCE(:total_bytes, total_bytes),
            updated_at = :updated_at
        WHERE task_id = :task_id AND status IN ('queued', 'running')
        RETURNING *
        """,
        {
            "task_id": task_id,
            "stage": patch.stage,
            "message": patch.message,
            "downloaded_bytes": patch.downloaded_bytes,
            "total_bytes": patch.total_bytes,
            "updated_at": utcnow(),
        },
    ) as cursor:
        return await cursor.fetchone()


async def transition_awaiting_user(
    tx: WriteTx, task_id: str, spec: AwaitingUserSpec, *, enqueue_wake: bool = True,
) -> tuple[Row | None, bool]:
    """Move an in-flight task to ``awaiting_user`` and optionally enqueue a wake notice."""
    _require_tx(tx)
    payload_json = dump_json(spec.payload) if spec.payload is not None else None
    message = spec.message if spec.message is not None else PLACEHOLDER_AWAITING_USER_MESSAGE
    async with tx.execute(
        """
        UPDATE tool_tasks
        SET status = 'awaiting_user',
            stage = 'awaiting_user',
            message = :message,
            awaiting_reason = :reason,
            awaiting_payload_json = :payload_json,
            next_step = COALESCE(:next_step, next_step),
            official_url = COALESCE(:official_url, official_url),
            license_url = COALESCE(:license_url, license_url),
            recoverable = 1,
            updated_at = :updated_at
        WHERE task_id = :task_id AND status IN ('queued', 'running')
        RETURNING *
        """,
        {
            "task_id": task_id,
            "message": message,
            "reason": spec.reason,
            "payload_json": payload_json,
            "next_step": spec.next_step,
            "official_url": spec.official_url,
            "license_url": spec.license_url,
            "updated_at": utcnow(),
        },
    ) as cursor:
        row = await cursor.fetchone()
    if row is None:
        return None, False
    woke = await _enqueue_task_wake(tx, row, "tool_acquire_awaiting_user") if enqueue_wake else False
    return row, woke


async def resume_awaiting_user(
    tx: WriteTx, task_id: str, *, message: str = "Resumed", owner_pid: int | None = None,
) -> Row | None:
    """Re-queue an ``awaiting_user`` task with an incremented attempt counter."""
    _require_tx(tx)
    async with tx.execute(
        """
        UPDATE tool_tasks
        SET status = 'queued',
            stage = 'queued',
            attempt = attempt + 1,
            recoverable = 0,
            awaiting_reason = NULL,
            awaiting_payload_json = NULL,
            message = :message,
            owner_pid = COALESCE(:owner_pid, owner_pid),
            updated_at = :updated_at
        WHERE task_id = :task_id AND status = 'awaiting_user'
        RETURNING *
        """,
        {
            "task_id": task_id,
            "message": message,
            "owner_pid": owner_pid,
            "updated_at": utcnow(),
        },
    ) as cursor:
        return await cursor.fetchone()


async def finish(
    tx: WriteTx, task_id: str, outcome: TerminalOutcome, *, enqueue_wake: bool = True,
) -> tuple[Row | None, bool]:
    """Apply a write-once terminal transition and enqueue a wake notice on completion or failure."""
    _require_tx(tx)
    now = utcnow()
    result_json = dump_json(outcome.result) if outcome.result is not None else None
    async with tx.execute(
        """
        UPDATE tool_tasks
        SET status = :status,
            stage = :stage,
            message = :message,
            downloaded_bytes = COALESCE(:downloaded_bytes, downloaded_bytes),
            total_bytes = COALESCE(:total_bytes, total_bytes),
            result_json = :result_json,
            error_code = :error_code,
            next_step = COALESCE(:next_step, next_step),
            official_url = COALESCE(:official_url, official_url),
            license_url = COALESCE(:license_url, license_url),
            recoverable = :recoverable,
            awaiting_reason = NULL,
            awaiting_payload_json = NULL,
            updated_at = :now,
            finished_at = :now
        WHERE task_id = :task_id AND status NOT IN ('completed', 'failed', 'cancelled')
        RETURNING *
        """,
        {
            "task_id": task_id,
            "status": outcome.status,
            "stage": outcome.stage,
            "message": outcome.message,
            "downloaded_bytes": outcome.downloaded_bytes,
            "total_bytes": outcome.total_bytes,
            "result_json": result_json,
            "error_code": outcome.error_code,
            "next_step": outcome.next_step,
            "official_url": outcome.official_url,
            "license_url": outcome.license_url,
            "recoverable": 1 if outcome.recoverable else 0,
            "now": now,
        },
    ) as cursor:
        row = await cursor.fetchone()
    if row is None:
        return None, False
    woke = False
    if enqueue_wake and outcome.status in ("completed", "failed"):
        event = "tool_acquire_completed" if outcome.status == "completed" else "tool_acquire_failed"
        woke = await _enqueue_task_wake(tx, row, event, interrupted_stage=outcome.interrupted_stage)
    return row, woke


async def reconcile_on_startup(
    tx: WriteTx, *, active_task_ids: AbstractSet[str] = frozenset(),
) -> list[ReconciledTask]:
    """Reconcile in-flight tasks left behind by a crashed process.

    Rules:
    - ``queued``, ``downloading``, and ``verifying`` have not mutated target install directories,
      so they are marked ``failed`` with ``TASK_INTERRUPTED_RECOVERABLE`` and ``recoverable=1``.
    - ``extracting``, ``installing_runtime``, and ``reloading`` (and any unknown stage) may have
      partial filesystem state, so they fail closed with ``TASK_INTERRUPTED_DIRTY`` and ``recoverable=0``.
    - ``awaiting_user`` tasks had no live worker thread and remain ``awaiting_user`` untouched.
    Each task is transitioned and its wake notice enqueued before moving to the next so ``is_last``
    marks only the final reconciled task for a given request.
    """
    _require_tx(tx)
    async with tx.execute(
        "SELECT * FROM tool_tasks WHERE status IN ('queued', 'running') ORDER BY created_at, task_id",
    ) as cursor:
        orphans = list(await cursor.fetchall())
    results: list[ReconciledTask] = []
    for row in orphans:
        tid = str(row["task_id"])
        if tid in active_task_ids:
            continue
        prev_stage = str(row["stage"])
        recoverable = prev_stage in RECOVERABLE_CRASH_STAGES and prev_stage not in DIRTY_CRASH_STAGES
        error_code = ERROR_INTERRUPTED_RECOVERABLE if recoverable else ERROR_INTERRUPTED_DIRTY
        message = PLACEHOLDER_CRASH_RECOVERABLE_MESSAGE if recoverable else PLACEHOLDER_CRASH_DIRTY_MESSAGE
        updated, woke = await finish(
            tx,
            tid,
            TerminalOutcome(
                status="failed",
                stage="error",
                message=message,
                error_code=error_code,
                recoverable=recoverable,
                interrupted_stage=prev_stage,
            ),
            enqueue_wake=True,
        )
        if updated is not None:
            results.append(
                ReconciledTask(
                    task_id=tid,
                    thread_id=updated["thread_id"],
                    request_id=updated["request_id"],
                    previous_stage=prev_stage,
                    error_code=error_code,
                    recoverable=recoverable,
                    wake_enqueued=woke,
                )
            )
    return results
