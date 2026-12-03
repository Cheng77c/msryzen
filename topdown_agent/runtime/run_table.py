"""The run-level state machine and its only write entry (P2-M1).

A *run* is one submission (a job group). Its state lives in the ``runs`` table
(migration 019) and changes only through :func:`apply_transition` /
:func:`insert_run` here, inside the caller's ``BEGIN IMMEDIATE`` transaction: the
current state is read and judged against :data:`TRANSITIONS` in the same
transaction that writes the new one, so two writers cannot both win.
``tests/invariants/test_run_table_single_writer.py`` keeps every other module
from writing the table.

Node statuses are not touched (core plan section 7): queued steps are PENDING
nodes with ``metadata.queued``.
"""
from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from topdown_agent.db.connection import ReadConn, WriteTx
from topdown_agent.repos import wake_outbox
from topdown_agent.runtime import thread_events
from topdown_agent.runtime.models import _utcnow

QUEUED = "QUEUED"
RUNNING = "RUNNING"
CANCEL_REQUESTED = "CANCEL_REQUESTED"
NEEDS_DECISION = "NEEDS_DECISION"
INTERRUPTED = "INTERRUPTED"
COMPLETED = "COMPLETED"
FAILED = "FAILED"
CANCELLED = "CANCELLED"

STATES = (QUEUED, RUNNING, CANCEL_REQUESTED, NEEDS_DECISION, INTERRUPTED, COMPLETED, FAILED, CANCELLED)
ACTIVE_STATES = frozenset({QUEUED, RUNNING, CANCEL_REQUESTED, NEEDS_DECISION})
_IN_FLIGHT = (QUEUED, RUNNING, CANCEL_REQUESTED)
FINAL_STATES = frozenset({COMPLETED, FAILED, CANCELLED})
#: Not in flight (it holds no tab lock and nothing executes it) and not final: it waits to be
#: resumed or given up (L3 §2.2). It has a ``finished_at``; a resume clears it.
RESUMABLE_STATES = frozenset({INTERRUPTED})
#: Why a run was interrupted (``runs.error_code``, L3 §2.3): the backend stopped, the backend
#: crashed (found at the next start), or the step's executor was lost while the backend ran.
BACKEND_SHUTDOWN = "BACKEND_SHUTDOWN"
BACKEND_CRASH = "BACKEND_CRASH"
EXECUTOR_LOST = "EXECUTOR_LOST"
USER_CANCELLED = "user_cancelled"

#: state -> states it may move to. Anything else is refused. A final state has no exit.
TRANSITIONS: dict[str, frozenset[str]] = {
    # CANCEL_REQUESTED: another backend's cancel reached a run its owner has not started yet;
    # the owner finds it there at its start and starts nothing (DEC-072 R1)
    QUEUED: frozenset({RUNNING, CANCEL_REQUESTED, CANCELLED, FAILED, INTERRUPTED}),
    RUNNING: frozenset({CANCEL_REQUESTED, COMPLETED, FAILED, CANCELLED, NEEDS_DECISION, INTERRUPTED}),
    # the cancel reached a run that had already ended its own way, or ended it
    CANCEL_REQUESTED: frozenset({CANCELLED, FAILED, COMPLETED}),
    NEEDS_DECISION: frozenset({RUNNING, CANCELLED, FAILED}),
    # resumed (a new attempt), given up by the user or the model, or found not resumable
    INTERRUPTED: frozenset({RUNNING, CANCELLED, FAILED}),
    COMPLETED: frozenset(), FAILED: frozenset(), CANCELLED: frozenset(),
}

#: what a run's summary word (the run history's ``aggregate_status``) means here.
SUMMARY_TO_STATE = {
    "COMPLETED": COMPLETED, "CANCELLED": CANCELLED, "INTERRUPTED": INTERRUPTED,
    "FAILED": FAILED, "SUBMIT_FAILED": FAILED, "MIXED": FAILED, }


def summary_word(state: str, error_code: str | None) -> str | None:
    """The summary word the run history shows for a run (the REST ``aggregate_status``): the
    state of a run that ended or was interrupted, ``SUBMIT_FAILED`` for one that failed before
    it started; None while it is under way or waits for a decision."""
    if state not in FINAL_STATES and state not in RESUMABLE_STATES:
        return None
    return "SUBMIT_FAILED" if state == FAILED and error_code == "SUBMIT_FAILED" else state

RUN_ACTIVE_MESSAGE = (
    "该流程已有运行在进行，请等待或先取消；该锁仅针对当前标签页（每个标签页同一时刻只允许一个活动运行）。"
    "若要运行互不依赖的另一条工具或流程，可等待当前运行完成唤醒，或在新建/其他独立标签页构建并提交（切勿误取消正在正常推进的作业）。"
)
RUN_WAITING_MESSAGE = "该流程有待决策的运行，请先处理（重试失败样本，或排除后继续）或取消"


class IllegalRunTransition(Exception):
    """A move the transition table does not allow."""

    def __init__(self, run_id: str, frm: str | None, to: str) -> None:
        super().__init__(f"run {run_id}: {frm} -> {to} is not a legal transition")
        self.run_id, self.frm, self.to = run_id, frm, to


class RunActive(Exception):
    """The tab already has an active run (D17: refuse, do not queue)."""
    code = "RUN_ACTIVE"

    def __init__(self, tab_id: str | None, run_id: str | None = None,
                 job_group_id: str | None = None, state: str | None = None) -> None:
        super().__init__(f"[RUN_ACTIVE] {RUN_WAITING_MESSAGE if state == NEEDS_DECISION else RUN_ACTIVE_MESSAGE}")
        self.state = state
        self.tab_id, self.run_id, self.job_group_id = tab_id, run_id, job_group_id
        self.codes = ["RUN_ACTIVE"]


class RunRecordFailed(Exception):
    """The run's record could not be written (a locked or unreadable database): nothing was
    started, so the submission is refused and the caller may retry (503)."""
    code = "RUN_RECORD_FAILED"

    def __init__(self, cause: BaseException) -> None:
        super().__init__(
            f"[RUN_RECORD_FAILED] 无法写入运行记录，运行未启动，请稍后重试（{type(cause).__name__}: {cause}）")
        self.codes = ["RUN_RECORD_FAILED"]


class BackendStopping(RunRecordFailed):
    """The backend is shutting down: a run recorded now would have nobody to close it, so the
    submission is refused before anything is written (L3 §2.4); the client retries later (503)."""
    code = "BACKEND_STOPPING"

    def __init__(self) -> None:
        Exception.__init__(self, "[BACKEND_STOPPING] 后端正在停止，运行未启动，请在后端重新启动后重试")
        self.codes = ["BACKEND_STOPPING"]


class IdempotentReplay(Exception):
    """The submission key was used before; ``run`` is the row it created."""

    def __init__(self, run: dict[str, Any]) -> None:
        super().__init__(f"idempotency key already used by run {run.get('run_id')}")
        self.run = run


_COLUMNS = (
    "run_id, kind, job_group_id, thread_id, request_id, notify, panel, tab_id, tab_version, "
    "idempotency_key, state, attempt, plan_hash, source, submitted_at, started_at, backgrounded_at, "
    "finished_at, cancel_reason, error_code, error_message, end_reason, owner_pid, owner_ctime, rev")

KINDS = frozenset({"workflow", "bash", "conversion", "autosearch", "subagent"})

_OUTBOX_KICK_LISTENERS: list[Callable[[str], None]] = []

_CANCEL_TARGET = {
    QUEUED: CANCEL_REQUESTED, RUNNING: CANCEL_REQUESTED, NEEDS_DECISION: CANCELLED, INTERRUPTED: CANCELLED,
}


def register_outbox_kick(callback: Callable[[str], None]) -> Callable[[], None]:
    """Register a runtime listener notified after outbox commits for a thread."""
    _OUTBOX_KICK_LISTENERS.append(callback)

    def _unregister() -> None:
        if callback in _OUTBOX_KICK_LISTENERS:
            _OUTBOX_KICK_LISTENERS.remove(callback)

    return _unregister


def kick_outbox(thread_id: str | None) -> None:
    """Notify registered runtime listeners that ``thread_id`` has new outbox work."""
    if not thread_id:
        return
    for listener in list(_OUTBOX_KICK_LISTENERS):
        listener(thread_id)


def notice_event_for(
    to: str, *, notify: int | bool, request_id: str | None, error_code: str | None = None,
) -> str | None:
    """Return the wake_outbox event name for transitioning into ``to``, or None."""
    if to in FINAL_STATES:
        imp = to == FAILED and error_code == "RESUME_IMPOSSIBLE" and request_id is not None
        return "final" if (notify or imp) else None
    if to == NEEDS_DECISION:
        return "needs_decision" if notify else None
    return "interrupted" if (to == INTERRUPTED and (notify or request_id is not None)) else None


from topdown_agent.runtime.run_table_views import _display_name as _display_name
from topdown_agent.runtime.run_table_views import _job_label as _job_label
from topdown_agent.runtime.run_table_views import _parse_metadata as _parse_metadata
from topdown_agent.runtime.run_table_views import _safe_label_text as _safe_label_text
from topdown_agent.runtime.run_table_views import list_thread_jobs as list_thread_jobs


async def _batch_siblings(
    db: Any, row: Mapping[str, Any], meta: dict[str, Any], *, include_siblings: bool,
) -> list[dict[str, Any]] | None:
    batch_id = meta.get("batch_id") if include_siblings else None
    if not batch_id:
        return None
    sql = ("SELECT run_id, job_group_id, tab_id, state, error_code FROM runs "
           "WHERE thread_id = ? AND json_extract(metadata_json, '$.batch_id') = ? ORDER BY submitted_at, run_id")
    async with db.execute(sql, (row["thread_id"], str(batch_id))) as cur:
        siblings = [dict(r) for r in await cur.fetchall()]
    if len(siblings) <= 1 or any(s["state"] in _IN_FLIGHT for s in siblings):
        return None
    return siblings


async def _decision_notice_id(db: Any, run_id: str, attempt: int) -> str:
    async with db.execute("SELECT kind FROM run_decisions WHERE run_id = ?", (run_id,)) as cur:
        kinds = [r["kind"] for r in await cur.fetchall()]
    pass_no = 1 + sum(1 for k in kinds if k == "decided")
    reverted = sum(1 for k in kinds if k == "reverted")
    return f"{run_id}-a{attempt}-p{pass_no}{f'-r{reverted}' if reverted else ''}-needs_decision"


async def _maybe_enqueue_notice(db: Any, run_id: str, to: str, *, include_siblings: bool = True) -> bool:
    sql = ("SELECT run_id, kind, thread_id, request_id, notify, job_group_id, tab_id, "
           "state, attempt, error_code, error_message, end_reason, metadata_json FROM runs WHERE run_id = ?")
    async with db.execute(sql, (run_id,)) as cur:
        row = await cur.fetchone()
    if row is None:
        return False
    ev_args = dict(notify=row["notify"], request_id=row["request_id"], error_code=row["error_code"])
    event = notice_event_for(to, **ev_args)
    if event is None or not isinstance(db, WriteTx):
        return False
    meta = _parse_metadata(row["metadata_json"])
    facts: dict[str, Any] = {
        "kind": row["kind"], "job_kind": row["kind"], "job_id": row["run_id"],
        "state": row["state"], "status": row["state"], "error_code": row["error_code"],
        "job_group_id": row["job_group_id"], "attempt": row["attempt"], "name": _display_name(row, meta),
        **({"interrupt_reason": row["error_code"]} if event == "interrupted" and row["error_code"] else {}),
        **({"error_message": row["error_message"]} if row["error_message"] else {}),
        **({"reason": row["end_reason"]} if row["end_reason"] else {}),
        **({"request_id": row["request_id"]} if row["request_id"] else {}),
        **({"ui_lang": meta["ui_lang"]} if meta.get("ui_lang") else {}),
    }
    if (siblings := await _batch_siblings(db, row, meta, include_siblings=include_siblings)) is not None:
        facts["sibling_jobs"] = siblings
    notice_id = (await _decision_notice_id(db, run_id, row["attempt"]) if event == "needs_decision"
                 else f"{run_id}-a{row['attempt']}-{event}")
    return await wake_outbox.enqueue(
        db, notice_id=notice_id, thread_id=row["thread_id"], event=event,
        facts_json=json.dumps(facts, ensure_ascii=False, default=str),
        request_id=row["request_id"], run_id=run_id)


class StaleSnapshot(Exception):
    """A write compared the run's ``rev`` with the one its verdict was judged on, and the run had
    changed (DEC-102): nothing was written; the caller reads the run again and judges again."""


def _row(r: Any) -> dict[str, Any]:
    return {k: r[k] for k in r.keys()}


@dataclass(frozen=True)
class RunSummary:
    run_id: str
    kind: str
    state: str


@dataclass(frozen=True)
class BackgroundJob:
    run_id: str
    kind: str
    name: str
    state: str
    submitted_at: str
    will_wake: bool


_BACKGROUND_JOB_STATES = (QUEUED, RUNNING, NEEDS_DECISION, INTERRUPTED)


async def jobs_in_flight(db: ReadConn, request_id: str) -> list[RunSummary]:
    """Read the jobs that are still in flight for this request."""
    sql = "SELECT run_id, kind, state FROM runs WHERE request_id = ? AND state IN (?, ?, ?) ORDER BY run_id"
    async with db.execute(sql, (request_id, *_IN_FLIGHT)) as cur:
        return [RunSummary(*row) for row in await cur.fetchall()]


async def pending_final_wake_runs(
    db: ReadConn, request_id: str, *, kinds: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Read terminal runs of ``request_id`` that still have an undelivered ``final`` wake notice."""
    if kinds is not None and not kinds:
        return []
    kind_sql = f"AND r.kind IN ({', '.join('?' for _ in kinds)}) " if kinds is not None else ""
    sql = (
        "SELECT r.run_id, r.kind, r.state, r.request_id, r.finished_at, r.attempt, "
        "w.notice_id, w.is_last, w.facts_json "
        "FROM runs r JOIN wake_outbox w ON w.run_id = r.run_id "
        f"WHERE r.request_id = ? {kind_sql}AND r.state IN (?, ?, ?) "
        "AND w.event = 'final' AND w.delivered_at IS NULL "
        "AND (w.request_id IS NULL OR w.request_id = r.request_id) ORDER BY r.run_id"
    )
    params: tuple[Any, ...] = (request_id, *(kinds or ()), *sorted(FINAL_STATES))
    async with db.execute(sql, params) as cur:
        return [dict(row) for row in await cur.fetchall()]


async def background_jobs(db: ReadConn, thread_id: str, *, limit: int = 20) -> list[BackgroundJob]:
    """Read active, decision-waiting, or interrupted runs for ``thread_id`` across all kinds."""
    sql = ("SELECT run_id, kind, state, tab_id, job_group_id, notify, submitted_at, metadata_json "
           "FROM runs WHERE thread_id = ? AND state IN (?, ?, ?, ?) "
           "ORDER BY submitted_at DESC, rowid DESC LIMIT ?")
    async with db.execute(sql, (thread_id, *_BACKGROUND_JOB_STATES, limit)) as cur:
        rows = await cur.fetchall()
    return [BackgroundJob(
        str(r["run_id"]), str(r["kind"]), _display_name(r, _parse_metadata(r["metadata_json"])),
        str(r["state"]), str(r["submitted_at"] or ""), bool(r["notify"]),
    ) for r in rows]


async def count_active_jobs(db: ReadConn, thread_id: str) -> int:
    """Count work occupying the thread's active-job quota."""
    sql = "SELECT COUNT(*) FROM runs WHERE thread_id = ? AND state IN (?, ?, ?, ?)"
    async with db.execute(sql, (thread_id, *sorted(ACTIVE_STATES))) as cur:
        row = await cur.fetchone()
        assert row is not None
        return int(row[0])


async def get_run(db: Any, *, run_id: str | None = None, job_group_id: str | None = None,
                  thread_id: str | None = None, idempotency_key: str | None = None) -> dict[str, Any] | None:
    if run_id is not None:
        sql, args = "run_id = ?", (run_id,)
    elif job_group_id is not None:
        sql, args = "job_group_id = ?", (job_group_id,)
    else:
        sql, args = "thread_id = ? AND idempotency_key = ?", (thread_id, idempotency_key)
    async with db.execute(f"SELECT {_COLUMNS} FROM runs WHERE {sql}", args) as cur:
        r = await cur.fetchone()
    return _row(r) if r is not None else None


async def insert_run(
    db: Any, *, run_id: str, job_group_id: str | None = None, thread_id: str, panel: str | None = None,
    tab_id: str | None = None, plan: dict[str, Any] | None = None, plan_hash: str | None = None,
    tab_version: int | None = None, idempotency_key: str | None = None, source: str = "inline",
    metadata: dict[str, Any] | None = None, submitted_at: str | None = None, tab_snapshot: dict[str, Any] | None = None,
    request_id: str | None = None, kind: str = "workflow", state: str = QUEUED, notify: int = 0,
    backgrounded_at: str | None = None, attempt: int = 1,
) -> None:
    """The only INSERT into ``runs``. Raises :class:`IdempotentReplay` when the key was used,
    :class:`RunActive` when the tab has an active run. The row carries this process's
    identity (``owner_pid`` / ``owner_ctime``)."""
    if kind not in KINDS:
        raise ValueError(f"unsupported run kind: {kind!r}")
    if state not in (QUEUED, RUNNING):
        raise ValueError(f"initial run state must be QUEUED or RUNNING, got {state!r}")
    if kind == "workflow" and (not panel or not job_group_id):
        raise ValueError("workflow runs require both panel and job_group_id")
    from topdown_agent.runtime.supervision import self_owner
    owner_pid, owner_ctime = self_owner()
    created_at = submitted_at or _utcnow()
    started_at = created_at if state == RUNNING else None
    try:
        await db.execute(
            "INSERT INTO runs (run_id, kind, job_group_id, thread_id, request_id, notify, panel, tab_id, tab_version, "
            "idempotency_key, state, attempt, plan_json, plan_hash, tab_snapshot_json, source, submitted_at, "
            "started_at, backgrounded_at, metadata_json, owner_pid, owner_ctime) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (run_id, kind, job_group_id, thread_id, request_id, int(bool(notify)), panel, tab_id, tab_version,
             idempotency_key or None, state, max(1, int(attempt)),
             json.dumps(plan or {}, ensure_ascii=False, default=str), plan_hash,
             json.dumps(tab_snapshot, ensure_ascii=False, default=str) if tab_snapshot is not None else None,
             source, created_at, started_at, backgrounded_at,
             json.dumps(metadata if metadata is not None else {}, ensure_ascii=False, default=str),
             owner_pid, owner_ctime))
    except sqlite3.IntegrityError:
        if idempotency_key:
            prior = await get_run(db, thread_id=thread_id, idempotency_key=idempotency_key)
            if prior is not None:
                raise IdempotentReplay(prior) from None
        await _raise_if_active(db, thread_id, panel, tab_id)
        raise


async def _raise_if_active(db: Any, thread_id: str, panel: str | None, tab_id: str | None) -> None:
    if tab_id is None or panel is None:
        return
    async with db.execute(
        "SELECT run_id, job_group_id, state FROM runs WHERE thread_id = ? AND panel = ? AND tab_id = ? "
        "AND state IN ('QUEUED','RUNNING','CANCEL_REQUESTED','NEEDS_DECISION')",
        (thread_id, panel, tab_id),
    ) as cur:
        other = await cur.fetchone()
    if other is not None:
        raise RunActive(tab_id, other["run_id"], other["job_group_id"], other["state"]) from None


async def apply_transition(
    db: Any, run_id: str, to: str, *, reason: str | None = None,
    error_code: str | None = None, error_message: str | None = None,
    expect: str | None = None, release_key: bool = False, expect_rev: int | None = None,
    end_reason: str | None = None, step_errors: dict[str, Any] | None = None,
    _enqueue_notice: bool = True,
) -> bool:
    """The only UPDATE of ``runs.state``. Call inside a ``BEGIN IMMEDIATE`` transaction."""
    if to not in STATES:
        raise IllegalRunTransition(run_id, None, to)
    async with db.execute("SELECT state, rev, thread_id, panel, tab_id FROM runs WHERE run_id = ?", (run_id,)) as cur:
        r = await cur.fetchone()
    if (r is None or (expect is not None and r["state"] != expect)
            or (expect_rev is not None and r["rev"] != expect_rev)):
        return False
    cur_state = r["state"]
    if cur_state == to:
        return False
    if to not in TRANSITIONS.get(cur_state, frozenset()):
        raise IllegalRunTransition(run_id, cur_state, to)
    now = _utcnow()
    resumed = cur_state == INTERRUPTED and to == RUNNING
    ends = to in FINAL_STATES or to in RESUMABLE_STATES
    if resumed:
        from topdown_agent.runtime.supervision import self_owner
        owner_pid, owner_ctime = self_owner()
    else:
        owner_pid, owner_ctime = None, None
    try:
        await db.execute(
            "UPDATE runs SET state = ?, "
            "started_at = CASE WHEN ? = 'RUNNING' AND started_at IS NULL THEN ? ELSE started_at END, "
            "finished_at = CASE WHEN ? THEN ? WHEN ? THEN NULL ELSE finished_at END, "
            "attempt = attempt + ?, cancel_reason = COALESCE(?, cancel_reason), "
            "error_code = CASE WHEN ? THEN ? ELSE COALESCE(?, error_code) END, "
            "error_message = CASE WHEN ? THEN ? ELSE COALESCE(?, error_message) END, "
            "end_reason = CASE WHEN ? THEN ? WHEN end_reason = ? AND ? IN (?, ?) THEN end_reason "
            "WHEN end_reason = ? AND ? IN (?, ?) THEN ? ELSE COALESCE(?, end_reason) END, "
            "owner_pid = CASE WHEN ? THEN ? ELSE owner_pid END, "
            "owner_ctime = CASE WHEN ? THEN ? ELSE owner_ctime END, "
            "step_errors_json = COALESCE(?, step_errors_json), "
            "idempotency_key = CASE WHEN ? THEN NULL ELSE idempotency_key END "
            "WHERE run_id = ? AND state = ?",
            (to, to, now, int(ends), now, int(resumed), int(resumed),
             reason if to in (CANCEL_REQUESTED, CANCELLED) else None,
             int(resumed), error_code, error_code, int(resumed), error_message, error_message,
             int(resumed), end_reason, USER_CANCELLED, to, CANCEL_REQUESTED, CANCELLED,
             USER_CANCELLED, to, COMPLETED, FAILED, end_reason, end_reason,
             int(resumed), owner_pid, int(resumed), owner_ctime,
             json.dumps(step_errors, ensure_ascii=False, default=str) if step_errors else None,
             1 if release_key else 0, run_id, cur_state))
    except sqlite3.IntegrityError:
        await _raise_if_active(db, r["thread_id"], r["panel"], r["tab_id"])
        raise
    if _enqueue_notice:
        await _maybe_enqueue_notice(db, run_id, to)
    return True


async def resume_run(
    db: Any, run_id: str, *, expect_rev: int | None = None, auto: bool = False,
    foreground_waiter: bool = True,
) -> dict[str, Any] | None:
    """Transition an INTERRUPTED run to RUNNING, claiming ownership and optionally queuing a resumed notice.

    When resumed without a foreground waiter (``auto=True`` or ``foreground_waiter=False``) for a
    request-scoped run, marks ``notify = 1`` and ``backgrounded_at`` in the same transaction.
    """
    if (row := await get_run(db, run_id=run_id)) is None:
        return None
    prev_error_code = row["error_code"]
    async with db.execute("SELECT metadata_json FROM runs WHERE run_id = ?", (run_id,)) as cur:
        mrow = await cur.fetchone()
    meta = _parse_metadata(mrow["metadata_json"] if mrow is not None else None)
    moved = await apply_transition(
        db, run_id, RUNNING, expect=INTERRUPTED, expect_rev=expect_rev, _enqueue_notice=False,
    )
    if not moved:
        return None
    if (auto or not foreground_waiter) and row["request_id"] and (not row["notify"] or not row["backgrounded_at"]):
        await db.execute(
            "UPDATE runs SET notify = 1, backgrounded_at = COALESCE(backgrounded_at, ?) WHERE run_id = ?",
            (_utcnow(), run_id),
        )
    updated = await get_run(db, run_id=run_id)
    if auto and updated is not None and updated["thread_id"] and isinstance(db, WriteTx):
        facts = {
            "kind": updated["kind"], "job_kind": updated["kind"], "job_id": updated["run_id"],
            "job_group_id": updated["job_group_id"], "status": RUNNING, "attempt": updated["attempt"],
            "name": _display_name(updated, meta), "interrupt_reason": prev_error_code,
            "reason": "Run interrupted by backend stop; automatically resumed.",
            **({"request_id": updated["request_id"]} if updated["request_id"] else {}),
            **({"ui_lang": meta["ui_lang"]} if meta.get("ui_lang") else {}),
        }
        await wake_outbox.enqueue(
            db, notice_id=f"{updated['run_id']}-a{updated['attempt']}-resumed",
            thread_id=updated["thread_id"], event="resumed",
            facts_json=json.dumps(facts, ensure_ascii=False, default=str),
            request_id=updated["request_id"], run_id=updated["run_id"],
        )
    return updated


async def finish_with_summary(
    db: Any, run_id: str, summary: str, *, release_key: bool = False, **end: Any,
) -> bool:
    """Book the end of a run from a tab-run summary word (COMPLETED / CANCELLED / FAILED /
    SUBMIT_FAILED / INTERRUPTED). Only a run in flight (:data:`ACTIVE_STATES`) moves: a final
    one stays as it is, and so does an interrupted one, whatever its runner reports after the
    stop (L3 §2.7 A4). A QUEUED run that is reported finished did start: it goes through RUNNING.
    ``end``: ``error_code``, ``error_message``, ``end_reason``, ``step_errors`` of the move
    (:func:`apply_transition`)."""
    to = SUMMARY_TO_STATE.get(summary)
    if to is None:
        return False
    async with db.execute("SELECT state FROM runs WHERE run_id = ?", (run_id,)) as cur:
        r = await cur.fetchone()
    if r is None or r["state"] not in ACTIVE_STATES:
        return False
    if r["state"] == QUEUED and to == COMPLETED:
        await apply_transition(db, run_id, RUNNING)
    if summary == "SUBMIT_FAILED" and not end.get("error_code"):
        end["error_code"] = "SUBMIT_FAILED"
    return await apply_transition(db, run_id, to, release_key=release_key, **end)


async def interrupt_owned(db: Any, owner_pid: int, owner_ctime: float | None, reason: str) -> list[str]:
    """The stop of a backend (L3 §2.4 step 1), in the caller's ``BEGIN IMMEDIATE`` transaction:
    every run this process owns that is QUEUED or RUNNING becomes INTERRUPTED (``error_code``
    ``reason``); one whose cancel was requested becomes CANCELLED, the user's intent coming first.
    Detached autosearch runners survive backend stops and are skipped (L3 §4.4). Returns the ids
    of the runs that changed."""
    async with db.execute(
            "SELECT run_id, kind, state, owner_ctime FROM runs WHERE owner_pid = ? AND state IN (?, ?, ?)",
            (owner_pid, QUEUED, RUNNING, CANCEL_REQUESTED)) as cur:
        rows = await cur.fetchall()
    changed: list[str] = []
    for r in rows:
        if r["kind"] == "autosearch":
            continue
        ctime = r["owner_ctime"]
        if ctime is not None and owner_ctime is not None and abs(ctime - owner_ctime) >= 2.0:
            continue        # an earlier process that had this pid
        if r["state"] == CANCEL_REQUESTED:
            # the user's own cancel reason stays
            moved = await apply_transition(db, r["run_id"], CANCELLED, expect=CANCEL_REQUESTED)
        else:
            moved = await apply_transition(db, r["run_id"], INTERRUPTED, error_code=reason, expect=r["state"])
        if moved:
            changed.append(r["run_id"])
    return changed


_UNSET = object()


async def set_autosearch_wake(
    db: Any, run_id: str, *, notify: int | None = None, request_id: Any = _UNSET,
    ui_lang: str | None = None, idempotency_key: str | None = None,
) -> str | None:
    """Update ``notify``, ``request_id``, ``idempotency_key``, and optional ``ui_lang`` on an autosearch run."""
    if (row := await get_run(db, run_id=run_id)) is None:
        return None
    upd_req = request_id is not _UNSET
    cols = (["notify = ?"] if notify is not None else []) + (["request_id = ?"] if upd_req else [])
    vals: list[Any] = ([int(bool(notify))] if notify is not None else []) + ([request_id] if upd_req else [])
    if idempotency_key:
        cols, vals = [*cols, "idempotency_key = ?"], [*vals, idempotency_key]
    if notify:
        cols, vals = [*cols, "backgrounded_at = COALESCE(backgrounded_at, ?)"], [*vals, _utcnow()]
    if isinstance(ui_lang, str) and ui_lang:
        cols.append("metadata_json = json_set(CASE WHEN json_valid(metadata_json) "
                    "THEN metadata_json ELSE '{}' END, '$.ui_lang', ?)")
        vals.append(ui_lang)
    if cols:
        await db.execute(f"UPDATE runs SET {', '.join(cols)} WHERE run_id = ?", (*vals, run_id))
    if (row["notify"] if notify is None else notify) and row["state"] in (FINAL_STATES | RESUMABLE_STATES):
        return str(row["thread_id"]) if await _maybe_enqueue_notice(db, run_id, row["state"]) else None
    return None


# ── P3-A4: the decision log (``run_decisions``, migration 023) ─────────────────────────────────
#
# A run that stopped on a partial failure is NEEDS_DECISION: nothing executes it, whatever its
# owner is. Every write of that state goes through the functions below, in the caller's
# ``BEGIN IMMEDIATE`` transaction, so the state and the log never disagree.

RETRY_FAILED = "retry_failed"
ACTIONS = (RETRY_FAILED, "exclude_and_continue", "accept_and_continue")


class DecisionError(Exception):
    """A decision that cannot be taken; ``code`` is the REST error code, ``status`` its HTTP status."""

    def __init__(self, code: str, message: str, status: int) -> None:
        super().__init__(f"[{code}] {message}")
        self.code, self.message, self.status = code, message, status
        self.codes = [code]


def _load(text: str | None) -> Any:
    try:
        return json.loads(text) if text else None
    except ValueError:
        return None


async def decision_rows(db: Any, run_id: str) -> list[dict[str, Any]]:
    sql = ("SELECT decision_id, pass_no, kind, action, payload_json, created_at, pass_started_at "
           "FROM run_decisions WHERE run_id = ? ORDER BY decision_id")
    async with db.execute(sql, (run_id,)) as cur:
        rows = await cur.fetchall()
    return [{**_row(r), "payload": _load(r["payload_json"])} for r in rows]


def current_pass(rows: list[dict[str, Any]]) -> int:
    """The pass a run is in: 1, plus one for each decision that stands."""
    return 1 + sum(1 for r in rows if r["kind"] == "decided")


def excluded_so_far(rows: list[dict[str, Any]]) -> set[str]:
    """The samples left out by the decisions that stand (every earlier pass's, cumulative): a later
    pass keeps them out whatever its own decision says."""
    out: set[str] = set()
    for r in rows:
        if r["kind"] == "decided" and isinstance(r["payload"], dict):
            out.update(str(k) for k in (r["payload"].get("exclude") or ()))
    return out


def pending_offer(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The offer of the current pass, or None (no offer was written, or its payload is unreadable)."""
    p = current_pass(rows)
    for r in reversed(rows):
        if r["kind"] == "offered" and r["pass_no"] == p and isinstance(r["payload"], dict):
            return r
    return None


async def mark_notify(
    db: Any, *, run_id: str | None = None, job_group_id: str | None = None,
    include_siblings: bool = True, ui_lang: str | None = None,
) -> bool:
    """Mark ``runs.notify = 1`` and backfill ``wake_outbox`` if already stopped or ended."""
    row = await get_run(db, run_id=run_id, job_group_id=job_group_id)
    if row is None:
        return False
    update_lang = False
    if isinstance(ui_lang, str) and ui_lang:
        async with db.execute("SELECT metadata_json FROM runs WHERE run_id = ?", (row["run_id"],)) as cur:
            meta_row = await cur.fetchone()
        meta = _parse_metadata(meta_row["metadata_json"] if meta_row is not None else None)
        if meta.get("ui_lang") != ui_lang:
            meta["ui_lang"] = ui_lang
            update_lang = True
            await db.execute("UPDATE runs SET notify = 1, metadata_json = ? WHERE run_id = ?",
                             (json.dumps(meta, ensure_ascii=False), row["run_id"]))
    if not update_lang and not row["notify"]:
        await db.execute("UPDATE runs SET notify = 1 WHERE run_id = ?", (row["run_id"],))
    if row["state"] in (FINAL_STATES | RESUMABLE_STATES | {NEEDS_DECISION}):
        return await _maybe_enqueue_notice(db, row["run_id"], row["state"], include_siblings=include_siblings)
    return False


async def mark_backgrounded(db: Any, run_id: str, *, at: str | None = None) -> str | None:
    """Mark ``notify = 1`` and set ``runs.backgrounded_at`` idempotently; return the timestamp."""
    row = await get_run(db, run_id=run_id)
    if row is None:
        return None
    ts = str(row["backgrounded_at"] or at or _utcnow())
    sql = "UPDATE runs SET notify = 1, backgrounded_at = COALESCE(backgrounded_at, ?) WHERE run_id = ?"
    await db.execute(sql, (ts, row["run_id"]))
    if row["state"] in (FINAL_STATES | RESUMABLE_STATES | {NEEDS_DECISION}):
        await _maybe_enqueue_notice(db, row["run_id"], row["state"], include_siblings=True)
    return ts


async def cancel_request_jobs(
    db: Any, request_id: str, actor: Literal["user", "goal_end"], *, _publish: bool = True,
) -> int:
    """Cancel non-final runs under ``request_id``, publish thread events, and return move count."""
    if actor not in ("user", "goal_end"):
        raise ValueError(f"invalid cancel actor: {actor!r}")
    placeholders = ", ".join("?" for _ in _CANCEL_TARGET)
    async with db.execute(
        f"SELECT run_id, state FROM runs WHERE request_id = ? AND state IN ({placeholders}) ORDER BY run_id",
        (request_id, *_CANCEL_TARGET),
    ) as cur:
        rows = list(await cur.fetchall())
    moved_ids: list[str] = []
    for row in rows:
        target = _CANCEL_TARGET[row["state"]]
        if await apply_transition(db, row["run_id"], target, expect=row["state"], reason=actor):
            moved_ids.append(str(row["run_id"]))
    if _publish and moved_ids:
        for tid, kick in (await threads_for_runs(db, moved_ids)).items():
            thread_events.publish(tid, "jobs")
            if kick:
                kick_outbox(tid)
    return len(moved_ids)


async def threads_for_runs(db: ReadConn, run_ids: Sequence[str]) -> dict[str, bool]:
    """Map affected ``thread_id``s to whether any moved run warrants an outbox kick."""
    if not run_ids:
        return {}
    placeholders = ", ".join("?" for _ in run_ids)
    sql = f"SELECT thread_id, notify, request_id, state FROM runs WHERE run_id IN ({placeholders})"
    async with db.execute(sql, tuple(run_ids)) as cur:
        rows = await cur.fetchall()
    out: dict[str, bool] = {}
    for row in rows:
        tid = row["thread_id"]
        if not tid:
            continue
        kicked = notice_event_for(row["state"], notify=row["notify"], request_id=row["request_id"]) is not None
        out[tid] = out.get(tid, False) or kicked
    return out


async def enter_decision(
    db: Any, run_id: str, offered: dict[str, Any], *, revert: bool = False, expect_rev: int | None = None,
) -> bool:
    """RUNNING -> NEEDS_DECISION, with the offer written in the same transaction. ``revert``: a
    restart found the latest decision without a second pass (N3): that decision is marked
    ``reverted`` and the offer of its pass stands again; no new offer row."""
    if expect_rev is not None:
        async with db.execute("SELECT rev FROM runs WHERE run_id = ?", (run_id,)) as cur:
            r = await cur.fetchone()
        if r is not None and r["rev"] != expect_rev:
            raise StaleSnapshot(run_id)
    if not await apply_transition(db, run_id, NEEDS_DECISION, expect=RUNNING, _enqueue_notice=False):
        return False
    rows = await decision_rows(db, run_id)
    if revert:
        last = next((r for r in reversed(rows) if r["kind"] == "decided"), None)
        if last is not None:
            await db.execute("UPDATE run_decisions SET kind = 'reverted' WHERE decision_id = ?", (last["decision_id"],))
        await _maybe_enqueue_notice(db, run_id, NEEDS_DECISION)
        return True
    payload_raw = json.dumps(offered, ensure_ascii=False, default=str)
    await db.execute("INSERT INTO run_decisions (run_id, pass_no, kind, payload_json, created_at) "
                     "VALUES (?, ?, 'offered', ?, ?)", (run_id, current_pass(rows), payload_raw, _utcnow()))
    await _maybe_enqueue_notice(db, run_id, NEEDS_DECISION)
    return True


async def decide(
    db: Any, run_id: str, action: str, *, exclude: list[str] | None = None,
    expect_pass: int, valid_keys: set[str] | None = None,
    actor: str | None = None, entry: str | None = None, reason: str | None = None,
) -> dict[str, Any]:
    """NEEDS_DECISION -> RUNNING by a decision (N5, N6, N7). ``actor`` / ``entry`` / ``reason``
    are kept in the log row. Returns ``{"pass": <the next pass>, "excluded": [...],
    "offered": <the offer>, "repeat": bool}``; a repeat of the decision already taken is answered
    again and changes nothing."""
    from topdown_agent.runtime.decision import check_decision

    async with db.execute("SELECT state FROM runs WHERE run_id = ?", (run_id,)) as cur:
        r = await cur.fetchone()
    if r is None:
        raise DecisionError("RUN_NOT_FOUND", "没有这个运行", 404)
    rows = await decision_rows(db, run_id)
    ok = check_decision(
        r["state"], rows, action, exclude=exclude, expect_pass=expect_pass, valid_keys=valid_keys)
    if ok["repeat"]:
        return {"pass": ok["pass"], "excluded": ok["excluded"], "offered": None, "repeat": True}
    if not await apply_transition(db, run_id, RUNNING, expect=NEEDS_DECISION):
        raise DecisionError("DECISION_ALREADY_TAKEN", "该决策已被处理，请刷新", 409)
    from topdown_agent.runtime.supervision import self_owner
    pid, ctime = self_owner()
    await db.execute("UPDATE runs SET owner_pid = ?, owner_ctime = ? WHERE run_id = ?", (pid, ctime, run_id))
    payload = {"exclude": ok["excluded"], "actor": actor, "entry": entry}
    if reason is not None:
        payload["reason"] = reason
    dec_json = json.dumps(payload)
    await db.execute("INSERT INTO run_decisions (run_id, pass_no, kind, action, payload_json, created_at) "
                     "VALUES (?, ?, 'decided', ?, ?, ?)", (run_id, ok["pass"], action, dec_json, _utcnow()))
    return {"pass": ok["pass"] + 1, "excluded": ok["excluded"], "offered": ok["offered"], "repeat": False}


async def mark_pass_started(db: Any, run_id: str) -> None:
    """The second pass really began: the latest decision is no longer revertible (N3 / N4)."""
    sql = ("UPDATE run_decisions SET pass_started_at = ? WHERE decision_id = (SELECT MAX(decision_id) "
           "FROM run_decisions WHERE run_id = ? AND kind = 'decided') AND pass_started_at IS NULL")
    await db.execute(sql, (_utcnow(), run_id))


async def merge_run_metadata(db: Any, run_id: str, updates: Mapping[str, Any]) -> bool:
    """Merge top-level keys into ``runs.metadata_json`` for *run_id*; return True when updated."""
    if not updates:
        return False
    async with db.execute("SELECT metadata_json FROM runs WHERE run_id = ?", (run_id,)) as cur:
        row = await cur.fetchone()
    if row is None:
        return False
    raw = json.dumps({**_parse_metadata(row["metadata_json"]), **updates}, ensure_ascii=False, default=str)
    cur = await db.execute("UPDATE runs SET metadata_json = ? WHERE run_id = ?", (raw, run_id))
    return bool(getattr(cur, "rowcount", 1))
