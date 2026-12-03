"""Coordinate explicit user stops and in-process run aborts."""
from __future__ import annotations

import asyncio
import contextvars
import inspect
import logging
from collections.abc import Awaitable, Iterator
from contextlib import contextmanager
from sqlite3 import Row
from typing import Any, TypeVar

from topdown_agent.agent import request_state
from topdown_agent.common.timeutil import isoformat_z
from topdown_agent.db.bootstrap import ensure_open
from topdown_agent.db.connection import Database
from topdown_agent.obs.segment_row import SegmentOutcome
from topdown_agent.repos import agent_requests, wake_outbox
from topdown_agent.runtime import state_db, thread_events

T = TypeVar("T")

logger = logging.getLogger(__name__)

AUTOMATIC_NOTICE_PREFIX = "do-not-render-"

_active_events: dict[str, set[asyncio.Event]] = {}
_current_event: contextvars.ContextVar[asyncio.Event | None] = contextvars.ContextVar(
    "thread_stop_event", default=None
)
_internal_cancels: dict[tuple[str, str], int] = {}
_stop_exit_codes: dict[str, str] = {}


class RunStoppedByUser(BaseException):
    """Raised when the user explicitly stopped an active conversation run."""

    def __init__(self, thread_id: str) -> None:
        self.thread_id = thread_id
        super().__init__(f"Conversation {thread_id} was stopped by the user")


async def _request_database(thread_id: str) -> Database:
    from topdown_agent.agent.request_scope import segments

    segment = segments.for_thread(thread_id)
    if segment is not None and segment.database is not None:
        database = segment.database
    else:
        database = (await asyncio.to_thread(state_db.get_job_store)).database
    await ensure_open(database)
    return database


async def latest_request(thread_id: str) -> Row | None:
    """Read the latest request, including a user stop that has already committed."""
    if not thread_id:
        return None
    database = await _request_database(thread_id)
    async with database.read() as conn:
        return await agent_requests.latest(conn, thread_id)


async def is_stopped(thread_id: str) -> bool:
    """Return whether the latest request is stopped. Storage failures propagate."""
    request = await latest_request(thread_id)
    stopped = request is not None and request["state"] == request_state.RequestState.STOPPED
    if stopped and request["last_exit_code"]:
        _stop_exit_codes[thread_id] = str(request["last_exit_code"])
    return stopped


def stop_exit_code(thread_id: str) -> str:
    """Return the exit code recorded for the thread's active or latest stop."""
    return _stop_exit_codes.get(thread_id, request_state.ExitCode.USER_STOP)


def clear_stop_exit_code(thread_id: str) -> None:
    """Clear any recorded stop exit code once a fresh segment begins."""
    _stop_exit_codes.pop(thread_id, None)


def stopped_outcome(thread_id: str) -> SegmentOutcome:
    """Build a STOPPED segment outcome preserving USER_STOP vs GOAL_END."""
    return SegmentOutcome(request_state.SegmentExit.STOPPED, stop_exit_code(thread_id))


def classify_run_post(body: Any) -> str:
    """Classify a POST /threads/{id}/runs* JSON payload as 'user', 'auto_notice', or 'empty'."""
    if not isinstance(body, dict):
        return "user"
    if body.get("command") is not None or body.get("checkpoint") is not None:
        return "user"
    inp = body.get("input")
    if isinstance(inp, dict) and "messages" in inp:
        raw_msgs = inp["messages"]
        msgs = raw_msgs if isinstance(raw_msgs, list) else (
            [raw_msgs] if isinstance(raw_msgs, (dict, str)) else []
        )
        if msgs:
            for m in msgs:
                if isinstance(m, str):
                    return "user"
                if isinstance(m, dict):
                    role = str(m.get("role") or m.get("type") or "").lower()
                    if role in ("human", "user", "") and not str(m.get("id") or "").startswith(AUTOMATIC_NOTICE_PREFIX):
                        return "user"
            return "auto_notice"
    return "empty"


@contextmanager
def internal_cancel(thread_id: str, run_id: str = "*") -> Iterator[None]:
    """Mark an internal cancel (startup reconcile / session deletion) so it does not mark stopped."""
    key = (str(thread_id or ""), str(run_id or "*"))
    _internal_cancels[key] = _internal_cancels.get(key, 0) + 1
    try:
        yield
    finally:
        rem = _internal_cancels.get(key, 1) - 1
        if rem <= 0:
            _internal_cancels.pop(key, None)
        else:
            _internal_cancels[key] = rem


def is_internal_cancel(thread_id: str, run_id: str = "") -> bool:
    tid = str(thread_id or "")
    rid = str(run_id or "")
    return (
        _internal_cancels.get((tid, "*"), 0) > 0
        or (bool(rid) and _internal_cancels.get((tid, rid), 0) > 0)
    )


@contextmanager
def run_scope(thread_id: str) -> Iterator[None]:
    """Register an in-process abort event for the current run of ``thread_id``."""
    if not thread_id:
        yield
        return
    ev = asyncio.Event()
    events = _active_events.setdefault(thread_id, set())
    events.add(ev)
    token = _current_event.set(ev)
    try:
        yield
    finally:
        _current_event.reset(token)
        events.discard(ev)
        if not events:
            _active_events.pop(thread_id, None)


def cancel_active(thread_id: str, *, exit_code: str = request_state.ExitCode.USER_STOP) -> int:
    """Signal all active in-process run scopes for ``thread_id`` to abort immediately."""
    if thread_id:
        _stop_exit_codes[thread_id] = exit_code
    events = list(_active_events.get(thread_id) or ())
    for ev in events:
        ev.set()
    return len(events)


def current_event_set() -> bool:
    ev = _current_event.get()
    return ev is not None and ev.is_set()


def _silence_future(fut: asyncio.Future[Any]) -> None:
    if fut.done() and not fut.cancelled():
        try:
            fut.exception()
        except BaseException:
            pass


async def await_abortable(thread_id: str, awaitable: Awaitable[T]) -> T:
    """Await ``awaitable`` while racing against user stop for ``thread_id``."""
    if not thread_id:
        return await awaitable
    owned_ev: asyncio.Event | None = None
    ev = _current_event.get()
    if ev is None:
        owned_ev = asyncio.Event()
        ev = owned_ev
        _active_events.setdefault(thread_id, set()).add(ev)
    try:
        if await is_stopped(thread_id) or ev.is_set():
            ev.set()
            if inspect.iscoroutine(awaitable):
                awaitable.close()
            raise RunStoppedByUser(thread_id)
        inner = asyncio.ensure_future(awaitable)
        wait_stop = asyncio.create_task(ev.wait())
        try:
            done, _ = await asyncio.wait(
                {inner, wait_stop},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if wait_stop in done or ev.is_set():
                if not inner.done():
                    inner.cancel()
                    try:
                        await asyncio.wait({inner}, timeout=0.5)
                    except BaseException:
                        pass
                    if not inner.done():
                        inner.add_done_callback(_silence_future)
                raise RunStoppedByUser(thread_id)
            return inner.result()
        except BaseException:
            if not inner.done():
                inner.cancel()
                try:
                    await asyncio.wait({inner}, timeout=0.2)
                except BaseException:
                    pass
                if not inner.done():
                    inner.add_done_callback(_silence_future)
            if not wait_stop.done():
                wait_stop.cancel()
                try:
                    await wait_stop
                except asyncio.CancelledError:
                    pass
            raise
        finally:
            if not wait_stop.done():
                wait_stop.cancel()
                try:
                    await wait_stop
                except asyncio.CancelledError:
                    pass
    finally:
        if owned_ev is not None:
            events = _active_events.get(thread_id)
            if events is not None:
                events.discard(owned_ev)
                if not events:
                    _active_events.pop(thread_id, None)


#: Upstream answers meaning "this id is not an existing conversation": 404 unknown id, 422 id
#: that is not a UUID (langgraph_api validate_uuid), 400 malformed request, 410 gone. Auth, rate
#: limit, timeout, conflict, 5xx and network errors stay "exists" so a real stop is not lost.
_NOT_A_SESSION_STATUS = frozenset({400, 404, 410, 422})


async def session_exists(thread_id: str) -> bool:
    """True unless LangGraph says ``thread_id`` is not a conversation (or the id is not a valid identifier).

    A lookup that cannot be answered counts as "exists": a real user stop must not be lost
    to a transient failure, and only a definite "no such conversation" answer (see
    ``_NOT_A_SESSION_STATUS``) is what a forged id gets."""
    from topdown_agent.agent import run_wake
    from topdown_agent.runtime.session_data import is_valid_thread_id

    if not is_valid_thread_id(thread_id):
        return False

    try:
        await asyncio.wait_for(run_wake._client().threads.get(thread_id), timeout=3)
    except Exception as exc:  # noqa: BLE001
        if run_wake._status_code(exc) in _NOT_A_SESSION_STATUS:
            return False
        logger.warning("thread existence check for a stop request failed", exc_info=True)
    return True


async def stop_by_user(thread_id: str) -> int | None:
    """Stop a known conversation and return the number of signalled run scopes."""
    from topdown_agent.agent import goal_store

    if not await session_exists(thread_id):
        return None
    req_changed = False
    goal_changed = False
    try:
        database = await _request_database(thread_id)
        async with database.write() as tx:
            request = await agent_requests.latest(tx, thread_id)
            if request is not None and request["state"] in request_state.STOPPABLE_STATES:
                await agent_requests.transition(
                    tx, request["request_id"], request_state.UserStop(isoformat_z()), expect_rev=request["rev"],
                )
                req_changed = True
            _, goal_changed = await goal_store.pause_on_stop_tx(tx, thread_id)
            await wake_outbox.drop_pending_goal_events(tx, thread_id)
    except Exception:  # noqa: BLE001 — isolation point: DB failure must still abort live calls
        logger.exception("Could not persist the stop state of %s", thread_id)
    else:
        if req_changed:
            thread_events.publish(thread_id, "request")
        if goal_changed:
            thread_events.publish(thread_id, "goal")
    return cancel_active(thread_id)
