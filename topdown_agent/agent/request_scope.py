"""Track the request and completed segment of each root agent graph run."""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import sys
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from sqlite3 import Row
from typing import Any, Literal
from uuid import UUID, uuid4

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import BaseMessage, HumanMessage, convert_to_messages
from langchain_core.runnables import RunnableConfig
from langgraph.errors import GraphDrained, GraphRecursionError
from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Checkpointer, Command

from topdown_agent.agent import anomaly, continuation, goal, goal_controller, request_state, run_wake, thread_stop
from topdown_agent.agent.request_state import ExitCode, RequestState, SegmentExit, SegmentKind
from topdown_agent.common.timeutil import isoformat_z
from topdown_agent.db.bootstrap import ensure_open
from topdown_agent.db.connection import Database
from topdown_agent.obs.segment_row import (
    MemoryOperation,
    SegmentCounters,
    SegmentOutcome,
    SegmentRow,
    build_row,
)
from topdown_agent.repos import agent_requests, agent_segments, threads
from topdown_agent.repos.agent_requests import StaleRequestRevisionError
from topdown_agent.runtime import skills, thread_events
from topdown_agent.runtime.state_db import get_job_store
from topdown_agent.workspace import disk

logger = logging.getLogger(__name__)

SegmentMode = Literal["continue", "report"]
_NOTICE_KEYS = {"skill_invocation", "system_event", "platform_context", "reply_check"}
_SYSTEM_EVENT_KINDS = {
    "run_wake": SegmentKind.WAKE,
    "run_needs_decision": SegmentKind.WAKE,
    "run_interrupted": SegmentKind.WAKE,
    "goal_continue": SegmentKind.GOAL_CONTINUE,
    "goal_closing": SegmentKind.GOAL_CLOSING,
}


def _input_messages(inputs: Any) -> list[BaseMessage]:
    if not isinstance(inputs, dict) or (raw := inputs.get("messages")) is None:
        return []
    if isinstance(raw, (BaseMessage, str, dict)):
        raw = [raw]
    try:
        return convert_to_messages(raw)
    except (TypeError, ValueError, NotImplementedError):
        # Let the graph raise the input error so its segment still gets an exit.
        return []


def _user_message(message: BaseMessage) -> bool:
    return (
        isinstance(message, HumanMessage)
        and not _NOTICE_KEYS.intersection(message.additional_kwargs)
        and not any(is_notice(message) for is_notice in (goal.is_notice, run_wake.is_notice, continuation.is_notice))
    )


def classify_input(inputs: Any, checkpoint_id: str | None = None) -> tuple[SegmentKind, SegmentMode]:
    """Classify the opening input using system_event and resume signals."""
    if isinstance(inputs, Command) and inputs.resume is not None:
        return SegmentKind.APPROVAL_RESUME, "continue"
    if inputs is None and checkpoint_id:
        return SegmentKind.USER, "continue"
    messages = _input_messages(inputs)
    if messages and isinstance(last := messages[-1], HumanMessage):
        if isinstance(sys_ev := last.additional_kwargs.get("system_event"), dict):
            kind = _SYSTEM_EVENT_KINDS.get(str(sys_ev.get("kind") or ""))
            if kind is None:
                logger.warning("Unknown system_event.kind %r", sys_ev.get("kind"))
                return SegmentKind.OTHER, "continue"
            raw_mode = sys_ev.get("mode")
            default_mode: SegmentMode = "report" if kind == SegmentKind.GOAL_CLOSING else "continue"
            mode: SegmentMode = raw_mode if raw_mode in ("continue", "report") else default_mode
            return kind, mode
        if _user_message(last):
            return SegmentKind.USER, "continue"
    return SegmentKind.OTHER, "continue"


def _message_id(inputs: dict, messages: list[BaseMessage], index: int) -> str:
    message = messages[index]
    if message.id:
        return message.id
    message.id = str(uuid4())
    raw = inputs["messages"]
    original = raw[index] if isinstance(raw, (list, tuple)) else raw
    if isinstance(original, dict):
        original["id"] = message.id
    elif not isinstance(original, BaseMessage):
        inputs["messages"] = messages
    return message.id


@dataclass(slots=True)
class Segment:
    """The live scope shared by the nodes of one root graph run."""

    thread_id: str
    run_id: str
    kind: SegmentKind
    mode: SegmentMode
    started_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    start_step: int | None = None
    counters: SegmentCounters = field(default_factory=SegmentCounters)
    exit_hint: SegmentOutcome | None = None
    outcome: SegmentOutcome | None = None
    request_id: str = ""
    database: Database | None = None
    fired_checks: set[str] = field(default_factory=set)
    checks_fired: list[str] = field(default_factory=list)
    submitted_run_ids: list[str] = field(default_factory=list)
    subagent_task_ids: list[str] = field(default_factory=list)
    memory_ops: list[MemoryOperation] = field(default_factory=list)
    closing: bool = False
    event: str | None = None
    retry_after: float | None = None

    async def mark_check_fired(self, name: str) -> bool:
        """Commit a check marker before a node sends its note back to the graph."""
        if name in self.fired_checks:
            return False
        if self.database is None:
            raise RuntimeError("Cannot record a check without a request database")
        async with self.database.write() as tx:
            marked = await agent_requests.mark_check_fired(tx, self.request_id, name)
        self.fired_checks.add(name)
        if marked:
            self.checks_fired.append(name)
            thread_events.publish(self.thread_id, "request")
        return marked


class _Segments:
    def __init__(self) -> None:
        self._threads: dict[str, Segment] = {}
        self._runs: dict[str, Segment] = {}

    def register(self, seg: Segment) -> None:
        """Register a segment for this thread's serialized graph run."""
        if seg.thread_id in self._threads:
            raise RuntimeError(f"A segment is already active for thread {seg.thread_id!r}")
        self._threads[seg.thread_id] = seg
        self._runs[seg.run_id] = seg

    def current(self, config: RunnableConfig) -> Segment:
        """Return the active segment or raise if the graph lacks a run scope."""
        thread_id = str((config.get("configurable") or {}).get("thread_id") or "")
        seg = self._threads.get(thread_id)
        if seg is None:
            raise RuntimeError(f"No active segment for thread {thread_id!r}")
        if seg.start_step is None and isinstance(step := (config.get("metadata") or {}).get("langgraph_step"), int):
            seg.start_step = step
        return seg

    def find(self, run_id: str) -> Segment | None:
        """Return the segment opened by this root callback, if active."""
        return self._runs.get(run_id)

    def for_thread(self, thread_id: str) -> Segment | None:
        """Find the active request scope, if the thread is running locally."""
        return self._threads.get(thread_id)

    def remove(self, seg: Segment) -> None:
        """Unregister a segment after its root callback has completed."""
        del self._threads[seg.thread_id]
        del self._runs[seg.run_id]


segments = _Segments()


def _system_event(inputs: Any) -> dict[str, Any] | None:
    messages = _input_messages(inputs)
    if not messages or not isinstance(last := messages[-1], HumanMessage):
        return None
    raw = last.additional_kwargs.get("system_event")
    return raw if isinstance(raw, dict) else None


def _opening_identity(inputs: Any, seg: Segment) -> tuple[str, str | None, str]:
    messages = _input_messages(inputs)
    if messages:
        message_id = _message_id(inputs, messages, -1)
        if seg.kind == SegmentKind.USER:
            return f"req-{message_id}", message_id, "user"
        if isinstance(sys_ev := messages[-1].additional_kwargs.get("system_event"), dict):
            opened_by = (
                "goal" if seg.kind in {SegmentKind.GOAL_CONTINUE, SegmentKind.GOAL_CLOSING} else "wake"
            )
            if sys_req := sys_ev.get("request_id"):
                return str(sys_req), None, opened_by
            return f"req-{message_id}", None, opened_by
        return f"req-{message_id}", None, "goal" if goal.is_notice(messages[-1]) else "wake"
    if seg.kind == SegmentKind.USER:
        return f"req-{seg.run_id}", seg.run_id, "user"
    return f"req-{seg.run_id}", None, "wake"


_CLOSING_STATUSES = frozenset({"budget_paused", "waiting_user", "complete", "complete_with_gaps", "impossible"})


async def _opening_event(seg: Segment, opened_by: str) -> request_state.OpenSegment:
    started_at = isoformat_z(seg.started_at)
    if opened_by == "goal":
        current_goal = await asyncio.to_thread(goal.load, seg.thread_id) or {}
        active = current_goal.get("status") == goal.ACTIVE
        closing = seg.kind == SegmentKind.GOAL_CLOSING and current_goal.get("status") in _CLOSING_STATUSES
        if seg.kind != SegmentKind.GOAL_CLOSING:
            seg.kind = SegmentKind.GOAL_CONTINUE
        return request_state.OpenSegment(
            seg.run_id, seg.kind, started_at, goal_active=active, goal_closing=closing,
        )
    return request_state.OpenSegment(seg.run_id, seg.kind, started_at)


async def _fallback_wake_request_id(tx: Any, inputs: Any, seg: Segment, taken_id: str) -> str:
    messages = _input_messages(inputs)
    if messages:
        cand = f"req-{_message_id(inputs, messages, -1)}"
        if cand != taken_id and await agent_requests.get(tx, cand) is None:
            return cand
    return f"req-{seg.run_id}"


async def _start_request(db: Database, seg: Segment, inputs: Any) -> Row:
    request_id, message_id, opened_by = _opening_identity(inputs, seg)
    started_at = isoformat_z(seg.started_at)
    sys_ev = _system_event(inputs)
    has_explicit_request = isinstance(sys_ev, dict) and bool(sys_ev.get("request_id"))
    async with db.write() as tx:
        latest = await agent_requests.latest(tx, seg.thread_id)
        if latest is not None and latest["state"] == RequestState.WORKING:
            latest = await agent_requests.transition(
                tx, latest["request_id"], request_state.ReconcileLost(started_at), expect_rev=latest["rev"],
            )
        request = (
            await agent_requests.get(tx, request_id)
            if seg.kind == SegmentKind.USER or has_explicit_request
            else latest
        )
        event = await _opening_event(seg, opened_by)
        if request is not None and request["thread_id"] != seg.thread_id:
            raise ValueError("The opening message ID already belongs to a different thread")
        if (request is not None and seg.kind in {SegmentKind.WAKE, SegmentKind.GOAL_CONTINUE}
                and request["state"] == RequestState.SUPERSEDED):
            request_id = await _fallback_wake_request_id(tx, inputs, seg, request_id)
            opened_by = "wake" if seg.kind == SegmentKind.WAKE else "goal"
            message_id = None
            request = None
        if request is None:
            if latest is not None and latest["state"] != RequestState.SUPERSEDED:
                await agent_requests.transition(
                    tx, latest["request_id"], request_state.Supersede(started_at), expect_rev=latest["rev"],
                )
            return await agent_requests.transition(
                tx, request_id, request_state.OpenRequest(event, seg.thread_id, opened_by, message_id), expect_rev=None,
            )
        return await agent_requests.transition(tx, request["request_id"], event, expect_rev=request["rev"])


async def _error_outcome(seg: Segment, error: BaseException) -> SegmentOutcome:
    if isinstance(error, GraphRecursionError):
        return SegmentOutcome(SegmentExit.LIMIT, ExitCode.RECURSION_LIMIT)
    if isinstance(error, GraphDrained):
        return SegmentOutcome(SegmentExit.ERROR, ExitCode.BACKEND_SHUTDOWN)
    if isinstance(error, (asyncio.CancelledError, GeneratorExit, thread_stop.RunStoppedByUser)):
        if (seg.exit_hint is not None and seg.exit_hint.exit == SegmentExit.STOPPED
                and seg.exit_hint.exit_code == ExitCode.GOAL_END):
            return seg.exit_hint
        if isinstance(error, thread_stop.RunStoppedByUser):
            if seg.thread_id and seg.database is not None:
                await thread_stop.is_stopped(seg.thread_id)
            return thread_stop.stopped_outcome(seg.thread_id)
        if await thread_stop.is_stopped(seg.thread_id):
            return thread_stop.stopped_outcome(seg.thread_id)
        if thread_stop.is_internal_cancel(seg.thread_id, seg.run_id):
            return SegmentOutcome(SegmentExit.ERROR, ExitCode.INTERNAL_CANCEL)
    # An instance of the model error can only exist after its SDKs are loaded.
    model_error_type = getattr(sys.modules.get("topdown_agent.models.errors"), "ModelCallError", None)
    if model_error_type is not None and isinstance(error, model_error_type):
        seg.retry_after = getattr(error, "retry_after_s", None)
        return SegmentOutcome(SegmentExit.ERROR, f"LLM_{error.kind.upper()}")
    return SegmentOutcome(SegmentExit.ERROR, f"EXCEPTION:{type(error).__name__}")


def record_subagent_task(
    config: Any, run_id: str, *, thread_id: str = "", request_id: str = "",
) -> bool:
    """Attach a started sub-agent ``run_id`` to the active :class:`Segment`, if one matches."""
    seg: Segment | None = None
    if isinstance(config, Mapping):
        cfg_run = str((config.get("configurable") or {}).get("run_id") or "")
        seg = segments.find(cfg_run) if cfg_run else None
    if seg is None and thread_id:
        cand = segments.for_thread(thread_id)
        if cand is not None and (not request_id or not cand.request_id or cand.request_id == request_id):
            seg = cand
    if seg is None:
        return False
    if run_id not in seg.subagent_task_ids:
        seg.subagent_task_ids.append(run_id)
    return True


_WRITE_MEMORY_OPS = frozenset({"create", "str_replace", "delete"})
_MEMORY_SCOPES = frozenset({"user", "workspace"})


def normalize_memory_op(raw: Any) -> MemoryOperation | None:
    """Return a validated write-side memory op dict, or None for non-write/malformed entries."""
    if not isinstance(raw, Mapping) or raw.get("op") not in _WRITE_MEMORY_OPS:
        return None
    scope = raw.get("scope")
    if not isinstance(scope, str) or scope not in _MEMORY_SCOPES:
        logger.warning("Ignoring memory op with invalid scope: %r", scope)
        return None
    name = raw.get("name")
    if not isinstance(name, str) or not name:
        return None
    return {"op": str(raw["op"]), "scope": scope, "name": name}


def record_memory_op(
    segment_id: str | None,
    thread_id: str | None,
    op: MemoryOperation,
) -> None:
    """Attach a successful memory write to the active segment without raising on miss."""
    seg = segments.find(segment_id) if segment_id else None
    if seg is None and thread_id:
        seg = segments.for_thread(thread_id)
    if seg is None:
        logger.warning(
            "No active segment for memory op (segment_id=%r, thread_id=%r)",
            segment_id,
            thread_id,
        )
        return
    normalized = normalize_memory_op(op)
    if normalized is None:
        logger.warning("Ignoring non-write or incomplete memory op on run %s", seg.run_id)
        return
    seg.memory_ops.append(normalized)


async def _resolve_outcome(seg: Segment, error: BaseException | None) -> SegmentOutcome:
    outcome = seg.outcome
    if outcome is None:
        outcome = await _error_outcome(seg, error) if error is not None else seg.exit_hint
    if outcome is None:
        logger.error("Agent segment exit was unset for run %s", seg.run_id)
        outcome = SegmentOutcome(SegmentExit.ERROR, ExitCode.EXIT_UNSET)
    return replace(
        outcome,
        checks_fired=tuple(seg.checks_fired),
        submitted_run_ids=tuple(dict.fromkeys(seg.submitted_run_ids)),
        subagent_task_ids=tuple(dict.fromkeys(seg.subagent_task_ids)),
        memory_ops=tuple(seg.memory_ops) or tuple(outcome.memory_ops),
    )


async def _stopped_segment_effect(
    tx: Any, request: Row | None, row: SegmentRow,
) -> goal_controller.GoalEndEffect | None:
    if request is not None and request["state"] == RequestState.STOPPED:
        return await goal_controller.apply_segment_end(tx, row, None, account_only=True)
    return None


async def _finish_request(
    db: Database,
    seg: Segment,
    outcome: SegmentOutcome,
    row: SegmentRow,
    *,
    attention: dict[str, Any] | None = None,
    goal_prep: goal_controller.SegmentEndPrep | None = None,
) -> tuple[bool, goal_controller.GoalEndEffect | None]:
    async with db.write() as tx:
        if not await agent_segments.insert(tx, row):
            return False, None
        request = await agent_requests.get(tx, seg.request_id)
        if request is None or request["current_run_id"] != seg.run_id:
            return False, await _stopped_segment_effect(tx, request, row)
        if attention is not None:
            await agent_requests.set_attention(tx, seg.request_id, attention)
            request = await agent_requests.get(tx, seg.request_id)
            if request is None or request["current_run_id"] != seg.run_id:
                return False, await _stopped_segment_effect(tx, request, row)
        event = request_state.SegmentEnded(outcome, row["ended_at"])
        await agent_requests.transition(tx, seg.request_id, event, expect_rev=request["rev"])
        goal_effect = await goal_controller.apply_segment_end(tx, row, goal_prep)
    return True, goal_effect


_SKILL_SNAPSHOT_MAX = 256
_SKILL_HASH_CACHE_MAX = 16
_request_skill_snapshots: dict[tuple[str, str, str], str | None] = {}
_skill_index_by_hash: dict[tuple[str, str, int], str | None] = {}


def _skills_dir_signature(root: Path) -> str:
    if not root.is_dir():
        return ""
    digest = hashlib.sha256()
    for d in skills._scan_dir(root):
        skill_md = d / "SKILL.md"
        try:
            raw = skill_md.read_bytes()
        except OSError:
            continue
        digest.update(d.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(raw)
        for rel in skills._scan_resources(d):
            digest.update(rel.encode("utf-8"))
    return digest.hexdigest()


def _lru_put(cache: dict[Any, Any], key: Any, value: Any, *, limit: int) -> None:
    if key in cache:
        cache.pop(key)
    elif len(cache) >= limit:
        cache.pop(next(iter(cache)))
    cache[key] = value


def cached_skill_index(config: Any, thread_id: str, builder: Callable[[], str | None]) -> str | None:
    """Return a request-scoped snapshot of the skill catalog index."""
    seg = (segments.current(config) if config else None) or (segments.for_thread(thread_id) if thread_id else None)
    req_id = seg.request_id if seg is not None else ""
    if not req_id:
        return builder()
    root = skills._DEFAULT_DIR
    root_key = str(root)
    db = seg.database if seg is not None else None
    db_key = str(db.db_path) if db is not None and getattr(db, "db_path", None) else str(id(db))
    req_key = (req_id, root_key, db_key)
    if req_key in _request_skill_snapshots:
        val = _request_skill_snapshots.pop(req_key)
        _request_skill_snapshots[req_key] = val
        return val
    hash_key = (root_key, _skills_dir_signature(root), id(builder))
    if hash_key in _skill_index_by_hash:
        rendered = _skill_index_by_hash.pop(hash_key)
        _skill_index_by_hash[hash_key] = rendered
    else:
        rendered = builder()
        _lru_put(_skill_index_by_hash, hash_key, rendered, limit=_SKILL_HASH_CACHE_MAX)
    _lru_put(_request_skill_snapshots, req_key, rendered, limit=_SKILL_SNAPSHOT_MAX)
    return rendered


class RequestScope(AsyncCallbackHandler):
    """Open and close one segment per root run of the compiled agent graph."""

    run_inline = True  # noqa: V107 - LangChain reads this before dispatching the callback.
    raise_error = True  # noqa: V107 - LangChain propagates failures from this callback.

    def __init__(self, graph_name: str, database: Database | None = None) -> None:
        self._graph_name = graph_name
        self._database = database
        self._completed: deque[str] = deque(maxlen=256)

    async def on_chain_start(
        self, _serialized: dict[str, Any] | None, inputs: Any, *, run_id: UUID,
        parent_run_id: UUID | None = None, metadata: dict[str, Any] | None = None, **kwargs: Any,
    ) -> None:
        if parent_run_id is not None or kwargs.get("name") != self._graph_name:
            return
        if str(run_id) in self._completed or segments.find(str(run_id)) is not None:
            logger.warning("Ignoring repeated start callback for run %s", run_id)
            return
        checkpoint_id = (metadata or {}).get("checkpoint_id")
        kind, mode = classify_input(inputs, checkpoint_id=str(checkpoint_id) if checkpoint_id else None)
        sys_ev = _system_event(inputs)
        event_name = str(sys_ev.get("event")) if isinstance(sys_ev, dict) and sys_ev.get("event") else None
        thread_id = str((metadata or {}).get("thread_id") or "")
        db = self._database if self._database is not None else get_job_store().database
        seg = Segment(thread_id, str(run_id), kind, mode, database=db, event=event_name)
        segments.register(seg)
        try:
            await ensure_open(db)
            try:
                request = await _start_request(db, seg, inputs)
            except StaleRequestRevisionError:
                logger.warning("Retrying a stale request revision when opening run %s", run_id)
                request = await _start_request(db, seg, inputs)
            seg.request_id = request["request_id"]
            seg.fired_checks = set(json.loads(request["checks_fired_json"]))
            thread_stop.clear_stop_exit_code(thread_id)
        except BaseException:
            segments.remove(seg)
            raise
        thread_events.publish(thread_id, "request")

    async def on_chain_end(
        self, outputs: Any, *, run_id: UUID, parent_run_id: UUID | None = None, **kwargs: Any,
    ) -> None:
        if parent_run_id is None:
            await self._close(str(run_id), None)

    async def on_chain_error(
        self, error: BaseException, *, run_id: UUID, parent_run_id: UUID | None = None, **kwargs: Any,
    ) -> None:
        if parent_run_id is None:
            await self._close(str(run_id), error)

    async def _segment_disk_events(self, db: Database, thread_id: str) -> tuple[anomaly.DiskEvent, ...]:
        if not thread_id:
            return ()
        try:
            async with db.read() as conn:
                record = await threads.get_thread(conn, thread_id)
        except Exception:
            logger.exception("Failed to resolve workspace for disk measurement on thread %s", thread_id)
            return ()
        if record is None or not record.workspace_root:
            return ()
        try:
            return await asyncio.to_thread(disk.measure_workspace_disk, record.workspace_root, thread_id)
        except Exception:
            logger.exception("Disk measurement failed on thread %s", thread_id)
            return ()

    async def _close(self, run_id: str, error: BaseException | None) -> None:
        seg = segments.find(run_id)
        if run_id in self._completed or (seg is not None and seg.closing):
            logger.warning("Ignoring repeated close callback for run %s", run_id)
            return
        if seg is None:
            return
        seg.closing = True
        ended_at = datetime.now(UTC)
        goal_effect: goal_controller.GoalEndEffect | None = None
        changed = False
        try:
            db = seg.database
            assert db is not None
            outcome = await _resolve_outcome(seg, error)
            disk_events = await self._segment_disk_events(db, seg.thread_id)
            attention = await anomaly.evaluate_segment_end(
                db, seg, outcome, ended_at=ended_at, disk_events=disk_events
            )
            row = await asyncio.to_thread(build_row, seg, outcome, ended_at=ended_at)
            goal_prep = await goal_controller.prepare_segment_end(db, seg, row)
            try:
                changed, goal_effect = await _finish_request(
                    db, seg, outcome, row, attention=attention, goal_prep=goal_prep,
                )
            except StaleRequestRevisionError:
                logger.warning("Retrying a stale request revision when closing run %s", run_id)
                changed, goal_effect = await _finish_request(
                    db, seg, outcome, row, attention=attention, goal_prep=goal_prep,
                )
            self._completed.append(run_id)
        finally:
            segments.remove(seg)
        if changed:
            thread_events.publish(seg.thread_id, "request")
        if goal_effect is not None:
            if goal_effect.goal_changed:
                thread_events.publish(seg.thread_id, "goal")
            if goal_effect.kick_outbox:
                from topdown_agent.agent import wake_delivery

                wake_delivery.kick(seg.thread_id)
            if goal_effect.verify_goal_id:
                goal_controller.schedule_verify(db, goal_id=goal_effect.verify_goal_id, thread_id=seg.thread_id)


def compile_agent_graph(
    builder: StateGraph, *, checkpointer: Checkpointer = None, database: Database | None = None,
    name: str | None = None,
) -> CompiledStateGraph:
    """Compile the agent with a root-run callback and the caller's checkpoint backend."""
    from topdown_agent.config.settings import studio_recursion_limit

    graph = builder.compile(checkpointer=checkpointer, name=name)
    return graph.with_config(
        callbacks=[RequestScope(graph.get_name(), database)], recursion_limit=studio_recursion_limit(),
    )
