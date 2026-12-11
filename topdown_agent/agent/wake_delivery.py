"""Outbox-backed wake delivery scheduler and C4/E-1/E-4 routing."""
from __future__ import annotations

import asyncio
import contextlib
import importlib
import json
import logging
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from sqlite3 import Row
from typing import Any, Literal
from weakref import WeakSet, ref

from topdown_agent.agent import goal as goal_mode
from topdown_agent.agent import goal_controller, wake
from topdown_agent.db.bootstrap import ensure_open
from topdown_agent.db.connection import Database
from topdown_agent.repos import agent_requests, agent_segments, wake_outbox
from topdown_agent.repos import tool_tasks as tool_tasks_repo
from topdown_agent.runtime import deletion_gate, run_table, state_db, task_lifecycle, thread_events

logger = logging.getLogger(__name__)

MAX_POLL_SECONDS = 30.0
BUSY_POLL_SECONDS = 1.0
ENRICH_TIMEOUT_SECONDS = 2.0
BASE_BACKOFF_SECONDS = 2
MAX_BACKOFF_SECONDS = 60
_RUNS_LIST_LIMIT = 20
_ACTIVE_SWEEP_STATES = frozenset({"CREATED", "RUNNING", "PAUSED", "AWAITING_APPROVAL", "FALLBACK_TAKEN"})
_TERMINAL_STATES = frozenset({"COMPLETED", "FAILED", "CANCELLED", "INTERRUPTED"})

_EVENT_PRIORITY = {
    "final": 0, "needs_decision": 0, "interrupted": 0, "samples_confirmed": 0, "resumed": 0,
    "tool_acquire_completed": 0, "tool_acquire_failed": 0, "tool_acquire_awaiting_user": 0,
    "progress": 1, "goal_continue": 2, "goal_closing": 3,
}


@dataclass
class _DeliveryState:
    loop_task: asyncio.Task[None] | None = None
    stop_event: asyncio.Event | None = None
    wake_event: asyncio.Event | None = None
    loop: asyncio.AbstractEventLoop | None = None
    unsub_kick: Callable[[], None] | None = None
    get_store: Callable[[], Any] | None = None
    client: Any = None
    thread_locks: dict[str, asyncio.Lock] = field(default_factory=dict)
    thread_tasks: dict[str, asyncio.Task[None]] = field(default_factory=dict)
    busy_threads: set[str] = field(default_factory=set)
    kicked_threads: set[str] = field(default_factory=set)
    thread_configs: dict[str, dict[str, Any]] = field(default_factory=dict)
    job_configs: dict[str, dict[str, Any]] = field(default_factory=dict)
    last_db_path: Path | None = None
    last_db_ref: ref[Database] | None = None
    seen_open_dbs: WeakSet[Database] = field(default_factory=WeakSet)
    shared_db_ref: ref[Database] | None = None
    shutting_down: bool = False


@dataclass
class _DeliveryCtx:
    db: Database
    sdk: Any
    row: Row | Mapping[str, Any]
    facts: dict[str, Any]
    mid: str
    get_store: Callable[[], Any] | None


_STATE = _DeliveryState()


def current_db_path() -> Path | None:
    """Return the most recently resolved SQLite database path for synchronous checks."""
    db = _STATE.last_db_ref() if _STATE.last_db_ref is not None else None
    if db is None or not db.is_open:
        return None
    return _STATE.last_db_path


def _record_db_path(db: Database) -> None:
    if getattr(db, "db_path", None):
        _STATE.last_db_path = Path(db.db_path)
        _STATE.last_db_ref = ref(db)
    if db.is_open:
        _STATE.seen_open_dbs.add(db)


def _injected_store_closed(get_store: Callable[[], Any] | None) -> bool:
    store = get_store() if callable(get_store) else None
    db = getattr(store, "database", None) if store is not None else None
    if isinstance(db, Database):
        if db.is_open:
            _STATE.seen_open_dbs.add(db)
            return False
        return db in _STATE.seen_open_dbs
    shared = _STATE.shared_db_ref() if _STATE.shared_db_ref is not None else None
    return bool(shared is not None and not shared.is_open
                and state_db._database is None and state_db.get_job_store.cache_info().currsize == 0)


def _is_shutting_down() -> bool:
    return _STATE.shutting_down or task_lifecycle.shutting_down()


def begin_shutdown() -> None:
    """Stop scheduling and reject ensure_started before observers unwind."""
    _STATE.shutting_down = True
    if _STATE.unsub_kick is not None:
        _STATE.unsub_kick()
        _STATE.unsub_kick = None
    if _STATE.stop_event is not None:
        _STATE.stop_event.set()
    if _STATE.wake_event is not None:
        _STATE.wake_event.set()


def remember_config(
    thread_id: str,
    job_id: str | None,
    config: Mapping[str, Any] | None,
    *,
    extra: Mapping[str, Any] | None = None,
) -> None:
    """Cache UI language, model selection, assistant id, and workspace hints for this process."""
    if not thread_id:
        return
    cfg = dict(config.get("configurable") or {}) if isinstance(config, Mapping) else {}
    merged = {k: v for k, v in cfg.items() if k in ("ui_lang", "model_id", "assistant_id") and v}
    if isinstance(extra, Mapping):
        keys = ("assistant_id", "ui_lang", "model_id", "workspace_root", "submitted")
        merged.update({k: extra[k] for k in keys if extra.get(k) is not None})
    if not merged:
        return
    _STATE.thread_configs[thread_id] = {**_STATE.thread_configs.get(thread_id, {}), **merged}
    if job_id:
        _STATE.job_configs[job_id] = {**_STATE.job_configs.get(job_id, {}), **merged}


def _clear_transient_state() -> None:
    if _STATE.unsub_kick is not None:
        _STATE.unsub_kick()
    for attr in ("unsub_kick", "loop_task", "stop_event", "wake_event", "loop",
                 "get_store", "client", "last_db_path", "last_db_ref", "shared_db_ref"):
        setattr(_STATE, attr, None)
    for attr in ("thread_locks", "thread_tasks", "busy_threads", "kicked_threads",
                 "thread_configs", "job_configs", "seen_open_dbs"):
        getattr(_STATE, attr).clear()
    _STATE.shutting_down = False

def _loop_stopping() -> bool:
    cur = asyncio.current_task()
    return (_is_shutting_down() or (_STATE.stop_event is not None and _STATE.stop_event.is_set())
            or (cur is not None and cur.cancelling()) or _injected_store_closed(_STATE.get_store))


def kick(thread_id: str | None = None) -> None:
    """Signal the scheduler loop to inspect newly enqueued outbox notices."""
    if _is_shutting_down():
        return
    if thread_id and thread_id in _STATE.thread_tasks:
        _STATE.kicked_threads.add(thread_id)
    ev, loop = _STATE.wake_event, _STATE.loop
    if ev is None or loop is None or loop.is_closed():
        return
    try:
        running = asyncio.get_running_loop()
    except RuntimeError:
        running = None
    if running is loop:
        ev.set()
    else:
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(ev.set)


def start(
    get_store: Callable[[], Any] | None = None, *, client: Any = None, poll_immediately: bool = True,
) -> asyncio.Task[None] | None:
    """Start the outbox delivery scheduler and subscribe to outbox kick notifications."""
    if _is_shutting_down():
        return None
    loop = asyncio.get_running_loop()
    if _STATE.loop is not None and _STATE.loop is not loop:
        _clear_transient_state()
    if get_store is not None:
        _STATE.get_store = get_store
        store = get_store() if callable(get_store) else None
        store_db = getattr(store, "database", None) if store is not None else None
        if isinstance(store_db, Database):
            _STATE.seen_open_dbs.add(store_db) if store_db.is_open else _STATE.seen_open_dbs.discard(store_db)
    if client is not None:
        _STATE.client = client
    if _STATE.loop_task is not None and not _STATE.loop_task.done() and _STATE.loop is loop:
        if poll_immediately:
            kick()
        return _STATE.loop_task
    if _STATE.unsub_kick is not None:
        _STATE.unsub_kick()
    _STATE.stop_event = asyncio.Event()
    _STATE.wake_event = asyncio.Event()
    _STATE.loop = loop
    _STATE.unsub_kick = run_table.register_outbox_kick(kick)
    coro = _scheduler_loop(poll_immediately=poll_immediately)
    _STATE.loop_task = loop.create_task(coro, name="wake_delivery.scheduler")
    return _STATE.loop_task


def ensure_started(
    get_store: Callable[[], Any] | None = None, *, client: Any = None, poll_immediately: bool = True,
) -> None:
    """Ensure the scheduler loop is running without resetting active state."""
    if not _is_shutting_down():
        start(get_store, client=client, poll_immediately=poll_immediately)


async def shutdown() -> None:
    """Stop the delivery scheduler and clear transient in-process state."""
    begin_shutdown()
    try:
        tasks = [t for t in (_STATE.loop_task, *_STATE.thread_tasks.values()) if t is not None]
        _STATE.loop_task = None
        _STATE.thread_tasks.clear()
        for task in tasks:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
    finally:
        _clear_transient_state()


def thread_lock(thread_id: str) -> asyncio.Lock:
    """Return the per-thread delivery lock so callers can serialize with active delivery."""
    return _lock_for(thread_id)


async def resolve_database(get_store: Callable[[], Any] | None = None, thread_id: str | None = None) -> Database:
    """Resolve and open the SQLite Database via store callback, active segment, or default store."""
    if _is_shutting_down():
        raise RuntimeError("wake_delivery is shutting down")
    store = get_store() if callable(get_store) else None
    db = getattr(store, "database", None) if store is not None else None
    if db is None and thread_id:
        from topdown_agent.agent.request_scope import segments

        seg = segments.for_thread(thread_id)
        db = seg.database if seg is not None else None
    used_shared = db is None
    if db is None:
        if _STATE.loop_task is not None and _injected_store_closed(get_store):
            raise RuntimeError("wake_delivery shared store closed")
        db = (await asyncio.to_thread(state_db.get_job_store)).database
    await ensure_open(db)
    _record_db_path(db)
    if used_shared:
        _STATE.shared_db_ref = ref(db)
    return db


def _lock_for(thread_id: str) -> asyncio.Lock:
    lock = _STATE.thread_locks.get(thread_id)
    if lock is None:
        lock = asyncio.Lock()
        _STATE.thread_locks[thread_id] = lock
    return lock


@contextmanager
def _thread_logging_context(thread_id: str) -> Iterator[None]:
    """Bind LangGraph worker logging solely to thread_id for wake delivery calls (L6)."""
    try:
        lg_log = importlib.import_module("langgraph_api.logging")
    except ImportError:
        yield
        return
    token = lg_log.worker_config.set(None)
    try:
        lg_log.set_logging_context({"thread_id": thread_id})
        yield
    finally:
        lg_log.worker_config.reset(token)


def _message_id(notice_id: str, facts: Mapping[str, Any]) -> str:
    explicit = facts.get("message_id")
    if isinstance(explicit, str) and explicit.startswith(wake.NOTICE_ID_PREFIX):
        return explicit
    return f"{wake.NOTICE_ID_PREFIX}{notice_id}"


def _parse_facts(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError):
        return {}
    return dict(parsed) if isinstance(parsed, dict) else {}


def _has_message_id(msgs: Any, message_id: str) -> bool:
    return any(
        (isinstance(m, Mapping) and m.get("id") == message_id) or getattr(m, "id", None) == message_id
        for m in msgs or ()
    )


def _run_has_message(run: Mapping[str, Any], message_id: str) -> bool:
    return _has_message_id(((run.get("kwargs") or {}).get("input") or {}).get("messages"), message_id)


def _state_has_message(state: Mapping[str, Any], message_id: str) -> bool:
    return _has_message_id((state.get("values") or {}).get("messages"), message_id)


def _rw() -> Any:
    return importlib.import_module("topdown_agent.agent.run_wake")


async def _inspect_thread(
    client: Any, thread_id: str, message_id: str,
) -> tuple[Literal["free", "busy", "delivered"], dict[str, Any]]:
    runs = await client.runs.list(thread_id, limit=_RUNS_LIST_LIMIT)
    state = await client.threads.get_state(thread_id)
    if _state_has_message(state, message_id) or any(_run_has_message(r, message_id) for r in runs):
        return "delivered", state
    if any(r.get("status") in ("pending", "running") for r in runs):
        return "busy", state
    if await _rw().has_waiting_approval(thread_id, state):
        return "busy", state
    return "free", state


async def _check(client: Any, thread_id: str, message_id: str) -> Literal["free", "busy", "delivered"]:
    """Inspect a thread's recent 20 runs, messages, and approval state for delivery gating (E-1)."""
    verdict, _state = await _inspect_thread(client, thread_id, message_id)
    return verdict


async def _mark_delivered_and_publish(
    db: Database, notice_id: str, thread_id: str, delivered_as: Literal["run", "history"], *, publish: bool = True,
) -> None:
    async with db.write() as tx:
        changed = await wake_outbox.mark_delivered(tx, notice_id, delivered_as)
    if changed and publish:
        thread_events.publish(thread_id, "wake")


async def _progress_superseded(db: Database, row: Row | Mapping[str, Any], facts: Mapping[str, Any]) -> bool:
    run_id = row["run_id"]
    parent_job = str(facts.get("parent_job_id") or "")
    async with db.read() as conn:
        if run_id:
            run_row = await run_table.get_run(conn, run_id=run_id)
            if run_row is not None and run_row["state"] in _TERMINAL_STATES:
                return True
        if not parent_job:
            return False
        async with conn.execute(
            "SELECT 1 FROM wake_outbox WHERE thread_id = ? "
            "AND event IN ('final', 'interrupted', 'needs_decision') "
            "AND (run_id = ? OR json_extract(facts_json, '$.job_id') = ?) LIMIT 1",
            (row["thread_id"], run_id, parent_job),
        ) as cur:
            return await cur.fetchone() is not None


async def _autosearch_superseded(db: Database, facts: Mapping[str, Any]) -> bool:
    if facts.get("job_kind") != "autosearch" and facts.get("source") != "autosearch":
        return False
    run_id = str(facts.get("run_id") or facts.get("job_id") or (facts.get("data") or {}).get("run_id") or "")
    if not run_id:
        return False
    from topdown_agent.runtime.experimentalist.store import autosearch_latest_and_sweep

    async with db.read() as conn:
        sweep_id, latest_attempt = await autosearch_latest_and_sweep(conn, run_id)
        facts_attempt = facts.get("attempt")
        if latest_attempt is not None and facts_attempt is not None and latest_attempt > int(facts_attempt):
            return True
        async with conn.execute("SELECT state, finished_at FROM sweep_runs WHERE run_id = ?", (sweep_id,)) as cur:
            sweep = await cur.fetchone()
    if sweep is None:
        return False
    if sweep["state"] in _ACTIVE_SWEEP_STATES:
        return True
    expected_fin = facts.get("finished_at") or (facts.get("data") or {}).get("finished_at")
    return bool(expected_fin and sweep["finished_at"] and sweep["finished_at"] != expected_fin)


def _merge_config(
    thread_id: str, job_id: str | None, facts: Mapping[str, Any], meta: Mapping[str, Any],
) -> dict[str, Any]:
    raw_cfg = facts.get("config")
    cfg = dict(raw_cfg.get("configurable") or {}) if isinstance(raw_cfg, Mapping) else {}
    t_cached = _STATE.thread_configs.get(thread_id, {})
    gid = str(facts.get("job_group_id") or "")
    j_cached = _STATE.job_configs.get(gid) or _STATE.job_configs.get(job_id or "") or {}
    meta_keep = {k: v for k, v in meta.items() if k in ("ui_lang", "model_id", "assistant_id", "graph_id") and v}
    return {**t_cached, **j_cached, **cfg, **meta_keep}


def _resolve_lang(merged: Mapping[str, Any], facts: Mapping[str, Any], meta: Mapping[str, Any]) -> str:
    return str(facts.get("ui_lang") or merged.get("ui_lang") or meta.get("ui_lang") or "en")


def _resolve_assistant_id(merged: Mapping[str, Any], facts: Mapping[str, Any], meta: Mapping[str, Any]) -> str:
    val = facts.get("assistant_id") or merged.get("assistant_id") or meta.get("assistant_id") or meta.get("graph_id")
    return str(val or "topdown_agent")


def _build_run_config(merged: Mapping[str, Any], facts: Mapping[str, Any], meta: Mapping[str, Any]) -> dict[str, Any]:
    raw_cfg = facts.get("config")
    fact_cfg = dict(raw_cfg.get("configurable") or {}) if isinstance(raw_cfg, Mapping) else {}
    configurable: dict[str, Any] = {}
    if isinstance(lang := facts.get("ui_lang") or fact_cfg.get("ui_lang") or merged.get("ui_lang"), str) and lang:
        configurable["ui_lang"] = lang
    meta_model = meta.get("model_id")
    model_id = meta_model if isinstance(meta_model, str) and meta_model else (
        fact_cfg.get("model_id") or merged.get("model_id")
    )
    if isinstance(model_id, str) and model_id:
        configurable["model_id"] = model_id
    return {"configurable": configurable} if configurable else {}


async def _thread_metadata(client: Any, thread_id: str) -> dict[str, Any]:
    try:
        info = await client.threads.get(thread_id)
    except Exception as exc:
        if _rw()._status_code(exc) == 404:
            raise
        return {}
    meta = info.get("metadata") if isinstance(info, Mapping) else {}
    return dict(meta) if isinstance(meta, Mapping) else {}


async def _dispatch_wake_msg(
    ctx: _DeliveryCtx, msg: dict[str, Any], merged: Mapping[str, Any], meta: Mapping[str, Any], *, history: bool,
) -> str:
    if _is_shutting_down():
        return "stopping"
    thread_id, nid = str(ctx.row["thread_id"]), str(ctx.row["notice_id"])
    if history:
        await ctx.sdk.threads.update_state(thread_id, {"messages": [msg]})
        await _mark_delivered_and_publish(ctx.db, nid, thread_id, "history")
        return "history"
    await ctx.sdk.runs.create(
        thread_id, _resolve_assistant_id(merged, ctx.facts, meta),
        input={"messages": [msg]}, config=_build_run_config(merged, ctx.facts, meta), multitask_strategy="reject",
    )
    await _mark_delivered_and_publish(ctx.db, nid, thread_id, "run")
    return "run"


async def _deliver_conversion(
    ctx: _DeliveryCtx, planning: tuple[Any, str | None, Any, bool], messages: list[Any],
) -> str:
    rw, thread_id, nid = _rw(), str(ctx.row["thread_id"]), str(ctx.row["notice_id"])
    request, latest_req_id, goal, attempt_advanced = planning
    conv_data = dict(ctx.facts.get("data") or {})
    newer = rw._newer_conversion_result(messages, conv_data)
    history_only = rw._conversion_result_followed_by_reply(messages, newer if newer is not None else conv_data)
    event_obj = {
        "event": str(ctx.row["event"]), "request_id": ctx.facts.get("request_id") or ctx.row["request_id"],
        "is_last": bool(ctx.facts.get("is_last", True)),
    }
    plan = wake.plan_wake(event_obj, request, latest_req_id, goal, attempt_advanced=attempt_advanced)
    meta = await _thread_metadata(ctx.sdk, thread_id)
    merged = _merge_config(thread_id, ctx.facts.get("job_id"), ctx.facts, meta)
    lang = _resolve_lang(merged, ctx.facts, meta)
    effective_plan = wake.WakePlan(deliver="history") if history_only else plan
    sys_ev = wake.build_system_event(effective_plan, ctx.facts)
    objective = (
        wake.resolve_objective_for_wake(effective_plan, goal, request, messages)
        if not history_only and effective_plan.objective
        else None
    )
    text = rw._conversion_notice(
        {"job_id": ctx.facts.get("job_id") or nid, **ctx.facts},
        newer, lang=lang, plan=effective_plan, objective=objective,
    )
    msg = {"type": "human", "id": ctx.mid, "content": text, "additional_kwargs": {"system_event": sys_ev}}
    return await _dispatch_wake_msg(ctx, msg, merged, meta, history=history_only or plan.deliver == "history")


async def _load_planning_context(
    db: Database, row: Row | Mapping[str, Any], facts: Mapping[str, Any],
) -> tuple[Any, Any, Any, str | None, Any, bool, list[Row]]:
    thread_id = str(row["thread_id"])
    task_id = row["tool_task_id"] if "tool_task_id" in row.keys() else None  # noqa: SIM118 — Row or Mapping
    async with db.read() as conn:
        run_row = await run_table.get_run(conn, run_id=row["run_id"]) if row["run_id"] else None
        task_row = await tool_tasks_repo.get(conn, str(task_id)) if task_id else None
        req_id = (facts.get("request_id") or row["request_id"]
                  or (run_row["request_id"] if run_row else None) or (task_row["request_id"] if task_row else None))
        request = await agent_requests.get(conn, req_id) if req_id else None
        latest = await agent_requests.latest(conn, thread_id)
        segs = await agent_segments.for_request(conn, str(req_id)) if req_id else []
        latest_attempt = None
        if run_row is not None and run_row["kind"] == "autosearch":
            from topdown_agent.runtime.experimentalist.store import autosearch_latest_and_sweep
            _, latest_attempt = await autosearch_latest_and_sweep(conn, str(run_row["run_id"]))
    latest_req_id, facts_attempt = (latest["request_id"] if latest is not None else None), facts.get("attempt")
    eff_attempt = (
        max(int(run_row["attempt"]), int(latest_attempt or 0)) if run_row is not None
        else (int(task_row["attempt"]) if task_row is not None else 0)
    )
    has_subject = run_row is not None or task_row is not None
    attempt_advanced = bool(has_subject and facts_attempt is not None and eff_attempt > int(facts_attempt))
    goal = await asyncio.to_thread(goal_mode.load, thread_id)
    return run_row, task_row, request, latest_req_id, goal, attempt_advanced, segs


def _already_reported_in_messages(event: str, facts: Mapping[str, Any], messages: list[Any]) -> bool:
    if event not in ("final", "interrupted"):
        return False
    rw = _rw()
    if facts.get("job_kind") == "autosearch" or facts.get("source") == "autosearch":
        run_id = str(facts.get("run_id") or facts.get("job_id") or (facts.get("data") or {}).get("run_id") or "")
        fin = str(facts.get("finished_at") or (facts.get("data") or {}).get("finished_at") or "")
        return bool(run_id and rw._autosearch_already_reported(messages, run_id, fin))
    terminal = str(facts.get("status") or facts.get("terminal") or "")
    cands = (str(facts.get("job_group_id") or ""), str(facts.get("job_id") or ""))
    return any(bool(cid and terminal and rw._already_reported(messages, cid, terminal)) for cid in dict.fromkeys(cands))


def _resolve_sdk_client(client: Any) -> Any:
    if client is not None or _STATE.client is not None:
        return client if client is not None else _STATE.client
    return _rw()._client()


async def _send_rendered_wake(
    ctx: _DeliveryCtx, plan: wake.WakePlan, goal: Any, *, request: Any = None, messages: Sequence[Any] = (),
) -> str:
    thread_id = str(ctx.row["thread_id"])
    meta = await _thread_metadata(ctx.sdk, thread_id)
    render_facts = goal_controller.enrich_render_facts(ctx.facts, goal)
    merged = _merge_config(thread_id, render_facts.get("job_id"), render_facts, meta)
    lang = _resolve_lang(merged, render_facts, meta)
    objective = wake.resolve_objective_for_wake(plan, goal, request, messages)
    if "envelope_json" not in render_facts and isinstance(raw := render_facts.get("report"), str) and raw:
        render_facts["envelope_json"] = (
            raw.partition("\n")[2] if raw.startswith(("[Automatic notice", "[平台通知")) else raw
        ) or raw
    msg = wake.render_wake_message(plan, render_facts, lang=lang, objective=objective)
    msg["id"] = ctx.mid
    return await _dispatch_wake_msg(ctx, msg, merged, meta, history=plan.deliver == "history")


def _normalize_run_facts(
    facts: dict[str, Any], row: Row | Mapping[str, Any],
    run_row: Mapping[str, Any] | None, task_row: Mapping[str, Any] | None = None,
) -> Any:
    req_id = (facts.get("request_id") or row["request_id"]
              or (run_row["request_id"] if run_row is not None else None)
              or (task_row["request_id"] if task_row is not None else None))
    if req_id:
        facts["request_id"] = req_id
    if run_row is not None:
        facts.setdefault("status", run_row["state"])
        facts["job_kind"] = facts.get("job_kind") or facts.get("source") or run_row["kind"]
        if run_row["job_group_id"]:
            facts.setdefault("job_group_id", run_row["job_group_id"])
        facts["job_id"] = str(run_row["run_id"])
    elif task_row is not None or str(row["event"]) in wake_outbox.TOOL_ACQUIRE_EVENTS:
        tool_tasks_repo.apply_task_facts(facts, task_row)
    elif not facts.get("job_kind") and (rk := facts.get("source") or facts.get("kind")) in wake._VALID_JOB_KINDS:
        facts["job_kind"] = rk
    return req_id


async def _deliver_locked(ctx: _DeliveryCtx) -> str:
    if _is_shutting_down():
        return "stopping"
    thread_id, nid, event = str(ctx.row["thread_id"]), str(ctx.row["notice_id"]), str(ctx.row["event"])
    verdict, state = await _inspect_thread(ctx.sdk, thread_id, ctx.mid)
    if verdict == "delivered":
        await _mark_delivered_and_publish(ctx.db, nid, thread_id, "run")
        return "already_delivered"
    if verdict == "busy":
        return "busy"
    messages = (state.get("values") or {}).get("messages") or []
    run_row, task_row, request, latest_req_id, goal, attempt_advanced, segs = await _load_planning_context(
        ctx.db, ctx.row, ctx.facts,
    )
    if await goal_controller.is_stale_outbox_row(ctx.row, ctx.facts, db=ctx.db, goal=goal):
        await _mark_delivered_and_publish(ctx.db, nid, thread_id, "history", publish=False)
        return "history"
    req_id = _normalize_run_facts(ctx.facts, ctx.row, run_row, task_row)
    jid = str(ctx.facts.get("job_group_id") or (run_row or {}).get("job_group_id") or ctx.facts.get("job_id") or "")
    ctx.facts = await _rw()._enrich_delivery_facts(
        ctx.facts, ctx.get_store, ctx.db, run_row,
        cached_job_cfg=_STATE.job_configs.get(jid), timeout=ENRICH_TIMEOUT_SECONDS,
    )
    if ctx.facts.get("job_kind") == "conversion" or ctx.facts.get("source") == "conversion":
        return await _deliver_conversion(ctx, (request, latest_req_id, goal, attempt_advanced), messages)
    if _already_reported_in_messages(event, ctx.facts, messages):
        return await _send_rendered_wake(
            ctx, wake.WakePlan(deliver="history"), goal, request=request, messages=messages,
        )
    seen_in_seg = wake.job_seen_in_segment(event, run_row, request, segs, messages)
    plan = wake.plan_wake(
        {"event": event, "request_id": req_id, "is_last": bool(ctx.facts.get("is_last", True))},
        request, latest_req_id, goal, attempt_advanced=attempt_advanced, seen_in_segment=seen_in_seg,
    )
    if plan.deliver == "run" and isinstance(ctx.facts.get("sibling_jobs"), list):
        await _rw()._attach_batch_compare(ctx.facts, ctx.get_store, thread_id, nid, fact_keys=wake._FACT_KEYS)
    return await _send_rendered_wake(ctx, plan, goal, request=request, messages=messages)


def _row_facts(row: Row | Mapping[str, Any]) -> dict[str, Any]:
    facts = _parse_facts(row["facts_json"])
    for key in ("event", "notice_id", "thread_id"):
        facts.setdefault(key, row[key])
    if "is_last" in row.keys():  # noqa: SIM118 — supports both sqlite3.Row and Mapping
        facts.setdefault("is_last", bool(row["is_last"]))
    tool_tasks_repo.apply_row_task_id(facts, row)
    return facts


async def _attempt_delivery(ctx: _DeliveryCtx) -> str:
    thread_id, nid = str(ctx.row["thread_id"]), str(ctx.row["notice_id"])
    with _thread_logging_context(thread_id):
        try:
            return await _deliver_locked(ctx)
        except Exception as exc:  # noqa: BLE001 — handle 404 cleanup vs exponential backoff retry uniformly
            if _rw()._status_code(exc) == 404:
                await _mark_delivered_and_publish(ctx.db, nid, thread_id, "history")
                return "history"
            async with ctx.db.write() as tx:
                await wake_outbox.retry(
                    tx, nid, base_delay_seconds=BASE_BACKOFF_SECONDS, max_delay_seconds=MAX_BACKOFF_SECONDS,
                )
            return "retry"


async def deliver_row(
    db: Database, row: Row | Mapping[str, Any], *, client: Any = None, get_store: Callable[[], Any] | None = None,
) -> str:
    """Deliver a single wake_outbox row according to E-4, E-1, runs re-read, and C4 routing."""
    if _is_shutting_down():
        return "stopping"
    thread_id, nid = str(row["thread_id"]), str(row["notice_id"])
    if deletion_gate.is_deleting(thread_id):
        return "deleting"
    async with _lock_for(thread_id):
        if _is_shutting_down():
            return "stopping"
        if deletion_gate.is_deleting(thread_id):
            return "deleting"
        sql = "SELECT delivered_at FROM wake_outbox WHERE notice_id = ?"
        async with db.read() as conn, conn.execute(sql, (nid,)) as cur:
            current = await cur.fetchone()
        if current is None or current["delivered_at"] is not None:
            return "already_delivered"
        facts = _row_facts(row)
        if (await goal_controller.is_stale_outbox_row(row, facts, db=db)
                or (str(row["event"]) == "progress" and await _progress_superseded(db, row, facts))
                or await _autosearch_superseded(db, facts)):
            await _mark_delivered_and_publish(db, nid, thread_id, "history", publish=False)
            return "history"
        ctx = _DeliveryCtx(db=db, sdk=_resolve_sdk_client(client), row=row, facts=facts,
                           mid=_message_id(nid, facts), get_store=get_store or _STATE.get_store)
        return await _attempt_delivery(ctx)


async def _deliver_thread_rows(
    db: Database, rows: list[Row], *, client: Any = None, get_store: Callable[[], Any] | None = None,
) -> dict[str, int]:
    counts: dict[str, int] = {}
    ordered = sorted(
        rows, key=lambda r: (_EVENT_PRIORITY.get(str(r["event"]), 9), str(r["created_at"]), str(r["notice_id"])),
    )
    for row in ordered:
        res = await deliver_row(db, row, client=client, get_store=get_store)
        counts[res] = counts.get(res, 0) + 1
        if res in ("run", "busy", "deleting", "retry", "stopping"):
            break
    return counts


async def deliver_pending(
    db: Database, *, client: Any = None, get_store: Callable[[], Any] | None = None, thread_id: str | None = None,
) -> dict[str, int]:
    """Deliver all due wake_outbox notices grouped and serialized per thread."""
    if _is_shutting_down():
        return {}
    _record_db_path(db)
    async with db.read() as conn:
        rows = await wake_outbox.pending(conn, thread_id=thread_id)
    by_thread: dict[str, list[Row]] = {}
    for row in rows:
        tid = str(row["thread_id"])
        if not deletion_gate.is_deleting(tid):
            by_thread.setdefault(tid, []).append(row)
    if not by_thread:
        return {}
    coros = [_deliver_thread_rows(db, r, client=client, get_store=get_store) for r in by_thread.values()]
    results = await asyncio.gather(*coros)
    totals: dict[str, int] = {}
    for part in results:
        for k, v in part.items():
            totals[k] = totals.get(k, 0) + v
    return totals


async def _next_wake_timeout(db: Database, *, busy: bool = False) -> float:
    timeout = min(float(MAX_POLL_SECONDS), float(BUSY_POLL_SECONDS)) if busy else float(MAX_POLL_SECONDS)
    with contextlib.suppress(ValueError, TypeError):
        async with db.read() as conn, conn.execute(
            "SELECT MIN(next_try_at) FROM wake_outbox WHERE delivered_at IS NULL AND next_try_at IS NOT NULL",
        ) as cur:
            row = await cur.fetchone()
        if row is not None and row[0]:
            due = datetime.fromisoformat(str(row[0]).replace("Z", "+00:00"))
            delta = (due - datetime.now(due.tzinfo)).total_seconds()
            if delta > 0:
                timeout = min(timeout, max(0.01, delta))
    return max(0.01, timeout)


async def _pump_thread(thread_id: str) -> bool:
    if _loop_stopping() or deletion_gate.is_deleting(thread_id):
        return False
    db = await resolve_database(_STATE.get_store, thread_id)
    async with db.read() as conn:
        rows = await wake_outbox.pending(conn, thread_id=thread_id)
    if not rows:
        return False
    counts = await _deliver_thread_rows(db, rows, client=_STATE.client, get_store=_STATE.get_store)
    if counts.get("busy") or counts.get("retry"):
        first = thread_id not in _STATE.busy_threads
        _STATE.busy_threads.add(thread_id)
        if first:
            kick()
        return False
    return not (counts.get("run") or counts.get("deleting") or counts.get("stopping") or not counts)

async def _deliver_thread_worker(thread_id: str) -> None:
    try:
        while not _loop_stopping() and await _pump_thread(thread_id):
            pass
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception("wake_delivery thread worker failed for %s", thread_id)
    finally:
        if _STATE.thread_tasks.get(thread_id) is asyncio.current_task():
            _STATE.thread_tasks.pop(thread_id, None)
        if thread_id in _STATE.kicked_threads:
            _STATE.kicked_threads.discard(thread_id)
            kick()

def _spawn_thread_workers(loop: asyncio.AbstractEventLoop, rows: list[Row]) -> None:
    for tid, t in list(_STATE.thread_tasks.items()):
        if t.done():
            _STATE.thread_tasks.pop(tid, None)
            if not t.cancelled() and t.exception() is not None:
                logger.exception("wake_delivery thread worker failed for %s", tid, exc_info=t.exception())
    for row in rows:
        tid = str(row["thread_id"])
        if deletion_gate.is_deleting(tid) or tid in _STATE.thread_tasks:
            continue
        _STATE.busy_threads.discard(tid)
        _STATE.kicked_threads.discard(tid)
        _STATE.thread_tasks[tid] = loop.create_task(_deliver_thread_worker(tid), name=f"wake_delivery.{tid}")

async def _scheduler_loop(*, poll_immediately: bool = True) -> None:
    assert _STATE.stop_event is not None and _STATE.wake_event is not None
    loop = asyncio.get_running_loop()
    wait_timeout: float | None = None if poll_immediately else float(MAX_POLL_SECONDS)
    while not _loop_stopping():
        if wait_timeout is not None:
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(_STATE.wake_event.wait(), timeout=wait_timeout)
            if _loop_stopping():
                break
        _STATE.wake_event.clear()
        wait_timeout = float(MAX_POLL_SECONDS)
        try:
            db = await resolve_database(_STATE.get_store)
            _record_db_path(db)
            async with db.read() as conn:
                rows = await wake_outbox.pending(conn)
            _spawn_thread_workers(loop, rows)
            wait_timeout = await _next_wake_timeout(db, busy=bool(_STATE.busy_threads))
        except asyncio.CancelledError:
            raise
        except Exception:
            if _loop_stopping():
                break
            logger.exception("wake_delivery scheduler pass failed")
