"""GET /thread-activity — what is running in which conversation, for the sidebar.

One read-only call aggregates three sources for every thread at once:

* LangGraph's thread ``status`` (``busy`` = an agent run is under way,
  ``interrupted`` = waiting for an approval, ``error`` = the last run failed);
* the job store's tool runs (workflow steps), which keep going after the
  conversation is closed;
* AutoSearch runs, detached processes that outlive even the backend's restart.

Each thread's entry carries only what is not default::

    {"status": "busy", "jobs": 2, "autosearch": 1,
     "done_at": "<ISO, when its latest run of any kind ended>",
     "jobs_last": "FAILED", "autosearch_last": "COMPLETED"}

``?since=<ISO>`` makes it a delta: idle threads appear only if something of
theirs ended after ``since``; threads with anything running or waiting always
appear. The response's ``now`` is the next call's ``since``. ``?graph_id=``
limits it to one graph's threads, like the sidebar's list.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from topdown_agent.agent import request_state
from topdown_agent.api.deps import get_job_store, get_sweep_manager
from topdown_agent.api.idents import check_ident_or_400
from topdown_agent.repos import agent_requests, agent_segments, goals, wake_outbox
from topdown_agent.runtime import run_table, thread_events

router = APIRouter()

_PAGE = 1000


def _iso(value: Any) -> str | None:
    """Any of the stores' timestamp spellings → one UTC ISO form that sorts as text."""
    if not value:
        return None
    try:
        d = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    if d.tzinfo is None:
        d = d.replace(tzinfo=timezone.utc)
    return d.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


async def _search(request: Request, body: dict) -> tuple[list[dict], str | None]:
    """LangGraph's own thread search, called in-process (see threads._langgraph_thread)."""
    from langgraph_api.api.threads import search_threads
    from langgraph_api.route import ApiRequest

    raw = json.dumps(body).encode()
    sent = False

    async def receive():
        nonlocal sent
        if sent:
            return {"type": "http.disconnect"}
        sent = True
        return {"type": "http.request", "body": raw, "more_body": False}

    scope = {**request.scope, "method": "POST"}
    response = await search_threads(ApiRequest(scope, receive))
    rows = json.loads(bytes(response.body))
    return (rows if isinstance(rows, list) else []), response.headers.get("x-pagination-next")


async def _langgraph_threads(request: Request, graph_id: str) -> dict[str, dict]:
    """thread_id → {status, updated_at} for every thread (of ``graph_id``)."""
    metadata: dict[str, str] = {}
    if graph_id:
        is_uuid = len(graph_id) == 36 and graph_id.count("-") == 4
        metadata = {"assistant_id" if is_uuid else "graph_id": graph_id}
    out: dict[str, dict] = {}
    offset = 0
    while True:
        try:
            rows, nxt = await _search(request, {
                "metadata": metadata, "select": ["thread_id", "status", "updated_at", "interrupts"],
                "limit": _PAGE, "offset": offset,
            })
        except (ImportError, KeyError, RuntimeError):
            if "langgraph_api.server" not in sys.modules:
                return out
            raise
        for r in rows:
            out[str(r.get("thread_id"))] = r
        if not nxt or not rows:
            return out
        offset = int(nxt)


async def _langgraph_thread_runs(request: Request, thread_id: str) -> list[dict[str, Any]]:
    """Recent LangGraph runs for ``thread_id``, called in-process."""
    async def receive() -> dict[str, Any]:
        return {"type": "http.request", "body": b"", "more_body": False}

    scope = {
        **request.scope,
        "method": "GET",
        "path": f"/threads/{thread_id}/runs",
        "path_params": {"thread_id": thread_id},
        "query_string": b"limit=10",
    }
    try:
        from langgraph_api.api.runs import list_runs
        from langgraph_api.route import ApiRequest

        response = await list_runs(ApiRequest(scope, receive))
    except HTTPException:
        return []
    except (ImportError, KeyError, RuntimeError):
        if "langgraph_api.server" not in sys.modules:
            return []
        raise
    rows = json.loads(bytes(response.body))
    return rows if isinstance(rows, list) else []


def _focus_run_status(runs: list[dict[str, Any]]) -> str | None:
    """Return 'running' when any run is active, 'pending' when queued only, else None."""
    statuses = {r.get("status") for r in runs}
    if "running" in statuses:
        return "running"
    if "pending" in statuses:
        return "pending"
    return None


_ACTIVE_STATE_MAP: dict[str, str] = {
    request_state.RequestState.WORKING.value: "running",
    request_state.RequestState.WAITING_APPROVAL.value: "waiting_approval",
    request_state.RequestState.WAITING_BACKGROUND.value: "waiting_background",
}


def map_request_state(raw_state: str | Enum | None) -> str:
    """Map an L1 agent_request state into the compact frontend ThreadState."""
    if raw_state is None:
        return "ended"
    key = raw_state.value if isinstance(raw_state, Enum) else str(raw_state)
    return _ACTIVE_STATE_MAP.get(key, "ended")


def derive_segment_cause(
    exit_value: str | Enum | None, exit_code: str | Enum | None = None,
) -> str | None:
    """Map an L1 segment outcome (exit, exit_code) to 'user' | 'model' | 'platform'."""
    if exit_value is None:
        return None
    exit_key = exit_value.value if isinstance(exit_value, Enum) else str(exit_value)
    code_key = exit_code.value if isinstance(exit_code, Enum) else (
        None if exit_code is None else str(exit_code)
    )
    if exit_key == request_state.SegmentExit.STOPPED.value:
        return "user"
    if exit_key == request_state.SegmentExit.WAITING_BACKGROUND.value:
        return "model"
    if exit_key == request_state.SegmentExit.REPLY_DONE.value:
        return "platform" if code_key == request_state.ExitCode.USER_HOOK_BLOCKED.value else "model"
    return "platform"


def _thread_status(t: dict[str, Any]) -> str:
    status = str(t.get("status") or "idle")
    # A SIGKILLed run is left "interrupted" with nothing pending: not awaiting approval.
    if status == "interrupted" and "interrupts" in t and not t["interrupts"]:
        return "idle"
    return status


def _thread_done_at(t: dict[str, Any], j: dict[str, Any], s: dict[str, Any], status: str) -> str | None:
    ends = [
        _iso(j.get("finished_at")),
        _iso(s.get("finished_at")),
        # A busy thread's updated_at is when its run started, not an end.
        _iso(t.get("updated_at")) if status != "busy" else None,
    ]
    return max((e for e in ends if e), default=None)


def _thread_summary(t: dict[str, Any], j: dict[str, Any], s: dict[str, Any], status: str) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for src_val, dst_key in (
        (_thread_done_at(t, j, s, status), "done_at"),
        (j.get("last_status"), "jobs_last"),
        (s.get("last_state"), "autosearch_last"),
    ):
        if src_val:
            summary[dst_key] = src_val
    return summary


def _compact_entry(
    t: dict[str, Any],
    j: dict[str, Any],
    s: dict[str, Any],
    req_state: str | None,
    *,
    wake_pending: bool,
) -> tuple[dict[str, Any], bool, str | None]:
    status = _thread_status(t)
    summary = _thread_summary(t, j, s, status)
    done_at = summary.get("done_at")
    entry: dict[str, Any] = {}
    if status != "idle":
        entry["status"] = status
    if j.get("running"):
        entry["jobs"] = j["running"]
    if s.get("running"):
        entry["autosearch"] = s["running"]
    entry.update(summary)
    mapped_state = map_request_state(req_state)
    if mapped_state != "ended":
        entry["state"] = mapped_state
    if wake_pending:
        entry["wake_pending"] = True
    active = (
        status in ("busy", "interrupted")
        or "jobs" in entry
        or "autosearch" in entry
        or "state" in entry
        or wake_pending
    )
    return entry, active, done_at


def build_activity(
    threads: dict[str, dict],
    jobs: dict[str, dict],
    sweeps: dict[str, dict],
    since: str | None,
    *,
    request_states: dict[str, str] | None = None,
    wake_pending_threads: set[str] | frozenset[str] | None = None,
) -> dict[str, dict]:
    """Merge the stores into compact per-thread entries (pure; tested)."""
    out: dict[str, dict] = {}
    for tid, t in threads.items():
        req_state = request_states.get(tid) if request_states is not None else None
        wake_pending = bool(wake_pending_threads and tid in wake_pending_threads)
        entry, active, done_at = _compact_entry(
            t, jobs.get(tid) or {}, sweeps.get(tid) or {}, req_state, wake_pending=wake_pending,
        )
        changed = bool(done_at) and (since is None or done_at > since)
        if active or changed:
            out[tid] = entry
    return out


def _focus_segment(latest_request: Any, segments: list[Any]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    if latest_request is not None and latest_request["current_run_id"]:
        active_run = {
            "run_id": latest_request["current_run_id"],
            "kind": latest_request["current_segment_kind"],
            "started_at": latest_request["current_segment_started_at"],
        }
        segment = {
            "seq": len(segments) + 1,
            "run_id": latest_request["current_run_id"],
            "kind": latest_request["current_segment_kind"],
            "started_at": latest_request["current_segment_started_at"],
            "ended_at": None,
            "exit": None,
            "exit_code": None,
            "cause": None,
        }
        return active_run, segment
    if not segments:
        return None, None
    last = segments[-1]
    segment = {
        "seq": len(segments),
        "run_id": last["run_id"],
        "kind": last["segment_kind"],
        "started_at": last["started_at"],
        "ended_at": last["ended_at"],
        "exit": last["exit"],
        "exit_code": last["exit_code"],
        "cause": derive_segment_cause(last["exit"], last["exit_code"]),
    }
    return None, segment


def _focus_attention(latest_request: Any) -> dict[str, Any] | None:
    if latest_request is None:
        return None
    raw = latest_request["attention_json"]
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        parsed = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(parsed, dict) or not parsed:
        return None
    if not isinstance(parsed.get("id"), str) or not parsed["id"]:
        return None
    if not isinstance(parsed.get("kind"), str) or not parsed["kind"]:
        return None
    return {k: v for k, v in parsed.items() if k != "prompted"}


async def _read_focus(conn: Any, thread_id: str, summary: dict[str, Any]) -> dict[str, Any]:
    latest_req = await agent_requests.latest(conn, thread_id)
    req_id = str(latest_req["request_id"]) if latest_req is not None else None
    segments = await agent_segments.for_request(conn, req_id) if req_id is not None else []
    wake_job_ids = await wake_outbox.undelivered_run_ids(conn, thread_id)
    wake_pending = await wake_outbox.has_undelivered(conn, thread_id)
    focus_jobs = await run_table.list_thread_jobs(conn, thread_id, request_id=req_id)
    goal_row = await goals.latest_for_thread(conn, thread_id)
    active_run, segment = _focus_segment(latest_req, segments)
    focus_goal = (
        {"status": str(goal_row["status"]), "version": str(goal_row["rev"])}
        if goal_row is not None
        else None
    )
    focus: dict[str, Any] = {
        "thread_id": thread_id,
        "state": map_request_state(latest_req["state"] if latest_req is not None else None),
        "request_id": req_id,
        "segment": segment,
        "active_run": active_run,
        "wake": {"pending": wake_pending, "job_ids": wake_job_ids},
        "jobs": focus_jobs,
        "goal": focus_goal,
        "attention": _focus_attention(latest_req),
    }
    focus.update(summary)
    return focus


async def _focus_summary(
    request: Request,
    thread_id: str,
    threads: dict[str, dict[str, Any]],
    jobs: dict[str, dict[str, Any]],
    sweeps: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    t_row = threads.get(thread_id) or {}
    t_status = _thread_status(t_row)
    summary = _thread_summary(
        t_row, jobs.get(thread_id) or {}, sweeps.get(thread_id) or {}, t_status,
    )
    if t_status == "busy":
        runs = await _langgraph_thread_runs(request, thread_id)
        if run_status := _focus_run_status(runs):
            summary["run_status"] = run_status
    return summary


@router.get("/thread-activity")
async def thread_activity(
    request: Request, graph_id: str = "", since: str = "", thread_id: str = "",
) -> JSONResponse:
    """Return compact per-thread activity and optional single-thread focus details."""
    if graph_id:
        check_ident_or_400(graph_id, "graph_id")
    if thread_id:
        check_ident_or_400(thread_id, "thread_id")
    version = thread_events.current_version()
    now = _iso(datetime.now(timezone.utc))
    threads = await _langgraph_threads(request, graph_id)
    store = get_job_store()
    await store.initialize()
    jobs = await store.thread_job_activity()
    sweeps = await (await get_sweep_manager()).thread_activity()
    focus_summary = (
        await _focus_summary(request, thread_id, threads, jobs, sweeps) if thread_id else None
    )
    async with store.database.read() as conn:
        req_states = await agent_requests.latest_states_by_thread(conn, list(threads))
        wake_threads = await wake_outbox.undelivered_threads(conn)
        focus = await _read_focus(conn, thread_id, focus_summary) if focus_summary is not None else None
    return JSONResponse({
        "version": version,
        "now": now,
        "threads": build_activity(
            threads,
            jobs,
            sweeps,
            _iso(since) if since else None,
            request_states=req_states,
            wake_pending_threads=wake_threads,
        ),
        "focus": focus,
    })
