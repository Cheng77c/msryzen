"""A thread's goal API routes: GET whitelist view, PUT create/raise, PATCH pause/resume, POST /end, DELETE."""
from __future__ import annotations

import asyncio
import contextlib
import logging
import sqlite3
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from topdown_agent.agent import goal as goal_mode
from topdown_agent.agent import (
    goal_ledger,
    goal_state,
    goal_store,
    request_state,
    run_wake,
    thread_stop,
    wake_delivery,
)
from topdown_agent.api import deps
from topdown_agent.api.idents import reject_bad_path_idents
from topdown_agent.common.timeutil import isoformat_z
from topdown_agent.repos import agent_requests
from topdown_agent.runtime import thread_events

logger = logging.getLogger(__name__)


def _live_adapter():
    from topdown_agent.api.dag import _get_adapter

    return _get_adapter()


goal_mode.set_adapter_provider(_live_adapter)

router = APIRouter(dependencies=[Depends(reject_bad_path_idents)])

_USER_STATUSES = ("paused", goal_mode.ACTIVE)
_ORIG_WAKE_CLIENT = run_wake._client


def _load_api_extras(goal_id: str) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any] | None]:
    view = goal_ledger.load_ledger_view(goal_id)
    meta = {
        "state": view["state"],
        "confirmed_by_user": view["confirmed_by_user"],
        "pending_changes": view["pending_changes"],
    }
    return meta, view["items"], goal_ledger.load_last_verification(goal_id)


def _serialize_goal(goal: dict | None) -> dict | None:
    if goal is None:
        return None
    gid = goal.get("goal_id")
    meta, items, last_verification = (
        _load_api_extras(str(gid)) if gid
        else ({"state": "draft", "confirmed_by_user": False, "pending_changes": []}, [], None)
    )
    wait_kind = goal.get("wait_kind")
    return {
        "objective": goal.get("objective"),
        "status": goal.get("status"),
        "cause": goal.get("cause"),
        "wait": {"kind": wait_kind, "params": goal.get("wait_params")} if wait_kind else None,
        "created_at": goal.get("created_at"),
        "updated_at": goal.get("updated_at"),
        "turns": int(goal.get("turns") or 0),
        "active_seconds": goal_mode.active_duration_seconds(goal),
        "tokens": int(goal.get("tokens") or 0),
        "tokens_total_incl_cache": int(goal.get("tokens_total_incl_cache") or 0),
        "budget": goal.get("budget"),
        "ledger": {"items": items, **meta},
        "last_verification": last_verification,
        "auto_approvals": int(goal.get("auto_approvals") or 0),
        "declines": int(goal.get("declines") or 0),
        "agent_note": goal.get("agent_note"),
        "usage_final": goal.get("usage_final"),
    }


def _view(goal: dict | None) -> dict:
    return {"goal": _serialize_goal(goal), "available": goal_mode.available()}


async def _body(request: Request) -> dict | None:
    try:
        body = await request.json()
    except ValueError:
        return None
    return body if isinstance(body, dict) else None


async def _stop_in_flight_segment(thread_id: str) -> None:
    req_changed = False
    try:
        database = await thread_stop._request_database(thread_id)
        async with database.write() as tx:
            req = await agent_requests.latest(tx, thread_id)
            if req is not None and req["state"] in request_state.STOPPABLE_STATES:
                stop_ev = request_state.UserStop(isoformat_z(), exit_code=request_state.ExitCode.GOAL_END)
                await agent_requests.transition(tx, req["request_id"], stop_ev, expect_rev=req["rev"])
                req_changed = True
    except (sqlite3.Error, RuntimeError, OSError, ValueError):
        logger.debug("goal/end: request stop failed for %s", thread_id, exc_info=True)
    if req_changed:
        thread_events.publish(thread_id, "request")
    thread_stop.cancel_active(thread_id, exit_code=request_state.ExitCode.GOAL_END)


async def _cancel_lg_runs(thread_id: str) -> None:
    if not (goal_mode.available() or run_wake._client is not _ORIG_WAKE_CLIENT):
        return
    try:
        client = run_wake._client()
        runs = await client.runs.list(thread_id, limit=50)
        active = ("pending", "running", "busy", "queued")
        rids = [str(r.get("run_id") or "") for r in runs if r.get("run_id") and r.get("status") in active]
        for rid in rids:
            with contextlib.suppress(Exception), thread_stop.internal_cancel(thread_id, rid):
                await client.runs.cancel(thread_id, rid)
    except (OSError, RuntimeError, ValueError, LookupError):
        logger.debug("goal/end: could not cancel LangGraph runs for %s", thread_id, exc_info=True)


async def _cancel_thread_jobs(thread_id: str) -> None:
    try:
        jm = deps.get_job_manager()
    except RuntimeError:
        jm = None
    if jm is not None:
        database = await thread_stop._request_database(thread_id)
        async with database.read() as conn:
            latest = await agent_requests.latest(conn, thread_id)
            async with conn.execute(
                "SELECT DISTINCT request_id FROM runs WHERE thread_id = ? AND request_id IS NOT NULL "
                "AND state IN ('QUEUED', 'RUNNING', 'NEEDS_DECISION', 'INTERRUPTED') ORDER BY request_id",
                (thread_id,),
            ) as cur:
                req_ids = [str(row[0]) for row in await cur.fetchall()]
        if latest is not None and str(latest["request_id"]) not in req_ids:
            req_ids.append(str(latest["request_id"]))
        for req_id in req_ids:
            await jm.cancel_request_jobs(req_id, actor="goal_end")
    with contextlib.suppress(Exception):
        sm = await deps.get_sweep_manager()
        for sw in await sm.list_runs(state_filter="RUNNING", limit=50, thread_id=thread_id):
            await sm.pause(sw["run_id"])


@router.get("/threads/{thread_id}/goal")
async def get_goal(thread_id: str) -> JSONResponse:
    try:
        goal = await asyncio.to_thread(goal_mode.load_latest, thread_id)
    except goal_mode.GoalError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    return JSONResponse(_view(goal))


def _parse_create_kwargs(body: dict) -> dict:
    kwargs: dict = {}
    for key, cast in (("max_turns", int), ("max_hours", float), ("max_turn_calls", int), ("max_tokens", int)):
        if body.get(key) is None:
            continue
        try:
            value = cast(body[key])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{key} must be a number") from exc
        if value <= 0:
            raise ValueError(f"{key} must be positive")
        kwargs[key] = value
    return kwargs


@router.put("/threads/{thread_id}/goal")
async def create_goal(thread_id: str, request: Request) -> JSONResponse:
    body = await _body(request)
    if body is None or not isinstance(body.get("objective"), str):
        return JSONResponse({"error": "body must be {\"objective\": str}"}, status_code=400)
    try:
        kwargs = _parse_create_kwargs(body)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    config = {"configurable": {"ui_lang": body["ui_lang"]}} if body.get("ui_lang") else None
    try:
        goal = await asyncio.to_thread(
            goal_mode.create, thread_id, body["objective"], config=config, **kwargs,
        )
    except goal_mode.GoalError as exc:
        return JSONResponse({"error": str(exc)}, status_code=409)
    wake_delivery.kick(thread_id)
    return JSONResponse(_view(goal), status_code=201)


def _patch_error_response(exc: goal_mode.GoalError) -> JSONResponse:
    msg = str(exc)
    if isinstance(exc, goal_state.GoalValidationError) or "bad thread" in msg:
        return JSONResponse({"error": msg}, status_code=400)
    if "no goal" in msg:
        return JSONResponse({"error": msg}, status_code=404)
    return JSONResponse({"error": f"{msg}; set a new goal instead"}, status_code=409)


@router.patch("/threads/{thread_id}/goal")
async def update_goal(thread_id: str, request: Request) -> JSONResponse:
    body = await _body(request)
    parsed, err = goal_ledger.validate_patch_body(body)
    if err is not None:
        return JSONResponse({"error": err}, status_code=400)
    assert parsed is not None
    try:
        goal = await asyncio.to_thread(goal_ledger.apply_api_patch_sync, thread_id, parsed)
    except goal_mode.GoalError as exc:
        return _patch_error_response(exc)
    if goal.get("status") == goal_mode.ACTIVE:
        wake_delivery.kick(thread_id)
    return JSONResponse(_view(goal))


async def end_goal_route(thread_id: str, request: Request) -> JSONResponse:
    body = await _body(request)
    if body is None or not isinstance(body.get("cancel_runs"), bool):
        return JSONResponse({"error": "body must be {\"cancel_runs\": bool}"}, status_code=400)
    cancel_runs: bool = body["cancel_runs"]
    try:
        ended = await asyncio.to_thread(goal_store.end_goal, thread_id)
    except goal_mode.GoalError as exc:
        msg = str(exc)
        status_code = 400 if "bad thread" in msg else 404 if "no goal" in msg else 409
        return JSONResponse({"error": msg}, status_code=status_code)
    await goal_mode.suspend(thread_id)
    await _stop_in_flight_segment(thread_id)
    await _cancel_lg_runs(thread_id)
    if cancel_runs:
        await _cancel_thread_jobs(thread_id)
    return JSONResponse(_view(ended))


router.add_api_route("/threads/{thread_id}/goal/end", end_goal_route, methods=["POST"])


@router.delete("/threads/{thread_id}/goal")
async def delete_goal(thread_id: str) -> JSONResponse:
    try:
        await asyncio.to_thread(goal_store.delete_terminal, thread_id)
    except goal_mode.GoalError as exc:
        msg = str(exc)
        return JSONResponse({"error": msg}, status_code=400 if "bad thread" in msg else 409)
    return JSONResponse(_view(None))
