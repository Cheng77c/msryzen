"""Read-only ``GET /run-summary`` endpoints (L4 §10.2)."""
from __future__ import annotations

import asyncio
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse

from topdown_agent.api import thread_messages as tm
from topdown_agent.api.deps import get_job_store
from topdown_agent.api.idents import check_ident_or_400, reject_bad_path_idents
from topdown_agent.common.timeutil import isoformat_z
from topdown_agent.repos import agent_segments

router = APIRouter(dependencies=[Depends(reject_bad_path_idents)])

DEFAULT_THREAD_LIMIT = 20
DEFAULT_SINCE_LIMIT = 500
MAX_LIMIT = 500

_EXIT_CAUSE: dict[str, str] = {
    "reply_done": "model",
    "waiting_background": "model",
    "stopped": "user",
}
_ERROR_CODE_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")
_SAFE_TYPE_RE = re.compile(r"^[A-Za-z0-9_.:-]+$")
_TIMING_TOLERANCE_S = 0.0005


@dataclass(frozen=True, slots=True)
class _SegmentWindow:
    run_id: str
    start_ts: float
    end_ts: float


def derive_cause(exit_value: str | None, exit_code: str | None) -> str:
    """Derive segment cause (``model``, ``platform``, or ``user``) from exit and exit_code."""
    if exit_value == "reply_done" and exit_code == "USER_HOOK_BLOCKED":
        return "platform"
    return _EXIT_CAUSE.get(exit_value or "", "platform")


def _json_list(raw: Any) -> list[Any]:
    if isinstance(raw, list):
        return raw
    if isinstance(raw, str) and raw:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return parsed
    return []


def _json_dict(raw: Any) -> dict[str, Any]:
    if isinstance(raw, Mapping):
        return dict(raw)
    if isinstance(raw, str) and raw:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    return {}


def _json_envelope(content: Any) -> Mapping[str, Any] | None:
    if isinstance(content, Mapping):
        return content
    if not isinstance(content, str) or not content.lstrip().startswith("{"):
        return None
    try:
        parsed = json.loads(content)
    except ValueError:
        return None
    return parsed if isinstance(parsed, Mapping) else None


def serialize_segment(row: Mapping[str, Any] | Any) -> dict[str, Any]:
    """Serialize one ``agent_segment`` row into the ``SegmentSummary`` response shape."""
    return {
        "run_id": row["run_id"],
        "request_id": row["request_id"],
        "seq": row["seq"],
        "kind": row["segment_kind"],
        "mode": row["segment_mode"],
        "started_at": row["started_at"],
        "ended_at": row["ended_at"],
        "exit": row["exit"],
        "exit_code": row["exit_code"],
        "cause": derive_cause(row["exit"], row["exit_code"]),
        "request_model": row["request_model"],
        "llm_calls": row["llm_calls"],
        "tool_calls": row["tool_calls"],
        "tool_errors": row["tool_errors"],
        "tokens": {
            "input": row["input_tokens"],
            "output": row["output_tokens"],
            "cache_read": row["cache_read_tokens"],
            "cache_write": row["cache_write_tokens"],
        },
        "cache_supported": row["cache_supported"],
        "error_kinds": _json_dict(row["error_kinds_json"]),
        "waiting_run_ids": _json_list(row["waiting_run_ids_json"]),
        "submitted_run_ids": _json_list(row["submitted_run_ids_json"]),
        "subagent_task_ids": _json_list(row["subagent_task_ids_json"]),
    }


def _serialize_request(row: Mapping[str, Any] | Any, segments: Sequence[Any]) -> dict[str, Any]:
    return {
        "request_id": row["request_id"],
        "thread_id": row["thread_id"],
        "state": row["state"],
        "opened_by": row["opened_by"],
        "created_at": row["created_at"],
        "ended_at": row["ended_at"],
        "segments": [serialize_segment(seg) for seg in segments],
    }


def _parse_iso_ts(value: object) -> float | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None or dt.utcoffset() is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.timestamp()


def _normalize_since(raw: str) -> str:
    if not raw:
        raise HTTPException(400, "since must be a valid ISO timestamp")
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None or dt.utcoffset() is None:
            dt = dt.replace(tzinfo=UTC)
        return isoformat_z(dt)
    except (ValueError, OverflowError) as exc:
        raise HTTPException(400, "since must be a valid ISO timestamp") from exc


def _finite_number(value: object) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


def _timing_info(message: Mapping[str, Any]) -> tuple[float | None, int | None]:
    meta = message.get("response_metadata")
    timing = meta.get("timing") if isinstance(meta, Mapping) else None
    if not isinstance(timing, Mapping):
        return None, None
    raw_start = timing.get("started_at")
    started_ts = _finite_number(raw_start)
    if started_ts is None and isinstance(raw_start, str):
        started_ts = _parse_iso_ts(raw_start)
    dur_s = _finite_number(timing.get("duration_s"))
    if dur_s is not None and dur_s >= 0:
        return started_ts, max(0, round(dur_s * 1000))
    ended_ts = _finite_number(timing.get("ended_at"))
    if started_ts is not None and ended_ts is not None and ended_ts >= started_ts:
        return started_ts, max(0, round((ended_ts - started_ts) * 1000))
    return started_ts, None


def _format_ts(ts: float | None) -> str | None:
    return isoformat_z(datetime.fromtimestamp(ts, tz=UTC)) if ts is not None else None


def _segment_windows(rows: Sequence[Any]) -> list[_SegmentWindow]:
    windows: list[_SegmentWindow] = []
    for row in rows:
        start_ts = _parse_iso_ts(row["started_at"])
        end_ts = _parse_iso_ts(row["ended_at"])
        if start_ts is not None and end_ts is not None:
            windows.append(_SegmentWindow(str(row["run_id"]), start_ts, end_ts))
    windows.sort(key=lambda w: (w.start_ts, w.end_ts, w.run_id))
    return windows


def _owner_run_id(ts: float, windows: Sequence[_SegmentWindow]) -> str | None:
    exact = [w for w in windows if w.start_ts <= ts <= w.end_ts]
    if len(exact) == 1:
        return exact[0].run_id
    if len(exact) > 1:
        strict = [w for w in exact if ts < w.end_ts]
        return (strict[-1] if strict else exact[-1]).run_id
    rounded = [w for w in windows if (w.start_ts - _TIMING_TOLERANCE_S) <= ts <= (w.end_ts + _TIMING_TOLERANCE_S)]
    if not rounded:
        return None
    return min(rounded, key=lambda w: max(0.0, w.start_ts - ts, ts - w.end_ts)).run_id


def _first_str(*values: object) -> str | None:
    for value in values:
        if isinstance(value, str) and value:
            return value
    return None


def _model_error_status(meta: Mapping[str, Any]) -> tuple[str, str | None]:
    failure = meta.get("llm_failure")
    err = meta.get("llm_error")
    if not failure and not err:
        return "ok", None
    if isinstance(failure, Mapping):
        kind = failure.get("kind")
        if isinstance(kind, str) and _SAFE_TYPE_RE.fullmatch(kind):
            return "error", f"LLM_{kind.upper()}"
    if isinstance(err, str) and _SAFE_TYPE_RE.fullmatch(err):
        return "error", err
    return "error", "LLM_ERROR"


def _model_child(
    message: Mapping[str, Any],
    target_row: Mapping[str, Any] | Any,
    started_ts: float,
    duration_ms: int | None,
) -> dict[str, Any]:
    raw_meta = message.get("response_metadata")
    meta = raw_meta if isinstance(raw_meta, Mapping) else {}
    name = _first_str(
        meta.get("topdown_response_model"),
        meta.get("model_name"),
        meta.get("model"),
        target_row["request_model"],
        meta.get("model_id"),
    )
    status, error_type = _model_error_status(meta)
    return {
        "kind": "model_call",
        "name": name,
        "started_at": _format_ts(started_ts),
        "duration_ms": duration_ms,
        "status": status,
        "error_type": error_type,
    }


def _tool_child(
    message: Mapping[str, Any],
    paired_name: str | None,
    started_ts: float | None,
    duration_ms: int | None,
) -> dict[str, Any]:
    body = _json_envelope(message.get("content"))
    failed = message.get("status") == "error" or (
        isinstance(body, Mapping) and body.get("ok") is False and body.get("status") != "NEEDS_DECISION"
    )
    error_type: str | None = None
    if failed:
        code = body.get("error_code") if isinstance(body, Mapping) else None
        error_type = code if isinstance(code, str) and _ERROR_CODE_RE.fullmatch(code) else "TOOL_ERROR"
    return {
        "kind": "tool_call",
        "name": _first_str(message.get("name"), paired_name),
        "started_at": _format_ts(started_ts),
        "duration_ms": duration_ms,
        "status": "error" if failed else "ok",
        "error_type": error_type,
    }


def _register_ai_calls(
    message: Mapping[str, Any], owner: str | None, call_meta: dict[str, tuple[str | None, str | None]],
) -> None:
    for tc in message.get("tool_calls") or ():
        if isinstance(tc, Mapping):
            tc_id = tc.get("id")
            if isinstance(tc_id, str) and tc_id:
                tc_name = tc.get("name") if isinstance(tc.get("name"), str) else None
                call_meta[tc_id] = (tc_name, owner)


def _derive_children(
    target_row: Mapping[str, Any] | Any,
    thread_segments: Sequence[Any],
    messages: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    windows = _segment_windows(thread_segments)
    target_run_id = str(target_row["run_id"])
    call_meta: dict[str, tuple[str | None, str | None]] = {}
    children: list[dict[str, Any]] = []
    for msg in messages:
        kind = msg.get("type")
        if kind == "ai":
            started_ts, duration_ms = _timing_info(msg)
            if started_ts is None:
                continue
            owner = _owner_run_id(started_ts, windows)
            _register_ai_calls(msg, owner, call_meta)
            if owner == target_run_id:
                children.append(_model_child(msg, target_row, started_ts, duration_ms))
        elif kind == "tool":
            tc_id = msg.get("tool_call_id")
            paired_name, ai_owner = call_meta.get(tc_id, (None, None)) if isinstance(tc_id, str) else (None, None)
            started_ts, duration_ms = _timing_info(msg)
            owner = _owner_run_id(started_ts, windows) if started_ts is not None else ai_owner
            if owner == target_run_id:
                children.append(_tool_child(msg, paired_name, started_ts, duration_ms))
    return children


def _validated_limit(raw: int | None, default: int) -> int:
    value = default if raw is None else raw
    if value < 1 or value > MAX_LIMIT:
        raise HTTPException(400, f"limit must be 1..{MAX_LIMIT}")
    return value


async def _read_since_summary(since: str, limit: int | None, thread_id: str | None) -> JSONResponse:
    cutoff = _normalize_since(since)
    effective_limit = _validated_limit(limit, DEFAULT_SINCE_LIMIT)
    store = get_job_store()
    await store.initialize()
    async with store.database.read() as conn:
        page = await agent_segments.list_since(conn, cutoff, limit=effective_limit, thread_id=thread_id)
    grouped: dict[str, list[Any]] = {}
    for seg in page.segments:
        grouped.setdefault(str(seg["request_id"]), []).append(seg)
    requests = [
        _serialize_request(page.requests_by_id[req_id], segs)
        for req_id, segs in grouped.items()
        if req_id in page.requests_by_id
    ]
    return JSONResponse({"requests": requests, "next_before": None})


async def _read_thread_summary(thread_id: str, limit: int | None, before: str | None) -> JSONResponse:
    effective_limit = _validated_limit(limit, DEFAULT_THREAD_LIMIT)
    store = get_job_store()
    await store.initialize()
    async with store.database.read() as conn:
        try:
            page = await agent_segments.list_requests_for_thread(
                conn, thread_id, limit=effective_limit, before=before,
            )
        except LookupError as exc:
            raise HTTPException(400, "unknown cursor") from exc
    requests = [
        _serialize_request(req, page.segments_by_request.get(str(req["request_id"]), ()))
        for req in page.requests
    ]
    return JSONResponse({"requests": requests, "next_before": page.next_before})


@router.get("/run-summary")
async def get_run_summary(
    thread_id: str | None = None,
    since: str | None = None,
    before: str | None = None,
    limit: int | None = None,
) -> JSONResponse:
    """Return read-only run summaries for one thread or across threads since a UTC timestamp.

    In ``thread_id`` mode, requests are returned newest-first (``created_at DESC, rowid DESC``)
    with backward ``before`` cursor pagination and segments ordered by ``seq``.
    In ``since`` mode, segments are ordered ascending by ``(ended_at, run_id)``, ``limit``
    counts segments, and ``next_before`` is ``null``; callers resume using the maximum
    ``ended_at`` across all segments on the page with inclusive ``>=`` and deduplicate by
    ``run_id``. More than ``limit`` segments sharing the same ``ended_at`` cannot advance
    past that timestamp (known limitation).
    """
    if thread_id is not None:
        check_ident_or_400(thread_id, "thread_id")
    if since is not None:
        if before is not None:
            raise HTTPException(400, "before cannot be used with since")
        return await _read_since_summary(since, limit, thread_id)
    if thread_id is None:
        raise HTTPException(400, "thread_id or since is required")
    return await _read_thread_summary(thread_id, limit, before)


@router.get("/run-summary/{run_id}")
async def get_run_summary_detail(run_id: str) -> JSONResponse:
    """Return one completed segment summary with model and tool child records derived from messages."""
    store = get_job_store()
    await store.initialize()
    async with store.database.read() as conn:
        row = await agent_segments.get(conn, run_id)
        if row is None:
            raise HTTPException(404, "Segment not found")
        thread_segments = await agent_segments.for_thread(conn, str(row["thread_id"]))
    messages: list[dict[str, Any]] = []
    if await asyncio.to_thread(tm._checkpoints_db().exists):
        _, messages = await tm.thread_messages_with_tip(str(row["thread_id"]))
    payload = serialize_segment(row)
    payload["children"] = _derive_children(row, thread_segments, messages)
    return JSONResponse(payload)
