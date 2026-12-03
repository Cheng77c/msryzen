"""GET /thread-events (SSE push) and GET /activity-version (live change counter)."""
from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import AsyncIterator

from fastapi import APIRouter
from fastapi.responses import JSONResponse, Response, StreamingResponse

from topdown_agent.api.idents import check_ident_or_400
from topdown_agent.common.timeutil import isoformat_z
from topdown_agent.runtime import thread_events as runtime_events

router = APIRouter()

HEARTBEAT_INTERVAL_SECONDS = 15.0


def _format_event(event: runtime_events.Event) -> str:
    payload: dict[str, object] = {
        "version": event.version,
        "thread_id": event.thread_id,
        "topic": event.topic,
    }
    if event.gap:
        payload["gap"] = True
    return f"data: {json.dumps(payload)}\n\n"


async def _event_stream(sub: AsyncIterator[runtime_events.Event]) -> AsyncIterator[str]:
    pending: asyncio.Task[runtime_events.Event] | None = None
    try:
        yield f"data: {json.dumps({'version': runtime_events.current_version()})}\n\n"
        while True:
            if pending is None:
                pending = asyncio.create_task(anext(sub))
            done, _ = await asyncio.wait({pending}, timeout=HEARTBEAT_INTERVAL_SECONDS)
            if not done:
                yield "event: heartbeat\ndata: {}\n\n"
                continue
            try:
                event = pending.result()
            except StopAsyncIteration:
                pending = None
                break
            pending = None
            yield _format_event(event)
    finally:
        if pending is not None:
            if not pending.done():
                pending.cancel()
            with contextlib.suppress(BaseException):
                await pending
        await sub.aclose()


@router.get(
    "/thread-events",
    responses={200: {"content": {"text/event-stream": {"schema": {"type": "string"}}}}},
)
async def thread_events_stream(graph_id: str = "") -> Response:
    """Stream lightweight invalidation notices when any thread's activity changes.

    Validates ``graph_id`` syntax when provided; does not filter events by ``graph_id``
    because the in-process event bus (D-371) broadcasts process-wide thread activity notices.
    """
    if graph_id:
        check_ident_or_400(graph_id, "graph_id")
    try:
        sub = runtime_events.subscribe()
    except runtime_events.SubscriberLimitError:
        return JSONResponse(
            {"detail": "Too many active thread event subscribers"},
            status_code=503,
            headers={"Retry-After": "5"},
        )
    return StreamingResponse(
        _event_stream(sub),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/activity-version")
async def activity_version() -> JSONResponse:
    """Return the in-process activity change counter without touching SQLite."""
    return JSONResponse({
        "version": runtime_events.current_version(),
        "now": isoformat_z(),
    })
