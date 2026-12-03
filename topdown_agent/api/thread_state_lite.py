"""``GET /thread-state-lite`` — a thread's recent states, with the messages cut
to the tail (design ``long-thread-loading.md`` §4.2-A, tier 1: loopback proxy).

    GET /thread-state-lite?thread_id=<tid>&tail=40&states=3
      → 200 [ThreadState, ...newest first]   same shape as POST /threads/{id}/history
      → 501 {"error": "unsupported"}          (no checkpoints.db — Standalone)

The browser used to open a thread by fetching one full state plus three full
history snapshots (≈4 copies of every message). `useStream({thread})` lets the
UI hand the SDK this instead. Each state keeps everything the SDK reads
(``checkpoint``, ``parent_checkpoint``, ``next``, ``tasks``, ``interrupts``,
``metadata`` and every other channel — dropping ``tasks`` would stop the
approval card from showing) and only changes ``values.messages``:

* only the last ``tail`` messages stay; the start is moved back past any tool
  message so the window never opens on an orphaned tool result;
* ``AIMessage.additional_kwargs.tool_calls`` is removed when the parsed
  ``tool_calls`` is non-empty: it is the raw streamed fragments (≈75% of the
  bytes), the model never gets it back (chat models prefer parsed
  ``tool_calls``) and the UI never reads it.

The upstream state comes from langgraph-api itself over loopback, so ``tasks``
and ``interrupts`` need no re-derivation. Results are cached per
``(thread_id, tip checkpoint, tail, states)``: the tip changes with every
checkpoint written, so a stale entry is unreachable by construction.
"""
from __future__ import annotations

import time
from collections import OrderedDict

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

from topdown_agent.api import thread_messages as tm

router = APIRouter()

DEFAULT_TAIL = 40
MAX_TAIL = 400
DEFAULT_STATES = 3
MAX_STATES = 10

_CACHE_SIZE = 16
_cache: OrderedDict[tuple[str, str, int, int], list[dict]] = OrderedDict()

#: Credentials the loopback call must carry for it to pass the same gates
#: (desktop token, API key) as the request that triggered it.
_FORWARDED_HEADERS = ("x-topdown-token", "authorization", "x-api-key", "cookie")


def slim_messages(messages: list, tail: int) -> list:
    """The last ``tail`` messages (start moved back to a non-tool message),
    each AI message stripped of the raw streamed ``additional_kwargs.tool_calls``."""
    start = max(0, len(messages) - tail)
    while start > 0 and isinstance(messages[start], dict) and messages[start].get("type") == "tool":
        start -= 1
    return [_strip(m) for m in messages[start:]]


def _strip(message):
    if not isinstance(message, dict):
        return message
    stripped = tm.strip_platform_content(message)
    if stripped.get("type") != "ai":
        return stripped
    extra = stripped.get("additional_kwargs")
    if not stripped.get("tool_calls") or not isinstance(extra, dict) or "tool_calls" not in extra:
        return stripped
    return {**stripped, "additional_kwargs": {k: v for k, v in extra.items() if k != "tool_calls"}}


def slim_states(states: list[dict], tail: int) -> list[dict]:
    out = []
    for state in states:
        values = state.get("values")
        if isinstance(values, dict) and isinstance(values.get("messages"), list):
            state = {**state, "values": {**values, "messages": slim_messages(values["messages"], tail)}}
        out.append(state)
    return out


async def _fetch_history(request: Request, thread_id: str, states: int) -> list[dict]:
    """``POST /threads/{id}/history`` on this very server."""
    port = (request.scope.get("server") or (None, None))[1]
    base = f"http://127.0.0.1:{port}" if port else str(request.base_url).rstrip("/")
    headers = {k: v for k, v in request.headers.items() if k.lower() in _FORWARDED_HEADERS}
    async with httpx.AsyncClient(base_url=base, timeout=120) as client:
        r = await client.post(
            f"/threads/{thread_id}/history", json={"limit": states}, headers=headers,
        )
    if r.status_code == 404:
        return []
    r.raise_for_status()
    return r.json()


@router.get("/thread-state-lite")
async def get_thread_state_lite(
    request: Request, thread_id: str, tail: int = DEFAULT_TAIL, states: int = DEFAULT_STATES,
) -> JSONResponse:
    if tail < 1 or tail > MAX_TAIL:
        raise HTTPException(400, f"tail must be 1..{MAX_TAIL}")
    if states < 1 or states > MAX_STATES:
        raise HTTPException(400, f"states must be 1..{MAX_STATES}")
    if not tm._checkpoints_db().exists():
        return JSONResponse({"error": "unsupported"}, status_code=501)

    t0 = time.perf_counter()
    tip = await tm.thread_tip(thread_id)
    key = (thread_id, tip, tail, states)
    body = _cache.get(key) if tip else None
    cache = "hit" if body is not None else "miss"
    if body is None:
        try:
            body = slim_states(await _fetch_history(request, thread_id, states), tail)
        except httpx.HTTPError as exc:
            raise HTTPException(502, f"history fetch failed: {exc}") from exc
        if tip:
            _cache[key] = body
            while len(_cache) > _CACHE_SIZE:
                _cache.popitem(last=False)
    if tip:
        _cache.move_to_end(key)
    response = JSONResponse(body)
    response.headers["Server-Timing"] = (
        f"total;dur={(time.perf_counter() - t0) * 1000:.0f}, " f'cache;desc="{cache}"'
    )
    return response
