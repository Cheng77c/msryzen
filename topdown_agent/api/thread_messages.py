"""``GET /thread-messages`` — paged conversation history (design §7).

The chat window used to be handed the whole conversation on every open: the
SDK fetches one full state plus three full history snapshots, i.e. about four
copies of every message a thread ever had (§7.4). This endpoint gives the
browser a way to ask for **one page of older messages** instead.

    GET /thread-messages?thread_id=<tid>&limit=40[&before=<message id>]
      → 200 {"messages": [...oldest→newest...], "next_before": str | null,
             "has_more": bool, "total": int}
      → 501 {"error": "unsupported"}   (no checkpoints.db — Standalone)

Three things worth knowing before touching this file:

* **The source is the checkpointer's own SQLite file**, opened read-only on a
  connection of our own so the live checkpointer's connection is left alone.
  There is no separate event log: ``writes`` already is one (§7.1).
* **Raw ``writes`` rows are not messages.** A real thread replays 307 writes
  into 204 messages — approval loops rewrite the same id two or three times
  (§7.2). So the whole thread is replayed through the *same* reducer the graph
  uses (``DeltaChannel.replay_writes``, exactly what ``get_state`` does) and
  the page is cut out of the result. Never page the ``writes`` rows directly.
* **Cursors are message ids**, not offsets: after dedup only an id identifies
  a position, and ``writes`` keeps growing under the reader.
"""
from __future__ import annotations

import logging
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import aiosqlite
from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
from langgraph._internal._typing import MISSING
from langgraph.channels.delta import DeltaChannel
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from topdown_agent.db.bootstrap import sqlite_uri_path

logger = logging.getLogger(__name__)

router = APIRouter()

DEFAULT_LIMIT = 50
MAX_LIMIT = 200

#: Replay cost is paid once per thread tip; a `loadMore` burst then costs one
#: indexed row lookup. Keyed by (thread_id, tip checkpoint id), so a new
#: checkpoint invalidates the entry by construction.
_CACHE_SIZE = 8
_cache: OrderedDict[tuple[str, str], list[dict]] = OrderedDict()


def _checkpoints_db() -> Path:
    from topdown_agent.agent.checkpointer import _checkpoints_db_path

    return Path(_checkpoints_db_path())


async def _tip_checkpoint_id(conn: aiosqlite.Connection, thread_id: str) -> str | None:
    """Newest checkpoint of the thread. ``checkpoint_id`` is a uuid6, so
    lexicographic order is time order."""
    async with conn.execute(
        "SELECT checkpoint_id FROM checkpoints "
        "WHERE thread_id = ? AND checkpoint_ns = '' "
        "ORDER BY checkpoint_id DESC LIMIT 1",
        (thread_id,),
    ) as cursor:
        row = await cursor.fetchone()
    return None if row is None else str(row[0])


async def _replay_messages(conn: aiosqlite.Connection, thread_id: str) -> list[dict]:
    """The thread's conversation, in order, deduped — as ``get_state`` sees it.

    Follows `langgraph.pregel._checkpoint.achannels_from_checkpoint`: a
    `DeltaChannel` that is absent from the tip's `channel_values` is rebuilt by
    walking the **parent chain** (not `list()`) for the nearest seed plus the
    writes after it, so a forked thread only ever replays its own branch.
    Threads written before the switch carry the whole list in the checkpoint
    and skip the walk.
    """
    from topdown_agent.agent.state import MESSAGES_SNAPSHOT_FREQUENCY, _delta_reducer

    saver = AsyncSqliteSaver(conn)
    # The tables are there (we only opened an existing file) and the connection
    # is read-only, while `setup()` would run CREATE TABLE + PRAGMA journal_mode.
    saver.is_setup = True
    config = {"configurable": {"thread_id": thread_id, "checkpoint_ns": ""}}
    tip = await saver.aget_tuple(config)
    if tip is None:
        return []

    spec: Any = DeltaChannel(
        _delta_reducer, snapshot_frequency=MESSAGES_SNAPSHOT_FREQUENCY,
    )
    spec.key = "messages"
    stored = tip.checkpoint["channel_values"].get("messages", MISSING)
    if stored is MISSING:
        history = await saver.aget_delta_channel_history(
            config=tip.config, channels=["messages"],
        )
        channel = spec.from_checkpoint(history["messages"].get("seed", MISSING))
        channel.replay_writes(history["messages"]["writes"])
    else:
        channel = spec.from_checkpoint(stored)
    if not channel.is_available():
        return []
    return [_dump(m) for m in channel.get()]


def _is_platform_message(message: dict[str, Any]) -> bool:
    extra = message.get("additional_kwargs")
    if not isinstance(extra, dict):
        return False
    return extra.get("system_event") is not None or extra.get("platform_context") is not None


def strip_platform_content(message: dict[str, Any]) -> dict[str, Any]:
    """Clear content on platform messages while preserving structured fields."""
    if not _is_platform_message(message):
        return message
    return {**message, "content": ""}


def _dump(message: Any) -> dict:
    """Same shape the platform puts on the wire for `/threads/{id}/state`
    (`langgraph_api/serde.py:default` → `model_dump`), so the browser can mix
    these with the ones `useStream` delivers."""
    dumped = message if isinstance(message, dict) else message.model_dump(mode="json")
    return strip_platform_content(dumped)


async def _thread_messages(thread_id: str, timing: dict | None = None) -> list[dict]:
    """``timing`` (optional) is filled with ``cache`` ("hit"/"miss") and
    ``replay_s`` — measurement only, it changes nothing about the result."""
    return (await thread_messages_with_tip(thread_id, timing))[1]


async def thread_tip(thread_id: str) -> str | None:
    """Newest checkpoint id of the thread — one indexed row, no replay. The
    cache key of every lt-api endpoint (``/thread-state-lite``, ``/thread-digest``)."""
    conn = await aiosqlite.connect(f"{sqlite_uri_path(Path(_checkpoints_db())).as_uri()}?mode=ro", uri=True)
    try:
        return await _tip_checkpoint_id(conn, thread_id)
    finally:
        await conn.close()


async def thread_messages_with_tip(
    thread_id: str, timing: dict | None = None,
) -> tuple[str | None, list[dict]]:
    """The replayed messages together with the tip checkpoint they belong to.
    ``/thread-digest`` shares this replay (and its cache) with ``/thread-messages``."""
    path = _checkpoints_db()
    conn = await aiosqlite.connect(f"{sqlite_uri_path(Path(path)).as_uri()}?mode=ro", uri=True)
    try:
        tip = await _tip_checkpoint_id(conn, thread_id)
        if tip is None:
            return None, []
        cached = _cache.get((thread_id, tip))
        if cached is not None:
            _cache.move_to_end((thread_id, tip))
            if timing is not None:
                timing["cache"] = "hit"
            return tip, cached
        started = time.perf_counter()
        messages = await _replay_messages(conn, thread_id)
        replay_s = time.perf_counter() - started
        if timing is not None:
            timing.update(cache="miss", replay_s=replay_s)
        # The replay runs on the server's one event loop, so a slow one stalls
        # every other request too: make it visible.
        if replay_s > 0.3:
            logger.info("thread-messages cold replay %s: %.2fs, %d messages",
                        thread_id, replay_s, len(messages))
    finally:
        await conn.close()
    _cache[(thread_id, tip)] = messages
    _cache.move_to_end((thread_id, tip))
    while len(_cache) > _CACHE_SIZE:
        _cache.popitem(last=False)
    return tip, messages


def filter_by_tool(messages: list[dict], tool: str) -> list[dict]:
    """AI messages with a call to ``tool`` + the tool messages that answer them.

    A result matches by its own ``name`` or by the id of a matching call, so a
    result whose ``name`` was never filled in is still found.
    """
    call_ids: set[str] = set()
    for m in messages:
        if m.get("type") != "ai":
            continue
        for call in m.get("tool_calls") or ():
            if isinstance(call, dict) and call.get("name") == tool and call.get("id"):
                call_ids.add(call["id"])
    out = []
    for m in messages:
        kind = m.get("type")
        if kind == "ai":
            if any(isinstance(c, dict) and c.get("name") == tool
                   for c in m.get("tool_calls") or ()):
                out.append(m)
        elif kind == "tool" and (
            m.get("name") == tool or m.get("tool_call_id") in call_ids
        ):
            out.append(m)
    return out


@router.get("/thread-messages")
async def get_thread_messages(
    thread_id: str, limit: int = DEFAULT_LIMIT, before: str | None = None,
    tool: str | None = None,
) -> JSONResponse:
    """One page of a thread's history, oldest→newest, ending just before
    ``before`` (a message id from a previous page's ``next_before``).

    Only pages *backwards*: newer messages arrive over the live stream.

    ``tool=<name>`` keeps only the AI messages that called that tool and the
    tool results answering them (the terminal tab loads its history this way
    instead of holding the whole thread). Cursors and ``total`` then refer to
    the filtered list.
    """
    if limit < 1 or limit > MAX_LIMIT:
        raise HTTPException(400, f"limit must be 1..{MAX_LIMIT}")
    if not _checkpoints_db().exists():
        # Standalone keeps checkpoints in Postgres. Writing a second
        # implementation for a deployment that does not exist yet would be
        # speculation; the frontend falls back to the pass-through window
        # (design §7.5).
        return JSONResponse({"error": "unsupported"}, status_code=501)

    t0 = time.perf_counter()
    timing: dict = {}
    messages = await _thread_messages(thread_id, timing)
    if tool:
        messages = filter_by_tool(messages, tool)
    end = len(messages)
    if before is not None:
        end = next(
            (i for i, m in enumerate(messages) if m.get("id") == before), -1,
        )
        if end < 0:
            # The cursor is always an id we handed out, so this means the
            # history moved under the client (pruned, or a message removed).
            # Say so instead of silently returning the wrong page.
            raise HTTPException(400, f"unknown cursor: {before}")
    start = max(0, end - limit)
    page = messages[start:end]
    # A page whose first message has no id cannot be paged past — pre-switch
    # threads have one such message (the initial human dict, §7.2).
    next_before = page[0].get("id") if start > 0 and page else None
    response = JSONResponse({
        "messages": page,
        "next_before": next_before,
        "has_more": next_before is not None,
        "total": len(messages),
    })
    # Server-Timing is visible in the browser's network panel, which is where
    # "slow because of the server" and "slow because of the wire" get told apart.
    parts = [f"total;dur={(time.perf_counter() - t0) * 1000:.0f}",
             f'cache;desc="{timing.get("cache", "none")}"']
    if "replay_s" in timing:
        parts.append(f"replay;dur={timing['replay_s'] * 1000:.0f}")
    response.headers["Server-Timing"] = ", ".join(parts)
    return response
