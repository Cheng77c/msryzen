"""Five-second registry revision cache. Explicit epochs, no filesystem polling.

Tasks live on their event loop. Shield keeps a disconnected poll from
cancelling the shared calculation. An invalidation during the worker scan
causes a retry before publication; failed calculations are never cached.
"""
from __future__ import annotations

import asyncio
import time
import weakref
from dataclasses import dataclass
from typing import Any

from . import registry, tool_status, tool_supply, trust

TTL = 5.0
_clock = time.monotonic


@dataclass
class Entry:
    task: asyncio.Task | None = None
    stamp: tuple | None = None
    computed: float = 0
    revision: str | None = None
    view: registry.RegistryView | None = None
    service: Any = None


_caches: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _stamp() -> tuple:
    return tool_status.epoch(), tool_supply.generation(), trust.revision()


def _compute(workspace, service):
    view = registry.view(workspace)
    return view, tool_status.revision(view, service)


async def _refresh(entry: Entry, workspace: str | None, service: Any) -> str:
    while True:
        stamp = _stamp()
        view, rev = await asyncio.to_thread(_compute, workspace, service)
        if stamp != _stamp():
            continue
        entry.view, entry.revision = view, rev
        entry.stamp, entry.computed = stamp, _clock()
        return rev


async def revision(workspace: str | None, service: Any) -> str:
    loop = asyncio.get_running_loop()
    cache = _caches.setdefault(loop, {})
    # The service identity guards API restarts/tests sharing a loop.
    key = (workspace, id(service))
    entry = cache.setdefault(key, Entry(service=service))
    if entry.stamp == _stamp() and _clock() - entry.computed < TTL and entry.revision is not None:
        return entry.revision
    # No await between checking and installing the shared task: single-flight
    # on this loop, even if a waiting HTTP request is cancelled repeatedly.
    if entry.task is None or entry.task.done():
        entry.task = asyncio.create_task(_refresh(entry, workspace, service))
        entry.task.add_done_callback(lambda task: _finished(entry, task))
    return await asyncio.shield(entry.task)


def _finished(entry: Entry, task: asyncio.Task) -> None:
    # A sole caller may disconnect before a failed scan finishes. The next
    # caller retries; retrieve the exception even when nobody is left waiting.
    if entry.task is task:
        entry.task = None  # do not retain a completed task and its event loop
    if not task.cancelled():
        task.exception()
