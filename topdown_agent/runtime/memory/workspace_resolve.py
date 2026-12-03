"""Resolve a thread_id to its workspace_root for S3b keying.

S3b is keyed by ``workspace_root``; Hook A only has a ``thread_id``. The
``threads`` table (ThreadStore) holds the mapping. A blank thread, an unknown
thread, or a thread with an empty workspace_root (panel-only row) all resolve to
None so the caller skips S3b cleanly.
"""
from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

StoreFactory = Callable[[], Awaitable[Any]]


async def _default_store() -> Any:
    from topdown_agent.runtime.state_db import get_thread_store

    store = get_thread_store()
    await store.initialize()
    return store


async def workspace_root_for_thread(
    thread_id: str | None, *, store_factory: StoreFactory | None = None,
) -> str | None:
    """Return the thread's workspace_root, or None if unresolvable.

    ``store_factory`` is injectable for tests; in production it defaults to the
    process-wide ThreadStore from ``api.deps``.
    """
    if not thread_id:
        return None
    factory = store_factory or _default_store
    store = await factory()
    record = await store.get_thread(thread_id)
    if record is None:
        return None
    root = (record.workspace_root or "").strip()
    return root or None


__all__ = ["workspace_root_for_thread"]
