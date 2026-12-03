"""An in-memory stand-in for the in-process LangGraph client's thread metadata calls."""
from __future__ import annotations

from typing import Any


class FakeThreads:
    def __init__(self, store: dict[str, dict]) -> None:
        self.store = store
        self.updates: list[tuple[str, dict]] = []
        self.fail_update: Exception | None = None
        self.on_update = None       # called before an update lands: lets a test race a rename in

    async def search(self, *, ids=None, limit=10, select=None, **_: Any):
        return [{"thread_id": i, "metadata": dict(self.store[i])} for i in (ids or []) if i in self.store]

    async def update(self, thread_id, *, metadata, return_minimal=False, **_: Any):
        if self.on_update:
            self.on_update(thread_id, metadata)
        if self.fail_update:
            raise self.fail_update
        if thread_id not in self.store:
            raise KeyError(thread_id)
        self.store[thread_id].update(metadata)
        self.updates.append((thread_id, dict(metadata)))


class FakeClient:
    def __init__(self, store: dict[str, dict]) -> None:
        self.threads = FakeThreads(store)


def install(monkeypatch, threads: dict[str, dict] | None = None) -> FakeClient:
    from topdown_agent.runtime import thread_title
    client = FakeClient(threads if threads is not None else {"t1": {}})
    monkeypatch.setattr(thread_title, "_client", lambda: client)
    return client
