from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace

from topdown_agent.agent import run_wake
from topdown_agent.api import deps
from topdown_agent.api.demo_presets import DemoScheduler


class _Store:
    def __init__(self, ids):
        self.ids = ids

    async def initialize(self):
        return None

    async def demo_threads(self):
        return list(self.ids)


def _setup(monkeypatch, ids, get):
    store = _Store(ids)
    monkeypatch.setattr(deps, "get_job_store", lambda: store)
    monkeypatch.setattr(deps, "get_thread_store", lambda: store)
    client = SimpleNamespace(threads=SimpleNamespace(get=get))
    monkeypatch.setattr(run_wake, "_client", lambda: client)
    scheduler = DemoScheduler()
    started = []

    async def keep(thread_id):
        started.append(thread_id)

    monkeypatch.setattr(scheduler, "monitor_restored", keep)
    return scheduler, started


def test_demo_restore_limits_concurrent_thread_checks_to_eight(monkeypatch):
    state = {"now": 0, "peak": 0}

    async def get(thread_id):
        state["now"] += 1
        state["peak"] = max(state["peak"], state["now"])
        await asyncio.sleep(0.01)
        state["now"] -= 1

    scheduler, _ = _setup(monkeypatch, [f"t{i}" for i in range(40)], get)
    asyncio.run(scheduler.restore())
    assert state["peak"] == 8


class _NotFound(Exception):
    response = SimpleNamespace(status_code=404)


def test_demo_restore_timed_out_threads_are_not_monitored_until_first_access(monkeypatch):
    async def get(thread_id):
        if thread_id == "slow":
            raise TimeoutError
        if thread_id == "gone":
            raise _NotFound()

    scheduler, started = _setup(monkeypatch, ["ok", "slow", "gone"], get)

    async def main():
        await scheduler.restore()
        await asyncio.sleep(0)
        assert set(scheduler.active) == {"ok"}
        assert started == ["ok"]

    asyncio.run(main())


def test_demo_restore_warnings_are_aggregated_into_one_record(monkeypatch, caplog):
    async def get(thread_id):
        raise TimeoutError

    scheduler, _ = _setup(monkeypatch, [f"t{i}" for i in range(30)], get)
    with caplog.at_level(logging.WARNING, logger="topdown_agent.api.demo_presets"):
        asyncio.run(scheduler.restore())
    records = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(records) == 1
    assert "30" in records[0].getMessage()
