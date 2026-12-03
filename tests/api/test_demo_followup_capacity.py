from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI

from topdown_agent.api.app import app as product_app
from topdown_agent.api.demo_presets import DemoScheduler, router


def _touch_state_db() -> None:
    """The state database file exists (its contents do not matter to the scheduler)."""
    from topdown_agent.runtime.state_db import studio_db_path

    db = Path(studio_db_path())
    db.parent.mkdir(parents=True, exist_ok=True)
    db.touch()

@pytest.mark.asyncio
@pytest.mark.parametrize("suffix", ["", "/stream", "/wait"])
async def test_followup_waits_for_other_demo_session(tmp_path, monkeypatch, suffix):
    from topdown_agent.api import deps

    config = tmp_path / "presets.json"
    config.write_text(json.dumps({
        "workspace_root": str(tmp_path / "copies"),
        "max_concurrent": 1,
        "presets": [],
    }), encoding="utf-8")
    monkeypatch.setenv("STUDIO_DEMO_PRESETS", str(config))
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    monkeypatch.delenv("STUDIO_DESKTOP_TOKEN", raising=False)
    _touch_state_db()

    class Store:
        async def initialize(self):
            pass

        async def is_demo(self, thread_id):
            return thread_id == "previous-demo"

    monkeypatch.setattr(deps, "get_thread_store", lambda: Store())
    scheduler = DemoScheduler()
    monkeypatch.setattr(product_app.state, "demo_scheduler", scheduler, raising=False)
    released = asyncio.Event()
    scheduler.active["running-demo"] = asyncio.create_task(released.wait())
    calls = []

    async def keep_slot(thread_id):
        await released.wait()

    monkeypatch.setattr(scheduler, "monitor_restored", keep_slot)
    application = FastAPI()

    @application.post("/threads/{thread_id}/runs{suffix:path}")
    async def start_run(thread_id: str, suffix: str):
        calls.append((thread_id, suffix))
        return {"started": True}

    for middleware in reversed(product_app.user_middleware):
        application.add_middleware(middleware.cls, *middleware.args, **middleware.kwargs)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=application), base_url="http://test") as client:
        pending = asyncio.create_task(client.post(f"/threads/previous-demo/runs{suffix}", json={}))
        try:
            await asyncio.sleep(0.1)
            assert not pending.done(), "a follow-up started while another demo held the only slot"
            assert calls == []
            ordinary = await asyncio.wait_for(client.post("/threads/ordinary/runs", json={}), timeout=1)
            assert ordinary.status_code == 200
            assert calls == [("ordinary", "")]
            async with scheduler.lock:
                scheduler.active.pop("running-demo")
                scheduler.pump()
            response = await asyncio.wait_for(pending, timeout=3)
            assert response.status_code == 200
            assert calls == [("ordinary", ""), ("previous-demo", suffix)]
        finally:
            released.set()
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
            await scheduler.shutdown()


@pytest.mark.asyncio
async def test_followup_queue_status_tracks_position_and_cancellation(tmp_path, monkeypatch):
    from topdown_agent.api import deps

    config = tmp_path / "presets.json"
    config.write_text(json.dumps({
        "workspace_root": str(tmp_path / "copies"),
        "max_concurrent": 1,
        "presets": [],
    }), encoding="utf-8")
    monkeypatch.setenv("STUDIO_DEMO_PRESETS", str(config))
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    monkeypatch.delenv("STUDIO_DESKTOP_TOKEN", raising=False)
    _touch_state_db()

    class Store:
        async def initialize(self):
            pass

        async def is_demo(self, thread_id):
            return thread_id.startswith("demo-")

    monkeypatch.setattr(deps, "get_thread_store", lambda: Store())
    scheduler = DemoScheduler()
    monkeypatch.setattr(product_app.state, "demo_scheduler", scheduler, raising=False)
    released = asyncio.Event()
    scheduler.active["running-demo"] = asyncio.create_task(released.wait())

    async def keep_slot(thread_id):
        await released.wait()

    monkeypatch.setattr(scheduler, "monitor_restored", keep_slot)
    application = FastAPI()
    application.state.demo_scheduler = scheduler
    application.include_router(router)

    @application.post("/threads/{thread_id}/runs")
    async def start_run(thread_id: str):
        return {"started": thread_id}

    for middleware in reversed(product_app.user_middleware):
        application.add_middleware(middleware.cls, *middleware.args, **middleware.kwargs)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=application), base_url="http://test") as client:
        pending = []
        try:
            for thread_id in ("demo-one", "demo-two"):
                pending.append(asyncio.create_task(client.post(f"/threads/{thread_id}/runs", json={})))
                for _ in range(100):
                    if len(scheduler.queue) == len(pending):
                        break
                    await asyncio.sleep(0.01)
                assert len(scheduler.queue) == len(pending)
            first = await client.get("/demo-presets/queue/demo-one")
            second = await client.get("/demo-presets/queue/demo-two")
            ordinary = await client.get("/demo-presets/queue/ordinary")
            assert first.json() == {"status": "queued", "ahead": 1, "limit": 1}
            assert second.json() == {"status": "queued", "ahead": 2, "limit": 1}
            assert ordinary.json() == {"status": "ordinary"}

            async with scheduler.lock:
                scheduler.active.pop("running-demo")
                scheduler.pump()
            assert (await asyncio.wait_for(pending[0], timeout=3)).status_code == 200
            assert (await client.get("/demo-presets/queue/demo-one")).json() == {"status": "idle"}
            assert (await client.get("/demo-presets/queue/demo-two")).json() == {
                "status": "queued", "ahead": 1, "limit": 1,
            }
            pending[1].cancel()
            await asyncio.gather(pending[1], return_exceptions=True)
            assert (await client.get("/demo-presets/queue/demo-two")).json() == {"status": "idle"}
        finally:
            released.set()
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            await scheduler.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", ["absent", None, 0])
@pytest.mark.parametrize("suffix", ["", "/stream", "/wait"])
async def test_followup_is_admitted_immediately_when_sessions_are_unlimited(tmp_path, monkeypatch, suffix, limit):
    from topdown_agent.api import deps

    settings = {"workspace_root": str(tmp_path / "copies"), "presets": []}
    if limit != "absent":
        settings["max_concurrent"] = limit
    config = tmp_path / "presets.json"
    config.write_text(json.dumps(settings), encoding="utf-8")
    monkeypatch.setenv("STUDIO_DEMO_PRESETS", str(config))
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    monkeypatch.delenv("STUDIO_DESKTOP_TOKEN", raising=False)
    _touch_state_db()

    class Store:
        async def initialize(self):
            pass

        async def is_demo(self, thread_id):
            return thread_id.startswith("demo-")

    monkeypatch.setattr(deps, "get_thread_store", lambda: Store())
    scheduler = DemoScheduler()
    monkeypatch.setattr(product_app.state, "demo_scheduler", scheduler, raising=False)
    released = asyncio.Event()
    for index in range(8):
        scheduler.active[f"running-{index}"] = asyncio.create_task(released.wait())
    calls = []

    async def keep_slot(thread_id):
        await released.wait()

    monkeypatch.setattr(scheduler, "monitor_restored", keep_slot)
    application = FastAPI()
    application.state.demo_scheduler = scheduler
    application.include_router(router)

    @application.post("/threads/{thread_id}/runs{suffix:path}")
    async def start_run(thread_id: str, suffix: str):
        calls.append((thread_id, suffix))
        return {"started": True}

    for middleware in reversed(product_app.user_middleware):
        application.add_middleware(middleware.cls, *middleware.args, **middleware.kwargs)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=application), base_url="http://test") as client:
        try:
            for thread_id in ("demo-one", "demo-two"):
                response = await asyncio.wait_for(client.post(f"/threads/{thread_id}/runs{suffix}", json={}), timeout=2)
                assert response.status_code == 200
            assert calls == [("demo-one", suffix), ("demo-two", suffix)]
            assert not scheduler.queue
            status = await client.get("/demo-presets/queue/demo-one")
            assert status.status_code == 200
            assert status.json() == {"status": "idle"}
        finally:
            released.set()
            await scheduler.shutdown()


def test_queue_position_counts_only_the_sessions_that_must_finish_first():
    """With 6 running under a limit of 4, three must finish before the first queued one starts."""
    from types import SimpleNamespace

    from topdown_agent.api.demo_presets import DemoScheduler

    scheduler = DemoScheduler()
    scheduler.active = {f"running-{n}": None for n in range(6)}
    config = SimpleNamespace(max_concurrent=4)
    assert scheduler._queue_position(config, 0) == {"ahead": 3, "limit": 4}
    assert scheduler._queue_position(config, 2) == {"ahead": 5, "limit": 4}
    scheduler.active = {"running-0": None}
    assert scheduler._queue_position(config, 0) == {"ahead": 0, "limit": 4}
