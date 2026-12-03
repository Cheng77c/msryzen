"""GET /system/resource-gate: read-only view of the workflow admission gate."""
from __future__ import annotations

import asyncio

from fastapi.testclient import TestClient

from topdown_agent.api.app import app
from topdown_agent.runtime import resource_gate


def _client(monkeypatch, gate: resource_gate.ResourceGate) -> TestClient:
    monkeypatch.setattr(resource_gate, "GATE", gate)
    return TestClient(app)


def test_reports_total_queue_and_holders(monkeypatch):
    gate = resource_gate.ResourceGate(cpus=8, poll_seconds=0.002)

    async def fill() -> list[asyncio.Task]:
        await gate.acquire(6, label="g1/search")
        waiter = asyncio.create_task(gate.acquire(4, label="g1/rescore[Q1]"))
        await asyncio.sleep(0.02)
        return [waiter]

    loop = asyncio.new_event_loop()
    try:
        (waiter,) = loop.run_until_complete(fill())
        data = _client(monkeypatch, gate).get("/system/resource-gate").json()
        assert data["total"] == 8 and data["used"] == 6
        assert [(q["label"], q["need"]) for q in data["queue"]] == [("g1/rescore[Q1]", 4)]
        assert data["queue"][0]["waited_s"] >= 0
        assert [(h["label"], h["taken"]) for h in data["holders"]] == [("g1/search", 6)]
        assert data["holders"][0]["since"]

        # Cancel the waiter, release the holder: the gate reads empty.
        waiter.cancel()
        try:
            loop.run_until_complete(waiter)
        except asyncio.CancelledError:
            pass
        gate.release(6, label="g1/search")
        data = _client(monkeypatch, gate).get("/system/resource-gate").json()
        assert data == {"total": 8, "used": 0, "queue": [], "holders": []}
    finally:
        loop.close()
