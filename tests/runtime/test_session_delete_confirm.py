"""The session delete request requires explicit JSON confirmation."""
from __future__ import annotations

import httpx
import pytest
from fastapi import FastAPI

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.api import thread_delete
from topdown_agent.runtime import deletion_gate, session_delete
from topdown_agent.runtime.thread_store import ThreadStore


@pytest.mark.parametrize(
    "body",
    [None, b'{"confirmed":false}', b'{"confirmed":"true"}', b'{"confirmed":1}', b'[]', b'{'],
    ids=["missing", "false", "string", "integer", "array", "malformed"],
)
async def test_delete_without_confirmed_returns_400_and_deletes_nothing(tmp_path, monkeypatch, body):
    thread_id = "11111111-1111-1111-1111-111111111111"
    deletion_gate.clear()
    store = await make_job_store(tmp_path)
    try:
        await seed_thread(store, thread_id)
        monkeypatch.setattr(thread_delete, "get_services", lambda: session_delete.Services(store))
        app = FastAPI()
        app.include_router(thread_delete.router)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post(
                f"/threads/{thread_id}/delete", content=body, headers={"Content-Type": "application/json"}
            )
            pending = await client.get("/threads/deletions")

        assert response.status_code == 400
        assert await ThreadStore(store.database).get_thread(thread_id) is not None
        assert pending.json() == {"deletions": []}
        assert not deletion_gate.is_deleting(thread_id)
        assert not deletion_gate.is_deleted(thread_id)
    finally:
        await store.close()
        deletion_gate.clear()
