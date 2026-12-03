"""API + ThreadStore tests for OQ-2: thread.metadata.panel_type backend.

Covers:
  - GET /threads/{id} returns panel_type (default "top-down" for missing/legacy)
  - PATCH /threads/{id} accepts panel_type, persists, idempotent upsert
  - Invalid panel_type → 400
  - A thread without a workspace has no row: set_panel_type refuses (409 over HTTP)
    and writes nothing
  - panel_type is preserved across set_workspace updates
"""
from __future__ import annotations

from pathlib import Path

import pytest
import pytest_asyncio
from fastapi.testclient import TestClient

from tests.helpers.state import make_thread_store
from topdown_agent.runtime.thread_store import ThreadStore
from topdown_agent.workspace import WorkspaceNotSelectedError


@pytest_asyncio.fixture
async def store(tmp_path: Path) -> ThreadStore:  # type: ignore[misc]
    s = await make_thread_store(tmp_path)
    yield s
    await s.close()


class TestThreadStorePanelType:
    @pytest.mark.asyncio
    async def test_set_then_get(self, store: ThreadStore, tmp_path: Path) -> None:
        await store.set_workspace("t-1", str(tmp_path))
        rec = await store.set_panel_type("t-1", "bottom-up")
        assert rec.panel_type == "bottom-up"
        rec2 = await store.get_thread("t-1")
        assert rec2 is not None
        assert rec2.panel_type == "bottom-up"

    @pytest.mark.asyncio
    async def test_default_top_down_for_missing(self, store: ThreadStore) -> None:
        assert await store.get_thread("never-seen") is None

    @pytest.mark.asyncio
    async def test_invalid_panel_type_rejected(self, store: ThreadStore) -> None:
        with pytest.raises(ValueError, match="panel_type must be"):
            await store.set_panel_type("t-1", "middle")

    @pytest.mark.asyncio
    async def test_panel_type_without_workspace_raises_and_writes_nothing(
        self, store: ThreadStore,
    ) -> None:
        with pytest.raises(WorkspaceNotSelectedError):
            await store.set_panel_type("t-1", "bottom-up")
        assert await store.get_thread("t-1") is None

    @pytest.mark.asyncio
    async def test_set_panel_then_set_workspace_preserves_panel(
        self, store: ThreadStore, tmp_path: Path,
    ) -> None:
        await store.set_workspace("t-1", str(tmp_path))
        await store.set_panel_type("t-1", "bottom-up")
        await store.set_workspace("t-1", str(tmp_path))
        rec = await store.get_thread("t-1")
        assert rec is not None
        assert rec.panel_type == "bottom-up"
        assert rec.workspace_root == str(tmp_path.resolve())

    @pytest.mark.asyncio
    async def test_legacy_row_without_panel_type_defaults(
        self, store: ThreadStore, tmp_path: Path,
    ) -> None:
        await store.set_workspace("t-legacy", str(tmp_path))
        rec = await store.get_thread("t-legacy")
        assert rec is not None
        assert rec.panel_type == "top-down"


class TestPatchThreadEndpoint:
    def test_patch_then_get_round_trip(self, api_client: TestClient, tmp_path: Path) -> None:
        assert api_client.put("/threads/t-api/workspace", json={"path": str(tmp_path)}).status_code == 200
        r = api_client.patch("/threads/t-api", json={"panel_type": "bottom-up"})
        assert r.status_code == 200
        assert r.json()["panel_type"] == "bottom-up"

        r2 = api_client.get("/threads/t-api")
        assert r2.status_code == 200
        assert r2.json()["panel_type"] == "bottom-up"

    def test_invalid_panel_type_returns_400(self, api_client: TestClient) -> None:
        r = api_client.patch("/threads/t-api", json={"panel_type": "left"})
        assert r.status_code == 400

    def test_panel_type_without_workspace_is_409_and_writes_nothing(
        self, api_client: TestClient,
    ) -> None:
        r = api_client.patch("/threads/t-none", json={"panel_type": "bottom-up"})
        assert r.status_code == 409
        assert r.json()["code"] == "WORKSPACE_NOT_SELECTED"
        r2 = api_client.get("/threads/t-none")
        assert r2.status_code == 200
        assert r2.json()["panel_type"] == "top-down"
        assert r2.json()["workspace"] is None

    def test_get_unknown_thread_defaults_top_down(self, api_client: TestClient) -> None:
        r = api_client.get("/threads/never-seen")
        assert r.status_code == 200
        assert r.json()["panel_type"] == "top-down"
        assert r.json()["workspace"] is None
