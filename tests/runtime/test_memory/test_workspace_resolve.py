from __future__ import annotations

from pathlib import Path

import pytest

from tests.helpers.state import make_thread_store
from topdown_agent.runtime.memory import workspace_resolve as wr


@pytest.mark.asyncio
async def test_resolve_returns_workspace_root(tmp_path: Path) -> None:
    ws = tmp_path / "proj"
    ws.mkdir()
    async with await make_thread_store(tmp_path) as store:
        await store.set_workspace("t-1", str(ws))

        async def fake_get_store():
            return store

        root = await wr.workspace_root_for_thread("t-1", store_factory=fake_get_store)
    assert root == str(ws.resolve())


@pytest.mark.asyncio
async def test_resolve_unknown_thread_returns_none(tmp_path: Path) -> None:
    async with await make_thread_store(tmp_path) as store:
        async def fake_get_store():
            return store

        root = await wr.workspace_root_for_thread("nope", store_factory=fake_get_store)
    assert root is None


@pytest.mark.asyncio
async def test_resolve_blank_thread_returns_none() -> None:
    root = await wr.workspace_root_for_thread("", store_factory=None)
    assert root is None
