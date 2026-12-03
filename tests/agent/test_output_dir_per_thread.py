"""Per-thread output directory allocation.

``adapter._alloc_output_dir(thread_id)`` must land ``.msryzen/runs/<run_id>/`` inside
the user's selected workspace, not the process-level fallback root.
Without a thread_id — or with no resolver wired (legacy callers) — it must
fall back to ``adapter._workspace_root`` so bootstrap keeps working. But a
thread that has a resolver yet no chosen workspace must FAIL CLOSED (raise
``WorkspaceNotSelectedError``) rather than leak artifacts into the shared
default workspace.
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import pytest

from tests.helpers.state import make_thread_store
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.runtime.thread_store import ThreadStore
from topdown_agent.workspace import WorkspaceNotSelectedError, WorkspaceResolver, layout


@pytest.fixture
async def stores(tmp_path: Path) -> tuple[ThreadStore, WorkspaceResolver]:
    store = await make_thread_store(tmp_path)
    yield store, WorkspaceResolver(store)
    await store.close()


def _adapter(system_root: Path, resolver: WorkspaceResolver | None) -> AgentAdapter:
    system_root.mkdir(parents=True, exist_ok=True)
    return AgentAdapter(Mock(), Mock(), system_root, resolver=resolver)


@pytest.mark.asyncio
async def test_output_dir_lands_in_user_workspace(tmp_path: Path, stores):
    store, resolver = stores
    user_ws = tmp_path / "user_data"
    user_ws.mkdir()
    await store.set_workspace("t1", str(user_ws))

    adapter = _adapter(tmp_path / "system", resolver)
    out = await adapter._alloc_output_dir("t1")

    assert Path(out).parent == user_ws / layout.PRODUCT_RUNS_DIR
    assert Path(out).is_dir()
    # System root must not have been touched for this submission.
    assert not (tmp_path / "system" / layout.PRODUCT_RUNS_DIR).exists()


@pytest.mark.asyncio
async def test_output_dir_falls_back_without_thread_id(tmp_path: Path, stores):
    _, resolver = stores
    adapter = _adapter(tmp_path / "system", resolver)

    out = await adapter._alloc_output_dir()

    assert Path(out).parent == tmp_path / "system" / layout.PRODUCT_RUNS_DIR


@pytest.mark.asyncio
async def test_output_dir_refuses_thread_without_workspace(
    tmp_path: Path, stores,
):
    """Thread exists in URL but user hasn't picked a workspace yet — must fail
    closed instead of leaking artifacts into the shared default workspace."""
    _, resolver = stores
    adapter = _adapter(tmp_path / "system", resolver)

    with pytest.raises(WorkspaceNotSelectedError):
        await adapter._alloc_output_dir("brand-new-thread")

    # The fallback root must not have been used for this submission.
    assert not (tmp_path / "system" / layout.PRODUCT_RUNS_DIR).exists()


@pytest.mark.asyncio
async def test_output_dir_falls_back_without_resolver(tmp_path: Path):
    """Legacy adapters (no resolver wired) keep landing under the static root."""
    adapter = _adapter(tmp_path / "system", resolver=None)

    out = await adapter._alloc_output_dir("any-thread-id")

    assert Path(out).parent == tmp_path / "system" / layout.PRODUCT_RUNS_DIR


@pytest.mark.asyncio
async def test_successive_outputs_get_distinct_oids(tmp_path: Path, stores):
    store, resolver = stores
    user_ws = tmp_path / "user_data"
    user_ws.mkdir()
    await store.set_workspace("t1", str(user_ws))
    adapter = _adapter(tmp_path / "system", resolver)

    a = await adapter._alloc_output_dir("t1")
    b = await adapter._alloc_output_dir("t1")

    assert a != b
    assert Path(a).parent == Path(b).parent == user_ws / layout.PRODUCT_RUNS_DIR


@pytest.mark.asyncio
async def test_two_threads_same_workspace_share_runs_root_without_collision(tmp_path: Path, stores):
    store, resolver = stores
    user_ws = tmp_path / "shared_ws"
    user_ws.mkdir()
    await store.set_workspace("thread_a", str(user_ws))
    await store.set_workspace("thread_b", str(user_ws))
    adapter = _adapter(tmp_path / "system", resolver)

    out_a = Path(await adapter._alloc_output_dir("thread_a", label="alpha", domain="td"))
    out_b = Path(await adapter._alloc_output_dir("thread_b", label="alpha", domain="td"))

    assert out_a.parent == user_ws / layout.PRODUCT_RUNS_DIR
    assert out_b.parent == user_ws / layout.PRODUCT_RUNS_DIR
    assert out_a != out_b
    assert out_a.is_dir() and out_b.is_dir()
    rel_a = out_a.relative_to(user_ws)
    rel_b = out_b.relative_to(user_ws)
    assert "thread_a" not in rel_a.parts
    assert "thread_b" not in rel_b.parts
    assert not (user_ws / "jobs").exists()
