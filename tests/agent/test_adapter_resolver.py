"""AgentAdapter v2 wiring: resolver-based workspace lookup by thread_id."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio

from tests.helpers.state import make_thread_store
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.workspace import WorkspaceNotSelectedError, WorkspaceResolver


@pytest_asyncio.fixture
async def resolver(tmp_path: Path) -> WorkspaceResolver:  # type: ignore[misc]
    store = await make_thread_store(tmp_path)
    yield WorkspaceResolver(store)
    await store.close()


def make_adapter(tmp_path: Path, resolver: WorkspaceResolver | None) -> AgentAdapter:
    """Build an AgentAdapter with mocked runtime deps — we're only testing the
    resolver plumbing, not actual job submission.
    """
    jm = MagicMock()
    svc = MagicMock()
    return AgentAdapter(
        job_manager=jm,
        tool_service=svc,
        workspace_root=tmp_path / "ws",
        resolver=resolver,
    )


@pytest.mark.asyncio
async def test_adapter_without_resolver_returns_none(tmp_path: Path) -> None:
    adapter = make_adapter(tmp_path, resolver=None)
    ws = await adapter.get_workspace_for_thread("any-thread")
    assert ws is None


@pytest.mark.asyncio
async def test_adapter_empty_thread_id_returns_none(
    tmp_path: Path, resolver: WorkspaceResolver,
) -> None:
    adapter = make_adapter(tmp_path, resolver=resolver)
    ws = await adapter.get_workspace_for_thread("")
    assert ws is None


@pytest.mark.asyncio
async def test_adapter_resolves_workspace_for_configured_thread(
    tmp_path: Path, resolver: WorkspaceResolver,
) -> None:
    ws_root = tmp_path / "proj"
    ws_root.mkdir()
    await resolver._store.set_workspace("t-abc", str(ws_root))

    adapter = make_adapter(tmp_path, resolver=resolver)
    ws = await adapter.get_workspace_for_thread("t-abc")
    assert ws is not None
    assert ws.root == ws_root.resolve()


@pytest.mark.asyncio
async def test_adapter_propagates_not_selected_error(
    tmp_path: Path, resolver: WorkspaceResolver,
) -> None:
    adapter = make_adapter(tmp_path, resolver=resolver)
    with pytest.raises(WorkspaceNotSelectedError):
        await adapter.get_workspace_for_thread("never-configured")


@pytest.mark.asyncio
async def test_alloc_output_dir_refuses_thread_without_workspace(
    tmp_path: Path, resolver: WorkspaceResolver,
) -> None:
    """Output allocation must NOT silently fall back to the global default
    workspace_root when a thread has no workspace selected — that is exactly
    how pipeline artifacts leaked into the shared default directory. With a
    resolver wired and a thread_id given, an unconfigured thread raises rather
    than allocating under self._workspace_root."""
    adapter = make_adapter(tmp_path, resolver=resolver)
    with pytest.raises(WorkspaceNotSelectedError):
        await adapter._alloc_output_dir(thread_id="never-configured")


@pytest.mark.asyncio
async def test_alloc_output_dir_uses_default_for_legacy_no_resolver(
    tmp_path: Path,
) -> None:
    """Legacy path (no resolver) still falls back to workspace_root — the
    guard only fires for the resolver+thread_id 'no workspace' case."""
    adapter = make_adapter(tmp_path, resolver=None)
    out = await adapter._alloc_output_dir(thread_id="anything")
    assert str(tmp_path / "ws") in out


# ── Lineage input resolution ───────────────────────────────────────────────

@pytest.mark.asyncio
async def test_lineage_uses_selected_workspace_and_resolves_external_paths(
    tmp_path: Path, resolver: WorkspaceResolver,
) -> None:
    """With resolver + thread_id, an existing path is accepted inside or outside the
    workspace (reading outside is allowed, L9 §3.2); a missing one is refused."""
    from topdown_agent.workspace import WorkspacePathNotFoundError

    ws = tmp_path / "ws"
    ws.mkdir()
    await resolver._store.set_workspace("t1", str(ws))

    inside = ws / "ok.txt"
    inside.write_text("x")
    outside = tmp_path / "raw.mzML"
    outside.write_text("x")

    adapter = make_adapter(tmp_path, resolver=resolver)
    adapter._jm.get_lineage_tree = AsyncMock(return_value=MagicMock(root_id=None))

    await adapter.get_lineage(inside.name, thread_id="t1")
    adapter._jm.get_lineage_tree.assert_awaited_with(str(inside.resolve()))
    await adapter.get_lineage(str(outside), thread_id="t1")
    adapter._jm.get_lineage_tree.assert_awaited_with(str(outside.resolve()))
    with pytest.raises(WorkspacePathNotFoundError):
        await adapter.get_lineage(str(tmp_path / "missing.txt"), thread_id="t1")


@pytest.mark.asyncio
async def test_lineage_path_requires_thread_id(
    tmp_path: Path, resolver: WorkspaceResolver,
) -> None:
    """Resolving paths requires a selected thread workspace."""
    adapter = make_adapter(tmp_path, resolver=resolver)
    outside = tmp_path / "any.txt"
    outside.write_text("x")
    with pytest.raises(WorkspaceNotSelectedError):
        await adapter.get_lineage(str(outside))
