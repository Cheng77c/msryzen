"""Workspace read, write and per-thread resolution tests."""
from __future__ import annotations

from pathlib import Path

import pytest
import pytest_asyncio

from topdown_agent.runtime.thread_store import ThreadStore
from topdown_agent.workspace import (
    Workspace,
    WorkspaceError,
    WorkspaceNotSelectedError,
    WorkspaceResolver,
)
from tests.helpers.state import make_thread_store, seed_thread
from tests.test_workspace import classify_read
from topdown_agent.workspace.paths import resolve_user_path


# ── classify_read ─────────────────────────────────────────────────────────────

def test_classify_read_allows_workspace_internal_file(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws"
    ws_root.mkdir()
    target = ws_root / "sub" / "file.txt"
    target.parent.mkdir()
    target.write_text("x")

    ws = Workspace(str(ws_root))
    assert classify_read(ws.root, str(target)) == target.resolve()


def test_classify_read_allows_existing_file_outside_workspace(tmp_path: Path) -> None:
    """Reading outside the workspace is not out of bounds (L9 §3.2, L2 §7.1 tier 3)."""
    ws_root = tmp_path / "ws"
    ws_root.mkdir()
    outside = tmp_path / "outside" / "raw.mzML"
    outside.parent.mkdir()
    outside.write_text("x")

    ws = Workspace(str(ws_root))
    assert classify_read(ws.root, str(outside)) == outside.resolve()


def test_classify_read_rejects_missing_path(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws"
    ws_root.mkdir()
    ws = Workspace(str(ws_root))
    with pytest.raises(WorkspaceError, match="does not exist"):
        classify_read(ws.root, str(ws_root / "nope.txt"))


def test_classify_read_returns_the_real_path_of_a_symlink(tmp_path: Path) -> None:
    """A symlink inside the workspace to a file outside it resolves to the real file."""
    ws_root = tmp_path / "ws"
    ws_root.mkdir()
    target = tmp_path / "data.txt"
    target.write_text("x")
    link = ws_root / "link"
    link.symlink_to(target)

    ws = Workspace(str(ws_root))
    assert classify_read(ws.root, str(link)) == target.resolve()


def test_classify_read_accepts_workspace_relative_path(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws"
    ws_root.mkdir()
    (ws_root / "out.tsv").write_text("x")

    ws = Workspace(str(ws_root))
    # Relative path is resolved under workspace root.
    assert classify_read(ws.root, "out.tsv") == (ws_root / "out.tsv").resolve()


# ── Write resolution ──────────────────────────────────────────────────────

async def test_check_write_allows_workspace_internal(tmp_path: Path, store: ThreadStore) -> None:
    ws_root = tmp_path / "ws"
    ws_root.mkdir()
    await seed_thread(store, "writer", ws_root)
    ctx = await WorkspaceResolver(store).path_context("writer")
    # Target need not exist — writes create new files.
    target = ws_root / "new.log"
    assert (await resolve_user_path(str(target), ctx, purpose="create")).host == target.resolve()


async def test_check_write_denies_outside_workspace(tmp_path: Path, store: ThreadStore) -> None:
    ws_root = tmp_path / "ws"
    ws_root.mkdir()
    (tmp_path / "f.txt").write_text("x")
    await seed_thread(store, "writer", ws_root)
    ctx = await WorkspaceResolver(store).path_context("writer")
    with pytest.raises(WorkspaceError, match="Write denied"):
        await resolve_user_path(str(tmp_path / "f.txt"), ctx, purpose="write")  # readable, but outside: read-only


async def test_check_write_denies_traversal(tmp_path: Path, store: ThreadStore) -> None:
    ws_root = tmp_path / "ws"
    ws_root.mkdir()
    await seed_thread(store, "writer", ws_root)
    ctx = await WorkspaceResolver(store).path_context("writer")
    with pytest.raises(WorkspaceError, match="Write denied"):
        await resolve_user_path(str(tmp_path / ".." / "escape.txt"), ctx, purpose="write")


# ── WorkspaceResolver ──────────────────────────────────────────────────────

@pytest_asyncio.fixture
async def store(tmp_path: Path) -> ThreadStore:  # type: ignore[misc]
    s = await make_thread_store(tmp_path)
    yield s
    await s.close()


@pytest.mark.asyncio
async def test_resolver_for_thread_returns_workspace(
    store: ThreadStore, tmp_path: Path,
) -> None:
    ws_root = tmp_path / "proj"
    ws_root.mkdir()
    await store.set_workspace("t1", str(ws_root))

    ext = tmp_path / "ext.raw"
    ext.write_text("x")

    resolver = WorkspaceResolver(store)
    ws = await resolver.for_thread("t1")
    assert ws.root == ws_root.resolve()
    # A file outside the workspace is readable through the resolved workspace
    ctx = await resolver.path_context("t1")
    assert (await resolve_user_path(str(ext), ctx, purpose="read")).host == ext.resolve()


@pytest.mark.asyncio
async def test_resolver_raises_when_no_workspace(store: ThreadStore) -> None:
    resolver = WorkspaceResolver(store)
    with pytest.raises(WorkspaceNotSelectedError):
        await resolver.for_thread("unknown-thread")


@pytest.mark.asyncio
async def test_resolver_threads_isolated(
    store: ThreadStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "sandbox")
    monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(tmp_path))
    wsa = tmp_path / "a"
    wsb = tmp_path / "b"
    wsa.mkdir()
    wsb.mkdir()
    a_only = wsa / "a_only.raw"
    a_only.write_text("x")
    await store.set_workspace("t-a", str(wsa))
    await store.set_workspace("t-b", str(wsb))
    await store.add_data_roots("t-a", [str(tmp_path / "a_data")])

    resolver = WorkspaceResolver(store)
    ws_a = await resolver.for_thread("t-a")
    ws_b = await resolver.for_thread("t-b")

    assert (ws_a.root, ws_b.root) == (wsa.resolve(), wsb.resolve())
    assert await resolver.data_roots("t-a") == [str(tmp_path / "a_data")]
    assert await resolver.data_roots("t-b") == []
    ctx_a = await resolver.path_context("t-a")
    ctx_b = await resolver.path_context("t-b")
    with pytest.raises(WorkspaceError, match="Write denied"):
        await resolve_user_path(str(wsa / "x.txt"), ctx_b, purpose="write")
    assert (await resolve_user_path(str(a_only), ctx_a, purpose="read")).host == a_only.resolve()
    with pytest.raises(WorkspaceError, match="another conversation"):
        await resolve_user_path(str(a_only), ctx_b, purpose="read")  # isolated on the sandbox profile (L2 §7.1 tier 3)
