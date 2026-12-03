"""The path entry binds external reads and preserves the file-tool boundaries."""
from __future__ import annotations

import ast
import asyncio
import json
import threading
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest
import pytest_asyncio
from blockbuster import blockbuster_ctx

from tests.helpers.state import make_thread_store, seed_thread
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tool_result_storage import spill_tool_result
from topdown_agent.agent.tools.file_ops import build_file_tools
from topdown_agent.workspace import WorkspaceResolver, layout


@pytest_asyncio.fixture
async def thread(tmp_path):
    store = await make_thread_store(tmp_path)
    root = await seed_thread(store, "t")
    yield store, root
    await store.close()


async def context(store):
    from topdown_agent.workspace.paths import path_context

    return await path_context("t", store.database)


def tool(store, root, name):
    adapter = AgentAdapter(Mock(), Mock(), root, resolver=WorkspaceResolver(store))
    return next(item for item in build_file_tools(adapter) if item.name == name)


CONFIG = {"configurable": {"thread_id": "t"}}


async def test_handle_path_is_readable_with_read_file(thread):
    store, root = thread
    content = "Readable output\n" + "x\n" * 11_000
    handle = spill_tool_result(content, tool_name="bash", tool_call_id="one",
                               workspace_root=root, thread_id="t")
    path = ".msryzen/state/threads/t/tool-results/one.txt"
    assert path in handle
    assert (root / path).read_text() == content
    reply = await tool(store, root, "read_file").ainvoke({"file_path": path, "limit": 2}, CONFIG)
    assert "Readable output" in reply


def test_path_context_uses_public_thread_store_imports():
    from topdown_agent.workspace import paths

    tree = ast.parse(Path(paths.__file__).read_text(encoding="utf-8"))
    private_imports = [
        name.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "topdown_agent.runtime.thread_store"
        for name in node.names
        if name.name.startswith("_")
    ]
    assert not private_imports


async def test_path_context_loads_only_the_selected_workspaces_roots(thread, tmp_path):
    from topdown_agent.workspace.paths import resolve_user_path

    store, root = thread
    selected, automatic, other = (tmp_path / part for part in ("selected", "automatic", "other"))
    for directory in (selected, automatic, other):
        directory.mkdir()
    await seed_thread(store, "other-thread", tmp_path / "other-workspace")
    await store.add_data_roots("t", [str(selected)])
    await store.add_data_roots("other-thread", [str(other)])
    path = automatic / "sample.txt"
    path.write_text("fixture")
    await resolve_user_path(str(path), await context(store), purpose="read")
    ctx = await context(store)
    assert ctx.roots[ctx.workspace_root.root_id] == root
    assert set(ctx.roots.values()) == {root, selected, automatic}


@pytest.mark.parametrize("raw", ["nested/data.txt", "nested/../nested/data.txt", "absolute"])
async def test_resolve_workspace_paths_are_root_relative(thread, raw):
    from topdown_agent.workspace.paths import resolve_user_path, to_host, to_model_path

    store, root = thread
    (root / "nested").mkdir()
    target = root / "nested" / "data.txt"
    target.write_text("data")
    ctx = await context(store)
    with blockbuster_ctx():
        result = await resolve_user_path(str(target) if raw == "absolute" else raw, ctx, purpose="read")
    assert result.host == target.resolve()
    assert to_model_path(result.where, ctx) == "nested/data.txt"
    assert to_host(result.where, ctx) == target.resolve()


@pytest.mark.parametrize("via_parent", [False, True])
async def test_symlink_escape_binds_and_reuses_one_external_root(thread, tmp_path, via_parent):
    from topdown_agent.workspace.paths import resolve_user_path, to_model_path

    store, root = thread
    outside = tmp_path / "data"
    outside.mkdir()
    (outside / "one.txt").write_text("one")
    (outside / "two.txt").write_text("two")
    nested = outside / "nested"
    nested.mkdir()
    (root / "link").symlink_to(nested if via_parent else outside, target_is_directory=True)
    ctx = await context(store)
    with blockbuster_ctx():
        one = await resolve_user_path("link/../one.txt" if via_parent else "link/one.txt", ctx, purpose="read")
        two = await resolve_user_path(str(outside / "two.txt"), ctx, purpose="read")
    assert one.where.root_id == two.where.root_id
    assert to_model_path(one.where, ctx) == str(outside / "one.txt")
    async with store.database.read() as conn, conn.execute("SELECT count(*) FROM roots WHERE kind='external'") as cur:
        assert (await cur.fetchone())[0] == 1


async def test_classify_does_not_register_external_root(thread, tmp_path):
    from topdown_agent.workspace.paths import classify

    store, _ = thread
    outside = tmp_path / "outside.txt"
    outside.write_text("data")
    ctx = await context(store)
    assert classify(str(outside), replace(ctx, database=Mock(spec=[])), purpose="read") == outside
    async with store.database.read() as conn, conn.execute("SELECT count(*) FROM roots WHERE kind='external'") as cur:
        assert (await cur.fetchone())[0] == 0


@pytest.mark.parametrize(("operation", "args"), [("list_directory", {}), ("file_search", {"pattern": "*.txt"})])
async def test_browsing_external_directories_does_not_register_roots(thread, tmp_path, operation, args):
    store, root = thread
    outside = tmp_path / "data"
    outside.mkdir()
    (outside / "sample.txt").write_text("fixture")
    result = await tool(store, root, operation).ainvoke({"dir_path": str(outside), **args}, config=CONFIG)
    assert "sample.txt" in result
    assert set((await context(store)).roots.values()) == {root}


async def test_listing_filesystem_root_does_not_register_it(thread, monkeypatch):
    from topdown_agent.agent.tools import file_ops

    store, root = thread
    monkeypatch.setattr(file_ops, "_format_listing", lambda ws, path: f"Contents of {path}")
    result = await tool(store, root, "list_directory").ainvoke({"dir_path": "/"}, config=CONFIG)
    assert result == "Contents of /"
    assert set((await context(store)).roots.values()) == {root}


async def test_resolve_external_read_under_blockbuster(thread, tmp_path):
    from topdown_agent.workspace.paths import resolve_user_path

    store, _ = thread
    path = tmp_path / "external.txt"
    path.write_text("data")
    ctx = await context(store)
    with blockbuster_ctx():
        result = await resolve_user_path(str(path), ctx, purpose="read")
    assert result.host == path


async def test_realpath_timeout_returns_mount_unreachable(thread, tmp_path, monkeypatch):
    from topdown_agent.workspace import paths

    store, root = thread
    outside = tmp_path / "mount" / "missing.txt"
    release = threading.Event()
    entered = threading.Event()
    original = Path.resolve

    def stuck(path, *args, **kwargs):
        if path == outside:
            entered.set()
            release.wait(5)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", stuck)
    monkeypatch.setattr(paths, "RESOLVE_TIMEOUT_SECONDS", 0.1)
    try:
        result = await asyncio.wait_for(
            tool(store, root, "file_search").ainvoke({"dir_path": str(outside), "pattern": "*"}, config=CONFIG),
            timeout=2
        )
        assert entered.is_set()
        assert json.loads(result)["error_code"] == "MOUNT_UNREACHABLE"
    finally:
        release.set()


@pytest.mark.parametrize(("operation", "field", "path", "args", "code", "shown"), [
    pytest.param("read_file", "file_path", "missing.txt", {}, "FILE_NOT_FOUND", "missing.txt", id="read-missing"),
    pytest.param("list_directory", "dir_path", "present.txt", {}, "NOT_A_DIRECTORY", "present.txt", id="list-file"),
    pytest.param("file_search", "pattern", "*.txt", {"dir_path": "."}, "INVALID_ARGUMENT", "relative glob",
                 id="search-absolute-glob"),
    pytest.param("write_file", "file_path", f"{layout.MEMORY_DIR}/note.txt", {"text": "data"}, "USE_MEMORY_TOOL",
                 f"{layout.MEMORY_DIR}/note.txt", id="write-memory"),
    pytest.param("edit_file", "file_path", "present.txt", {"old_string": "absent", "new_string": "data"},
                 "NO_MATCH", "present.txt", id="edit-no-match"),
    pytest.param("copy_file", "source_path", "missing.txt", {"destination_path": "out.txt"},
                 "FILE_NOT_FOUND", "missing.txt", id="copy-missing"),
    pytest.param("move_file", "source_path", "missing.txt", {"destination_path": "out.txt"},
                 "FILE_NOT_FOUND", "missing.txt", id="move-missing"),
    pytest.param("file_delete", "file_path", "missing.txt", {}, "FILE_NOT_FOUND", "missing.txt", id="delete-missing"),
])
async def test_file_errors_hide_absolute_workspace_root(thread, operation, field, path, args, code, shown):
    store, root = thread
    (root / "present.txt").write_text("fixture")
    result = await tool(store, root, operation).ainvoke({**args, field: str(root / path)}, config=CONFIG)
    error = json.loads(result)
    assert error["ok"] is False and error["error_code"] == code
    assert shown in error["message"]
    assert str(root) not in result


@pytest.mark.parametrize(("path", "example"), [
    pytest.param("e\u0301.txt", "é.txt", id="basename"),
    pytest.param("results/sub dir /r.tsv", "results/sub dir/r.tsv", id="parent"),
    pytest.param("results/sub dir /e\u0301.tsv", "results/sub dir/é.tsv", id="parent-and-basename"),
    pytest.param("results/sub\x00dir/r.tsv", "results/sub_dir/r.tsv", id="nul-in-parent"),
])
async def test_new_file_with_changed_name_is_rejected_with_example(thread, path, example):
    store, root = thread
    result = await tool(store, root, "write_file").ainvoke({"file_path": path, "text": "data"}, config=CONFIG)
    error = json.loads(result)
    assert error["error_code"] == "INVALID_NAME"
    assert error["example"] == example
    assert not (root / example).exists()
    assert not list(root.iterdir())


@pytest.mark.parametrize("name", ["new\udc80.txt", "new\ud800.txt"], ids=["surrogateescape", "high-surrogate"])
async def test_new_name_with_unpaired_surrogate_is_refused(thread, name):
    store, root = thread
    result = await tool(store, root, "write_file").ainvoke({"file_path": name, "text": "data"}, config=CONFIG)
    assert json.loads(result)["error_code"] == "INVALID_NAME"
    assert not list(root.iterdir())


async def test_file_tool_without_thread_rejects_instead_of_falling_back(thread):
    store, root = thread
    result = await tool(store, root, "list_directory").ainvoke({"dir_path": "."})
    assert json.loads(result)["error_code"] == "WORKSPACE_NOT_SELECTED"


@pytest.mark.parametrize(("existing", "new"), [("É.txt", "é.txt"), ("e\u0301.txt", "é.txt")])
async def test_new_file_name_collision_preserves_existing_name(thread, existing, new):
    store, root = thread
    old = root / existing
    old.write_text("original")
    writer = tool(store, root, "write_file")
    result = await writer.ainvoke({"file_path": new, "text": "collision"}, config=CONFIG)
    assert json.loads(result)["error_code"] == "NAME_CLASH"
    assert not (root / new).exists()
    assert old.read_text() == "original"
    await writer.ainvoke({"file_path": existing, "text": "updated"}, config=CONFIG)
    assert old.read_text() == "updated"


@pytest.mark.parametrize("operation", ["copy_file", "move_file"])
@pytest.mark.parametrize("collision", [False, True], ids=["available", "name-clash"])
async def test_transfer_to_directory_preserves_inherited_basename(thread, operation, collision):
    store, root = thread
    source = root / "Cafe\u0301.raw"
    source.write_text("source content")
    directory = root / "out"
    directory.mkdir()
    existing = directory / "Café.raw"
    if collision:
        existing.write_text("existing content")
    result = await tool(store, root, operation).ainvoke(
        {"source_path": source.name, "destination_path": "out"}, config=CONFIG
    )
    target = directory / source.name
    if collision:
        assert json.loads(result)["error_code"] == "NAME_CLASH"
        assert existing.read_text() == "existing content"
        assert not target.exists()
        assert source.read_text() == "source content"
    else:
        assert target.is_file(), result
        assert target.read_text() == "source content"
        assert source.exists() == (operation == "copy_file")


async def test_approved_external_write_has_no_root_binding(thread, tmp_path):
    from topdown_agent.workspace.paths import resolve_user_path

    store, _ = thread
    outside = tmp_path / "output.txt"
    ctx = replace(await context(store), elevated_paths=(str(outside),))
    resolved = await resolve_user_path(str(outside), ctx, purpose="create")
    assert resolved.host == outside
    assert resolved.where is None
    async with store.database.read() as conn, conn.execute("SELECT count(*) FROM roots WHERE kind='external'") as cur:
        assert (await cur.fetchone())[0] == 0


@pytest.mark.parametrize("location", ["credential", "other conversation"])
async def test_private_reads_are_refused_without_binding_an_external_root(thread, tmp_path, monkeypatch, location):
    store, root = thread
    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "sandbox")
    monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(tmp_path))
    outside = tmp_path / (".ssh" if location == "credential" else "other-thread")
    outside.mkdir()
    if location == "other conversation":
        await seed_thread(store, "other", outside)
    target = outside / "fixture.txt"
    target.write_text("private fixture")
    result = await tool(store, root, "read_file").ainvoke({"file_path": str(target)}, config=CONFIG)
    assert json.loads(result)["error_code"] == "PATH_OUT_OF_SCOPE"
    assert str(target) not in result
    async with store.database.read() as conn, conn.execute("SELECT count(*) FROM roots WHERE kind='external'") as cur:
        assert (await cur.fetchone())[0] == 0
