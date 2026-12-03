"""Per-thread workspace isolation for the file-system tools.

Verifies that the custom file tools (replacing FileManagementToolkit)
honour the workspace configured in ThreadStore for each thread_id, and
that writes + reads stay confined to that workspace.
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from tests.helpers.state import make_thread_store
from tests.service._toolyaml import write_tool_yaml
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import build_agent_tools
from topdown_agent.runtime.thread_store import ThreadStore
from topdown_agent.workspace import WorkspaceResolver


@pytest.fixture
async def stores(tmp_path: Path) -> tuple[ThreadStore, WorkspaceResolver]:
    store = await make_thread_store(tmp_path)
    yield store, WorkspaceResolver(store)
    await store.close()


def _get_tool(tools, name: str):
    for t in tools:
        if t.name == name:
            return t
    raise AssertionError(f"tool {name!r} not found")


def _make_adapter(workspace_root: Path, resolver: WorkspaceResolver | None) -> AgentAdapter:
    workspace_root.mkdir(parents=True, exist_ok=True)
    return AgentAdapter(
        job_manager=Mock(),
        tool_service=Mock(),
        workspace_root=workspace_root,
        resolver=resolver,
    )


@pytest.mark.asyncio
async def test_per_thread_isolation(tmp_path: Path, stores):
    """Two threads with distinct workspaces see only their own files."""
    store, resolver = stores
    ws_alice = tmp_path / "alice"
    ws_bob = tmp_path / "bob"
    ws_alice.mkdir()
    ws_bob.mkdir()
    (ws_alice / "notes.txt").write_text("alice-only")
    (ws_bob / "diary.md").write_text("bob-only")

    await store.set_workspace("alice:s1", str(ws_alice))
    await store.set_workspace("bob:s1", str(ws_bob))

    adapter = _make_adapter(tmp_path / "legacy_root", resolver)
    tools = build_agent_tools(adapter)
    list_dir = _get_tool(tools, "list_directory")

    alice_out = await list_dir.ainvoke(
        {"dir_path": "."},
        config={"configurable": {"thread_id": "alice:s1"}},
    )
    assert "notes.txt" in alice_out
    assert "diary.md" not in alice_out

    bob_out = await list_dir.ainvoke(
        {"dir_path": "."},
        config={"configurable": {"thread_id": "bob:s1"}},
    )
    assert "diary.md" in bob_out
    assert "notes.txt" not in bob_out


@pytest.mark.asyncio
async def test_write_stays_within_workspace(tmp_path: Path, stores):
    """write_file refuses absolute paths that escape the workspace."""
    store, resolver = stores
    ws = tmp_path / "ws"
    ws.mkdir()
    await store.set_workspace("t1", str(ws))

    adapter = _make_adapter(tmp_path / "legacy_root", resolver)
    tools = build_agent_tools(adapter)
    write = _get_tool(tools, "write_file")

    # legitimate write
    ok = await write.ainvoke(
        {"file_path": "hello.txt", "text": "hi"},
        config={"configurable": {"thread_id": "t1"}},
    )
    assert "File written successfully" in ok
    assert (ws / "hello.txt").read_text() == "hi"

    # escape attempt via absolute path
    escape = tmp_path / "outside.txt"
    denied = await write.ainvoke(
        {"file_path": str(escape), "text": "nope"},
        config={"configurable": {"thread_id": "t1"}},
    )
    denied = json.loads(denied)
    assert denied["error_code"] == "PATH_OUT_OF_SCOPE", denied
    assert "outside workspace" in denied["message"].lower()
    assert not escape.exists()


@pytest.mark.asyncio
async def test_read_outside_the_workspace_needs_no_grant(tmp_path: Path, stores):
    """Reading a file outside the workspace is allowed without registering it (L9 §3.2)."""
    store, resolver = stores
    ws = tmp_path / "ws"
    ws.mkdir()
    external = tmp_path / "shared.fa"
    external.write_text(">ref\nACDE")

    await store.set_workspace("t1", str(ws))

    adapter = _make_adapter(tmp_path / "legacy_root", resolver)
    read = _get_tool(build_agent_tools(adapter), "read_file")

    out = await read.ainvoke(
        {"file_path": str(external)},
        config={"configurable": {"thread_id": "t1"}},
    )
    # Output is now line-numbered (cat -n style), so check content + numbering.
    assert ">ref" in out and "ACDE" in out
    assert out.startswith("     1\t")


@pytest.mark.asyncio
async def test_read_offset_limit_windows_file(tmp_path: Path, stores):
    """read_file returns only the [offset, offset+limit) line window."""
    store, resolver = stores
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "log.txt").write_text("\n".join(f"line-{i}" for i in range(1, 11)))
    await store.set_workspace("t1", str(ws))

    adapter = _make_adapter(tmp_path / "legacy_root", resolver)
    read = _get_tool(build_agent_tools(adapter), "read_file")
    cfg = {"configurable": {"thread_id": "t1"}}

    out = await read.ainvoke({"file_path": "log.txt", "offset": 3, "limit": 2}, config=cfg)
    assert "line-3" in out and "line-4" in out
    assert "line-2" not in out and "line-5" not in out
    # A continuation hint pointing at the next unread line.
    assert "offset=5" in out


@pytest.mark.asyncio
async def test_read_truncates_pathological_long_line(tmp_path: Path, stores):
    """A single huge line (minified JSON / base64) is truncated, never dumped whole."""
    store, resolver = stores
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "big.json").write_text("x" * 50_000)
    await store.set_workspace("t1", str(ws))

    adapter = _make_adapter(tmp_path / "legacy_root", resolver)
    read = _get_tool(build_agent_tools(adapter), "read_file")

    out = await read.ainvoke(
        {"file_path": "big.json"},
        config={"configurable": {"thread_id": "t1"}},
    )
    assert "line truncated" in out
    assert len(out) < 10_000  # bounded, not the full 50 KB


@pytest.mark.asyncio
async def test_rejects_missing_thread_workspace_without_resolver(tmp_path: Path):
    """Listing requires a selected workspace."""
    legacy_root = tmp_path / "legacy"
    legacy_root.mkdir()
    (legacy_root / "readme.md").write_text("legacy")

    adapter = _make_adapter(legacy_root, resolver=None)
    list_dir = _get_tool(build_agent_tools(adapter), "list_directory")

    out = await list_dir.ainvoke({"dir_path": "."})
    assert json.loads(out)["error_code"] == "WORKSPACE_NOT_SELECTED"


@pytest.mark.asyncio
async def test_thread_without_workspace_is_rejected(tmp_path: Path, stores):
    """Direct the conversation to select its workspace before listing files."""
    store, resolver = stores
    legacy_root = tmp_path / "legacy"
    legacy_root.mkdir()
    (legacy_root / "default.txt").write_text("x")

    adapter = _make_adapter(legacy_root, resolver)
    list_dir = _get_tool(build_agent_tools(adapter), "list_directory")

    out = await list_dir.ainvoke(
        {"dir_path": "."},
        config={"configurable": {"thread_id": "unknown-thread"}},
    )
    assert json.loads(out)["error_code"] == "WORKSPACE_NOT_SELECTED"


@pytest.mark.asyncio
async def test_file_search_glob(tmp_path: Path, stores):
    store, resolver = stores
    ws = tmp_path / "ws"
    (ws / "a").mkdir(parents=True)
    (ws / "a" / "x.mzML").write_text("")
    (ws / "a" / "y.txt").write_text("")
    (ws / "b.mzML").write_text("")
    await store.set_workspace("t1", str(ws))

    adapter = _make_adapter(tmp_path / "legacy_root", resolver)
    search = _get_tool(build_agent_tools(adapter), "file_search")

    out = await search.ainvoke(
        {"dir_path": ".", "pattern": "*.mzML"},
        config={"configurable": {"thread_id": "t1"}},
    )
    lines = set(out.splitlines())
    assert "a/x.mzML" in lines or "a\\x.mzML" in lines
    assert "b.mzML" in lines
    assert "a/y.txt" not in lines and "a\\y.txt" not in lines


@pytest.mark.asyncio
async def test_copy_and_move_within_workspace(tmp_path: Path, stores):
    store, resolver = stores
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "src.txt").write_text("payload")
    await store.set_workspace("t1", str(ws))

    adapter = _make_adapter(tmp_path / "legacy_root", resolver)
    tools = build_agent_tools(adapter)
    copy = _get_tool(tools, "copy_file")
    move = _get_tool(tools, "move_file")

    cfg = {"configurable": {"thread_id": "t1"}}

    out = await copy.ainvoke(
        {"source_path": "src.txt", "destination_path": "backup/src.txt"}, config=cfg
    )
    assert "Copied" in out
    assert (ws / "backup" / "src.txt").read_text() == "payload"

    out = await move.ainvoke(
        {"source_path": "backup/src.txt", "destination_path": "archive/src.txt"},
        config=cfg,
    )
    assert "Moved" in out
    assert (ws / "archive" / "src.txt").read_text() == "payload"
    assert not (ws / "backup" / "src.txt").exists()


@pytest.mark.asyncio
async def test_file_delete(tmp_path: Path, stores):
    store, resolver = stores
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "doomed.txt").write_text("x")
    await store.set_workspace("t1", str(ws))

    adapter = _make_adapter(tmp_path / "legacy_root", resolver)
    delete = _get_tool(build_agent_tools(adapter), "file_delete")

    out = await delete.ainvoke(
        {"file_path": "doomed.txt"},
        config={"configurable": {"thread_id": "t1"}},
    )
    assert "Deleted" in out
    assert not (ws / "doomed.txt").exists()


@pytest.mark.asyncio
async def test_file_delete_removes_a_directory_tree(tmp_path: Path, stores):
    """B10：集成卡片要求注册后删掉 `toolpacks/<name>/`，而 `file_delete` 只会
    `unlink()`，对目录抛 `Is a directory`——agent 只好另外申请一次 bash rmdir。"""
    store, resolver = stores
    ws = tmp_path / "ws"
    (ws / ".msryzen" / "toolpacks" / "msgfplus" / "scripts").mkdir(parents=True)
    write_tool_yaml(ws / ".msryzen" / "toolpacks" / "msgfplus", "name: msgfplus\n")
    (ws / ".msryzen" / "toolpacks" / "msgfplus" / "scripts" / "run.sh").write_text("echo\n")
    (ws / "keep.txt").write_text("x")
    await store.set_workspace("t1", str(ws))

    adapter = _make_adapter(tmp_path / "legacy_root", resolver)
    delete = _get_tool(build_agent_tools(adapter), "file_delete")

    out = await delete.ainvoke(
        {"file_path": ".msryzen/toolpacks/msgfplus"},
        config={"configurable": {"thread_id": "t1"}},
    )

    assert "Deleted" in out, out
    assert not (ws / ".msryzen" / "toolpacks" / "msgfplus").exists()
    assert (ws / "keep.txt").exists()


@pytest.mark.asyncio
async def test_file_delete_refuses_the_workspace_root(tmp_path: Path, stores):
    store, resolver = stores
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "keep.txt").write_text("x")
    await store.set_workspace("t1", str(ws))

    adapter = _make_adapter(tmp_path / "legacy_root", resolver)
    delete = _get_tool(build_agent_tools(adapter), "file_delete")

    out = await delete.ainvoke(
        {"file_path": "."},
        config={"configurable": {"thread_id": "t1"}},
    )

    assert json.loads(out)["error_code"] == "INVALID_ARGUMENT", out
    assert (ws / "keep.txt").exists()


@pytest.mark.asyncio
async def test_receipts_show_outside_paths_absolute_and_workspace_paths_relative(tmp_path: Path, stores):
    """L9 §5.1: a file outside the workspace is shown by its absolute path, one inside by its
    workspace-relative path."""
    store, resolver = stores
    ws = tmp_path / "ws"
    (ws / "sub").mkdir(parents=True)
    (ws / "sub" / "a.txt").write_text("x")
    ext = tmp_path / "ext"
    ext.mkdir()
    (ext / "b.txt").write_text("y")
    await store.set_workspace("t1", str(ws))
    search = _get_tool(build_agent_tools(_make_adapter(ws, resolver)), "file_search")
    cfg = {"configurable": {"thread_id": "t1"}}
    inside = await search.ainvoke({"pattern": "*.txt"}, config=cfg)
    outside = await search.ainvoke({"pattern": "*.txt", "dir_path": str(ext)}, config=cfg)
    assert inside.splitlines()[0] == "sub/a.txt"
    assert outside.splitlines()[0] == str(ext.resolve() / "b.txt")
