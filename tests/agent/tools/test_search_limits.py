"""Traversal must stop while visiting entries, including a zero-hit search."""
import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from topdown_agent.agent.tools import file_ops as fo


async def search_tool(root, file_workspace):
    adapter = SimpleNamespace(_workspace_root=root)
    config = await file_workspace(adapter)
    return next(t for t in fo.build_file_tools(adapter) if t.name == "file_search").with_config(config)


@pytest.mark.parametrize("pattern", ["*", "*.absent"])
async def test_search_limits_actual_visits(tmp_path, monkeypatch, pattern, file_workspace):
    for i in range(80):
        (tmp_path / f"entry-{i}.txt").write_text("data")
    visits = []
    original = Path.rglob

    def counted(path, pattern):
        for p in original(path, pattern):
            visits.append(p)
            yield p

    monkeypatch.setattr(Path, "rglob", counted)
    monkeypatch.setattr(fo, "_FILE_SEARCH_MAX_MATCHES", 5, raising=False)
    result = await (await search_tool(tmp_path, file_workspace)).ainvoke({"pattern": pattern})
    assert "stop_reason=" in result, "the tool must explain traversal completeness"
    assert len(visits) <= 5, "the result cap must bound traversal itself"


async def test_search_prunes_sensitive_subtrees_inside_workspace(tmp_path, file_workspace):
    secret = tmp_path / ".env-private"
    secret.mkdir()
    (secret / "ordinary.txt").write_text("data")
    (tmp_path / "visible.txt").write_text("data")
    result = await (await search_tool(tmp_path, file_workspace)).ainvoke({"pattern": "*"})
    assert "visible.txt" in result
    assert ".env-private" not in result


async def test_search_outside_workspace_applies_file_read_policy(tmp_path, file_workspace):
    workspace = tmp_path / "workspace"; workspace.mkdir()
    outside = tmp_path / "outside"; outside.mkdir()
    (outside / "visible.txt").write_text("data")
    (outside / "private.key").write_text("synthetic key")
    private = outside / ".config" / "gh"; private.mkdir(parents=True)
    (private / "settings.txt").write_text("synthetic settings")
    memory = outside / ".td_memory"; memory.mkdir()
    (memory / "note.txt").write_text("synthetic memory")
    result = await (await search_tool(workspace, file_workspace)).ainvoke({"dir_path": str(outside), "pattern": "*"})
    assert "visible.txt" in result
    assert all(text not in result for text in ("private.key", "settings.txt", "note.txt"))
    assert "stop_reason=unreadable" in result


async def test_search_initialisation_does_not_touch_the_search_mount(tmp_path, monkeypatch, file_workspace):
    (tmp_path / "visible.txt").write_text("data")
    def unexpected(*args, **kwargs):
        raise AssertionError("search must leave workspace stat/mkdir to its owned scan process")
    monkeypatch.setattr(fo, "Workspace", unexpected)
    result = await (await search_tool(tmp_path, file_workspace)).ainvoke({"pattern": "*"})
    assert "visible.txt" in result


async def test_search_policy_does_not_resolve_mounts_before_owned_worker(tmp_path, monkeypatch, file_workspace):
    from topdown_agent.service import sandbox
    (tmp_path / "visible.txt").write_text("data")
    def unexpected(*args, **kwargs):
        raise AssertionError("deny-root realpath must also run inside the owned search worker")
    monkeypatch.setattr(sandbox, "_expand_deny_read", unexpected)
    result = await (await search_tool(tmp_path, file_workspace)).ainvoke({"pattern": "*"})
    assert "visible.txt" in result


async def test_search_rendering_does_not_resolve_returned_paths(tmp_path, monkeypatch, file_workspace):
    (tmp_path / "visible.txt").write_text("data")
    resolve = Path.resolve
    def guarded(path, *args, **kwargs):
        if path == tmp_path / "visible.txt":
            raise AssertionError("returned paths must not be resolved again")
        return resolve(path, *args, **kwargs)
    monkeypatch.setattr(Path, "resolve", guarded)
    result = await (await search_tool(tmp_path, file_workspace)).ainvoke({"pattern": "*"})
    assert "visible.txt" in result


async def test_search_uses_selected_location_without_workspace_hydration(tmp_path, monkeypatch, file_workspace):
    from topdown_agent.agent.adapter import AgentAdapter
    selected = tmp_path / "selected"
    selected.mkdir()
    (selected / "visible.txt").write_text("data")
    adapter = AgentAdapter.__new__(AgentAdapter)
    adapter._workspace_root = tmp_path
    config = await file_workspace(adapter, workspace=selected)

    async def unexpected(*args, **kwargs):
        raise AssertionError("search must not construct a Workspace")

    monkeypatch.setattr(adapter._resolver, "for_thread", unexpected)
    tool = next(t for t in fo.build_file_tools(adapter) if t.name == "file_search")
    result = await tool.ainvoke({"pattern": "*"}, config=config)
    assert "visible.txt" in result and "selected/visible.txt" not in result
