from pathlib import Path
import pytest
from topdown_agent.runtime.memory.path_scope import classify_path, Category


def _setup(tmp_path):
    mem = tmp_path / "sysmem"; mem.mkdir()
    ws = tmp_path / "ws"; (ws / ".msryzen" / "memory").mkdir(parents=True)
    (ws / "jobs").mkdir()
    return mem, ws


def test_global_memory(tmp_path):
    mem, ws = _setup(tmp_path)
    p = mem / "preferences.md"
    assert classify_path(str(p), workspace_root=str(ws), memory_root=mem) == Category.MEMORY_GLOBAL


def test_tool_knowledge_is_global(tmp_path):
    mem, ws = _setup(tmp_path)
    p = mem / "tool_knowledge" / "toppic.md"
    assert classify_path(str(p), workspace_root=str(ws), memory_root=mem) == Category.MEMORY_GLOBAL


def test_thread_project_memory(tmp_path):
    mem, ws = _setup(tmp_path)
    p = ws / ".msryzen" / "memory" / "x-ab12cd34.md"
    assert classify_path(str(p), workspace_root=str(ws), memory_root=mem) == Category.MEMORY_THREAD


def test_workspace_nonmemory(tmp_path):
    mem, ws = _setup(tmp_path)
    p = ws / "jobs" / "node1" / "out.txt"
    assert classify_path(str(p), workspace_root=str(ws), memory_root=mem) == Category.WORKSPACE_NONMEMORY


def test_out_of_scope_other_workspace(tmp_path):
    mem, ws = _setup(tmp_path)
    other = tmp_path / "other_ws" / ".td_memory" / "y.md"
    other.parent.mkdir(parents=True)
    assert classify_path(str(other), workspace_root=str(ws), memory_root=mem) == Category.OUT_OF_SCOPE


def test_out_of_scope_source(tmp_path):
    mem, ws = _setup(tmp_path)
    assert classify_path("/etc/passwd", workspace_root=str(ws), memory_root=mem) == Category.OUT_OF_SCOPE


def test_traversal_blocked(tmp_path):
    mem, ws = _setup(tmp_path)
    p = ws / ".td_memory" / ".." / ".." / "escape.md"
    assert classify_path(str(p), workspace_root=str(ws), memory_root=mem) == Category.OUT_OF_SCOPE


def test_no_workspace_only_global(tmp_path):
    mem, _ws = _setup(tmp_path)
    p = mem / "preferences.md"
    assert classify_path(str(p), workspace_root=None, memory_root=mem) == Category.MEMORY_GLOBAL
    assert classify_path("/anything/else", workspace_root=None, memory_root=mem) == Category.OUT_OF_SCOPE
