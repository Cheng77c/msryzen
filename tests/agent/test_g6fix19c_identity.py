import sqlite3
from pathlib import Path

import pytest

from tests.agent.tools.test_demo_toolpack_registry import draft, register
from topdown_agent.agent import goal
from topdown_agent.db.bootstrap import data_dir_of
from topdown_agent.runtime import demo_sessions
from topdown_agent.service import sandbox, tool_settings, user_packs


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["missing_database", "missing_table"])
async def test_absent_demo_identity_keeps_ordinary_behavior(tmp_path, monkeypatch, state):
    studio = tmp_path / "studio"
    workspace = tmp_path / "workspace"
    database = data_dir_of(studio) / "jobs.db"
    database.parent.mkdir(parents=True)
    workspace.mkdir()
    monkeypatch.setenv("STUDIO_WORKSPACE", str(studio))
    monkeypatch.delenv("STUDIO_STATE_DIR", raising=False)
    if state == "missing_table":
        with sqlite3.connect(database) as connection:
            connection.execute("CREATE TABLE unrelated (id INTEGER)")
    monkeypatch.setattr(
        goal, "load",
        lambda tid: {"goal_id": "g", "thread_id": tid, "status": goal.ACTIVE} if tid == "ordinary" else None,
    )
    assert goal.is_demo("ordinary") is False
    assert demo_sessions._find("demo.thread_id", "ordinary") is None
    assert demo_sessions.workspace_for_thread("ordinary") is None
    assert demo_sessions.is_demo_workspace(workspace) is False
    assert goal.review_ask("ordinary", "high_risk_auto", unsandboxed=False) == "approve"
    shared = str(tmp_path / "shared-packages")
    assert sandbox.session_package_dir(str(workspace), shared) == shared
    assert tool_settings.session_registry_root(workspace) is None

    monkeypatch.setattr(user_packs, "startup_probe", lambda *args: {
        "ran": True, "ok": False, "output": "synthetic", "command": ["synthetic"], "exit_code": 1,
    })
    draft(workspace, "ordinary-pack", "Ordinary pack")
    result = await register({"ordinary": workspace}, "ordinary", "ordinary-pack")
    assert result["ok"], result
    assert (tool_settings.user_packs_dir() / "ordinary-pack").is_dir()

    if state == "missing_table":
        with sqlite3.connect(database) as connection:
            connection.execute("CREATE TABLE demo_sessions (thread_id TEXT, workspace_root TEXT)")
            connection.execute("INSERT INTO demo_sessions VALUES (?, ?)", ("ordinary", str(workspace)))
        assert goal.is_demo("ordinary") is True
        with pytest.raises(sqlite3.OperationalError, match="no such table: threads"):
            demo_sessions.workspace_for_thread("ordinary")
        assert demo_sessions.is_demo_workspace(workspace) is None
        assert goal.review_ask("ordinary", "high_risk_auto", unsandboxed=False,
                               workspace_root=str(workspace)) is None
        assert sandbox.session_package_dir(str(workspace), shared) == str(workspace / ".studio-packages")
        assert tool_settings.session_registry_root(workspace) == workspace / ".msryzen/state/registry"
        draft(workspace, "another-pack", "Another pack")
        result = await register({"ordinary": workspace}, "ordinary", "another-pack")
        assert result["ok"] is False and "unavailable" in result["message"]
        assert not (tool_settings.user_packs_dir() / "another-pack").exists()

    database.write_bytes(b"synthetic non-SQLite data")
    assert goal.is_demo("ordinary") is None
    with pytest.raises(sqlite3.DatabaseError):
        demo_sessions.workspace_for_thread("ordinary")
    assert demo_sessions.is_demo_workspace(workspace) is None
    assert goal.review_ask("ordinary", "high_risk_auto", unsandboxed=False) is None
    assert sandbox.session_package_dir(str(workspace), shared) == str(workspace / ".studio-packages")
    assert tool_settings.session_registry_root(workspace) == workspace / ".msryzen/state/registry"

    original_stat = Path.stat
    blocked = data_dir_of(studio / "blocked") / "jobs.db"

    def blocked_stat(path, *args, **kwargs):
        if path == blocked:
            raise PermissionError("synthetic database access failure")
        return original_stat(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setenv("STUDIO_STATE_DIR", str(studio / "blocked"))
        patch.setattr(Path, "stat", blocked_stat)
        assert goal.is_demo("ordinary") is None
        assert demo_sessions.is_demo_workspace(workspace) is None
        assert goal.review_ask("ordinary", "high_risk_auto", unsandboxed=False) is None
