"""A failed session lookup keeps approvals and registration pending."""
from __future__ import annotations

import asyncio
import sqlite3

import pytest

from tests.agent.test_edit_workflow import TID, _edit, adapter  # noqa: F401
from tests.agent.tools.test_demo_toolpack_registry import draft, register, snapshot
from tests.helpers.state import make_thread_store, state_env
from topdown_agent.agent import goal
from topdown_agent.service import tool_settings


@pytest.fixture
def studio(tmp_path, monkeypatch):
    state_env(monkeypatch, tmp_path)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    return tmp_path


@pytest.mark.parametrize("error", [sqlite3.OperationalError, sqlite3.DatabaseError])
def test_ordinary_goal_waits_when_session_query_fails(studio, monkeypatch, error):
    created = goal.create("ordinary", "Synthetic objective")
    assert created["status"] == "active" and not created.get("demo")
    monkeypatch.setattr(goal, "load", lambda tid: created if tid == "ordinary" else None)
    monkeypatch.setattr(sqlite3, "connect", lambda *args, **kwargs: (_ for _ in ()).throw(error("database unavailable")))
    # rvExamples P0-6 / DEC-442: a read error leaves identity unknown and cannot approve a goal.
    assert goal.is_demo("ordinary") is None
    assert goal.review_ask("ordinary", "destructive", unsandboxed=False,
                           tool="file_delete", args={"file_path": "example.txt"},
                           workspace_root=str(studio)) == "decline"
    assert goal.review_ask("ordinary", "high_risk_auto", unsandboxed=False) is None


def test_missing_state_database_does_not_enable_demo_behavior(studio):
    goal.create("demo-session", "Synthetic objective", demo=True)
    assert not goal.is_demo("demo-session")
    assert goal.review_ask("demo-session", "destructive", unsandboxed=False,
                           tool="file_delete", args={"file_path": "example.txt"},
                           workspace_root=str(studio)) == "decline"


@pytest.mark.asyncio
@pytest.mark.parametrize("with_goal", [False, True])
async def test_demo_waits_during_session_query_failure(studio, monkeypatch, with_goal):
    workspace = studio / "demo-copy"
    workspace.mkdir()
    store = await make_thread_store(studio)
    try:
        await store.set_workspace("demo-session", str(workspace))
        await store.mark_demo("demo-session", str(workspace))
        loaded_goal = await asyncio.to_thread(goal.create, "demo-session", "Synthetic objective") if with_goal else None
        assert goal.is_demo("demo-session")
        global_root = tool_settings.registry_root()
        global_root.mkdir(parents=True)
        (global_root / "sentinel.txt").write_text("unchanged", encoding="utf-8")
        before = snapshot(global_root)
        draft(workspace, "local-pack", "Local pack")
        with monkeypatch.context() as patch:
            patch.setattr(sqlite3, "connect", lambda *args, **kwargs: (_ for _ in ()).throw(
                sqlite3.OperationalError("database is locked")))
            # rvExamples P0-6 / DEC-442: a read error selects local lookup and rejects registration.
            assert goal.is_demo("demo-session") is None
            assert tool_settings.session_registry_root(workspace) == workspace / ".msryzen/state/registry"
            result = await register({"demo-session": workspace}, "demo-session", "local-pack")
            assert result["ok"] is False and result["error_code"] == "PATH_OUT_OF_SCOPE"
            assert "identity" in result["message"]
            assert snapshot(global_root) == before
            patch.setattr(goal, "load", lambda tid: loaded_goal if tid == "demo-session" else None)
            assert goal.review_ask("demo-session", "high_risk_auto", unsandboxed=False) is None
            decision = goal.review_ask("demo-session", "destructive", unsandboxed=False,
                                       tool="file_delete", args={"file_path": "example.txt"},
                                       workspace_root=str(workspace))
            assert decision == ("decline" if with_goal else None)
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_second_lookup_failure_also_uses_ordinary_approval(studio, monkeypatch):
    workspace = studio / "demo-copy"
    workspace.mkdir()
    store = await make_thread_store(studio)
    try:
        await store.set_workspace("demo-session", str(workspace))
        await store.mark_demo("demo-session", str(workspace))
        await asyncio.to_thread(goal.create, "demo-session", "Synthetic objective")
        real_connect = sqlite3.connect
        calls = 0

        def first_only(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls > 2:
                raise sqlite3.OperationalError("database is locked")
            return real_connect(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(sqlite3, "connect", first_only)
            assert goal.review_ask("demo-session", "destructive", unsandboxed=False,
                                   tool="file_delete", args={"file_path": "example.txt"},
                                   workspace_root=str(workspace)) == "decline"
            assert calls >= 3
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_lookup_failure_does_not_auto_confirm_demo_manifest(adapter, studio, monkeypatch):
    store = await make_thread_store(studio)
    try:
        await store.set_workspace(TID, str(studio))
        await store.mark_demo(TID, str(studio))
        await asyncio.to_thread(goal.create, TID, "Synthetic objective", demo=True)
        with monkeypatch.context() as patch:
            patch.setattr(sqlite3, "connect", lambda *args, **kwargs: (_ for _ in ()).throw(
                sqlite3.OperationalError("database is locked")))
            result = await _edit(adapter, [{"op": "propose_samples", "name": "synthetic",
                                            "rows": [{"file": "one.mzML"}]}])
        assert result["ok"]
        record = result["data"]["applied"][0]
        assert record["status"] == "proposed" and not record.get("auto_confirmed_demo", False)
    finally:
        await store.close()
