from __future__ import annotations

import importlib
import json

import pytest
from fastapi.testclient import TestClient


def test_a_second_scheduler_is_rejected_before_goals_resume(tmp_path, monkeypatch):
    from topdown_agent.agent import goal, run_wake
    from topdown_agent.api import thread_delete
    from topdown_agent.api.demo_presets import DemoScheduler
    from topdown_agent.runtime import session_delete

    app_module = importlib.import_module("topdown_agent.api.app")
    root = tmp_path / "copies"
    config = tmp_path / "presets.json"
    config.write_text(json.dumps({"workspace_root": str(root), "presets": []}), encoding="utf-8")
    monkeypatch.setenv("STUDIO_DEMO_PRESETS", str(config))
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    monkeypatch.setenv("TOPDOWN_TOOL_DETECT", "0")
    resumed = []

    async def noop(*args, **kwargs):
        return 0

    async def goal_resume(*args, **kwargs):
        resumed.append(True)
        return 0

    monkeypatch.setattr(run_wake, "available", lambda: True)
    monkeypatch.setattr(run_wake, "_client", lambda: object())
    monkeypatch.setattr(run_wake, "resume", noop)
    monkeypatch.setattr(goal, "resume", goal_resume)
    monkeypatch.setattr(session_delete, "resume_pending", noop)
    monkeypatch.setattr(thread_delete, "default_services", lambda: object())
    monkeypatch.setattr(app_module, "reconcile_stale_runs", noop)
    monkeypatch.setattr(app_module, "_reconcile_requests", noop)
    first = DemoScheduler()
    first.claim(root, 4)
    try:
        with pytest.raises(RuntimeError, match="already active"):
            with TestClient(app_module.app):
                pass
        assert resumed == []
    finally:
        first.release()
    with TestClient(app_module.app) as client:
        assert client.get("/demo-presets").json() == {"presets": []}
        assert app_module.app.state.demo_scheduler.claimed_root == root.resolve()
        assert resumed == [True]
    first.claim(root, 4)
    first.release()


def test_existing_demo_capacity_is_restored_before_workers_resume(tmp_path, monkeypatch):
    from topdown_agent.agent import goal, run_wake
    from topdown_agent.api import thread_delete
    from topdown_agent.api.demo_presets import DemoScheduler
    from topdown_agent.runtime import session_delete

    app_module = importlib.import_module("topdown_agent.api.app")
    config = tmp_path / "presets.json"
    config.write_text(json.dumps({"workspace_root": str(tmp_path / "copies"), "presets": []}), encoding="utf-8")
    monkeypatch.setenv("STUDIO_DEMO_PRESETS", str(config))
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    monkeypatch.setenv("TOPDOWN_TOOL_DETECT", "0")
    order = []

    async def noop(*args, **kwargs):
        return 0

    async def restore(self):
        order.append("restore")

    async def reconcile_requests(*args, **kwargs):
        order.append("requests")

    async def wake_resume(*args, **kwargs):
        order.append("wake")

    async def goal_resume(*args, **kwargs):
        order.append("goal")

    monkeypatch.setattr(DemoScheduler, "restore", restore)
    monkeypatch.setattr(run_wake, "available", lambda: True)
    monkeypatch.setattr(run_wake, "_client", lambda: object())
    monkeypatch.setattr(run_wake, "resume", wake_resume)
    monkeypatch.setattr(goal, "resume", goal_resume)
    monkeypatch.setattr(session_delete, "resume_pending", noop)
    monkeypatch.setattr(thread_delete, "default_services", lambda: object())
    monkeypatch.setattr(app_module, "reconcile_stale_runs", noop)
    monkeypatch.setattr(app_module, "_reconcile_requests", reconcile_requests)
    with TestClient(app_module.app):
        assert order == ["restore", "requests", "wake", "goal"]
