"""DEC-016 item 3: the resume of interrupted deletions runs in the lifespan BEFORE
goal.resume and run_wake.resume, so that those skip the conversations being deleted."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from topdown_agent.agent import goal as goal_mode, run_wake
from topdown_agent.api import thread_delete
from topdown_agent.runtime import session_delete


def test_deletion_resume_comes_before_goal_and_run_wake_resume(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from topdown_agent.api.app import app
    from topdown_agent.api.deps import clear_job_manager, set_job_manager

    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    set_job_manager(SimpleNamespace(_store=object()))
    order: list[str] = []

    async def deletions(sv, **kw):
        order.append("deletions")
        return []

    async def wake_resume(get_store, client=None):
        order.append("run_wake")
        return 0

    async def goal_resume(client=None):
        order.append("goal")
        return 0

    async def noop():
        return None
    monkeypatch.setattr(thread_delete, "default_services", lambda: object())
    monkeypatch.setattr(session_delete, "resume_pending", deletions)
    monkeypatch.setattr(run_wake, "available", lambda: True)
    monkeypatch.setattr(run_wake, "resume", wake_resume)
    monkeypatch.setattr(run_wake, "shutdown", noop)
    monkeypatch.setattr(goal_mode, "resume", goal_resume)
    monkeypatch.setattr(goal_mode, "shutdown", noop)
    try:
        with TestClient(app):
            assert order == ["deletions", "run_wake", "goal"]
    finally:
        clear_job_manager()
