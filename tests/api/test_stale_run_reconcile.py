"""A run a killed process left as ``running`` is interrupted at startup (GOAL-1).

The in-memory runtime never finishes such a run: a goal waiting on it hangs and
every later run on the thread queues behind it. The lifespan interrupts the old
ones before goals and reports are resumed; a failure on one thread must not stop
the others or the start.
"""
from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any

import pytest

from topdown_agent.agent import run_wake
from topdown_agent.api.app import reconcile_stale_runs

BOOT = 1_000_000.0


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


class _Client:
    def __init__(self, runs: dict[str, list[dict]], *, boom: set[str] = frozenset(),
                 search_fails: bool = False) -> None:
        self.cancelled: list[tuple[str, str, str]] = []
        self.listed: list[tuple[str, str]] = []
        self.settled: list[str] = []

        async def search(**kw: Any) -> list[dict]:
            assert kw.get("status") == "busy"
            if search_fails:
                raise RuntimeError("down")
            return [{"thread_id": t} for t in runs]

        async def lst(tid: str, **kw: Any) -> list[dict]:
            self.listed.append((tid, kw.get("status")))
            if tid in boom:
                raise RuntimeError("bad thread")
            return [r for r in runs[tid] if r["status"] == kw.get("status")]

        async def cancel(tid: str, rid: str, action: str = "") -> None:
            self.cancelled.append((tid, rid, action))
            for r in runs[tid]:
                if r["run_id"] == rid:
                    r["status"] = "interrupted"

        async def update_state(tid: str, values: Any) -> None:
            assert values is None
            self.settled.append(tid)

        self.threads = SimpleNamespace(search=search, update_state=update_state)
        self.runs = SimpleNamespace(list=lst, cancel=cancel)


@pytest.mark.asyncio
async def test_only_running_runs_from_before_this_boot_are_interrupted() -> None:
    c = _Client({"t1": [
        {"run_id": "old", "status": "running", "created_at": _iso(BOOT - 60)},
        {"run_id": "new", "status": "running", "created_at": _iso(BOOT + 1)},
        {"run_id": "queued", "status": "pending", "created_at": _iso(BOOT - 60)},
    ]})
    assert await reconcile_stale_runs(c, BOOT) == 1
    assert c.cancelled == [("t1", "old", "interrupt")]


@pytest.mark.asyncio
async def test_a_thread_left_with_no_active_run_stops_being_busy() -> None:
    c = _Client({"t1": [{"run_id": "old", "status": "running", "created_at": _iso(BOOT - 60)}]})
    assert await reconcile_stale_runs(c, BOOT) == 1
    assert c.settled == ["t1"]


@pytest.mark.asyncio
@pytest.mark.parametrize("other", ["running", "pending"])
async def test_a_thread_with_another_active_run_is_left_alone(other: str) -> None:
    c = _Client({"t1": [
        {"run_id": "old", "status": "running", "created_at": _iso(BOOT - 60)},
        {"run_id": "live", "status": other, "created_at": _iso(BOOT + 1)},
    ]})
    assert await reconcile_stale_runs(c, BOOT) == 1
    assert c.settled == []


@pytest.mark.asyncio
async def test_one_bad_thread_or_a_failed_listing_does_not_stop_the_rest() -> None:
    ok = {"run_id": "r", "status": "running", "created_at": _iso(BOOT - 5)}
    c = _Client({"bad": [ok], "good": [ok]}, boom={"bad"})
    assert await reconcile_stale_runs(c, BOOT) == 1
    assert c.cancelled == [("good", "r", "interrupt")]
    assert await reconcile_stale_runs(_Client({}, search_fails=True), BOOT) == 0


def _lifespan_calls(monkeypatch: pytest.MonkeyPatch, tmp_path: Any, *, postgres: bool) -> list:
    import langgraph_api.feature_flags as ff
    from topdown_agent.agent import goal as goal_mode
    from topdown_agent.api.deps import set_job_manager

    import sys

    app_mod = sys.modules["topdown_agent.api.app"]  # the package's `app` is the FastAPI object
    calls: list = []

    async def _reconcile(client: Any, boot_ts: float) -> int:
        calls.append("reconcile")
        return 0

    async def _resume(*a: Any, **k: Any) -> int:
        calls.append("run_wake.resume")
        return 0

    async def _goal_resume(*a: Any, **k: Any) -> int:
        calls.append("goal.resume")
        return 0

    async def _noop() -> None:
        return None

    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    set_job_manager(SimpleNamespace(_store=object()))
    monkeypatch.setattr(ff, "IS_POSTGRES_BACKEND", postgres)
    monkeypatch.setattr(app_mod, "reconcile_stale_runs", _reconcile)
    monkeypatch.setattr(run_wake, "available", lambda: True)
    monkeypatch.setattr(run_wake, "resume", _resume)
    monkeypatch.setattr(run_wake, "shutdown", _noop)
    monkeypatch.setattr(run_wake, "_client", lambda: object())
    monkeypatch.setattr(goal_mode, "resume", _goal_resume)
    monkeypatch.setattr(goal_mode, "shutdown", _noop)
    return calls


def test_the_lifespan_reconciles_before_reports_and_goals_resume(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any,
) -> None:
    from fastapi.testclient import TestClient

    from topdown_agent.api.app import app
    from topdown_agent.api.deps import clear_job_manager

    calls = _lifespan_calls(monkeypatch, tmp_path, postgres=False)
    try:
        with TestClient(app):
            assert calls == ["reconcile", "run_wake.resume", "goal.resume"]
    finally:
        clear_job_manager()


def test_the_postgres_runtime_is_left_to_its_own_sweep(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any,
) -> None:
    from fastapi.testclient import TestClient

    from topdown_agent.api.app import app
    from topdown_agent.api.deps import clear_job_manager

    calls = _lifespan_calls(monkeypatch, tmp_path, postgres=True)
    try:
        with TestClient(app):
            assert calls == ["run_wake.resume", "goal.resume"]
    finally:
        clear_job_manager()
