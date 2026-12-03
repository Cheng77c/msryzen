"""The app's lifespan takes up undelivered reports and stops their workers (D152).

A report promised by a run_workflow receipt is a file beside jobs.db; the next
backend start has to resume it and the stop has to end the workers (their
files stay). Outside a LangGraph server nothing can start a run, so neither
happens there.
"""
from __future__ import annotations

from typing import Any

import pytest

from topdown_agent.agent import run_wake


def _record(monkeypatch: pytest.MonkeyPatch, *, available: bool) -> list[Any]:
    calls: list[Any] = []

    async def _resume(get_store: Any, client: Any = None) -> int:
        calls.append(("resume", get_store()))
        return 0

    async def _shutdown() -> None:
        calls.append(("shutdown",))

    monkeypatch.setattr(run_wake, "available", lambda: available)
    monkeypatch.setattr(run_wake, "resume", _resume)
    monkeypatch.setattr(run_wake, "shutdown", _shutdown)
    return calls


@pytest.fixture
def _jm(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> Any:
    from types import SimpleNamespace

    from topdown_agent.api.deps import clear_job_manager, set_job_manager

    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    jm = SimpleNamespace(_store=object())
    set_job_manager(jm)
    yield jm
    clear_job_manager()


def test_the_lifespan_resumes_and_stops_the_report_workers(
    monkeypatch: pytest.MonkeyPatch, _jm: Any,
) -> None:
    from fastapi.testclient import TestClient

    from topdown_agent.api.app import app

    calls = _record(monkeypatch, available=True)
    with TestClient(app):
        assert calls == [("resume", _jm._store)]
    assert calls[-1] == ("shutdown",)


def test_outside_a_langgraph_server_nothing_is_resumed(
    monkeypatch: pytest.MonkeyPatch, _jm: Any,
) -> None:
    from fastapi.testclient import TestClient

    from topdown_agent.api.app import app

    calls = _record(monkeypatch, available=False)
    with TestClient(app):
        assert calls == []
