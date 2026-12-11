"""Regression tests for JobManager.cancel_group preparing wait under Windows timer resolution."""
from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.runtime import run_table
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore

_WIN_TICK_RESOLUTION_S = 0.015625
_THREAD_ID = "th-prep"


class _LoopClockProxy:
    """Delegate loop calls to the real loop while exposing a controllable monotonic clock."""

    def __init__(self, real_loop: asyncio.AbstractEventLoop, start: float) -> None:
        self._real = real_loop
        self.now = start

    def time(self) -> float:
        return self.now

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)


async def _seed_needs_decision(tmp_path: Path, run_id: str, group_id: str) -> tuple[Any, JobManager]:
    store = await make_job_store(tmp_path)
    await seed_thread(store, _THREAD_ID)
    await store.create_run(
        run_id=run_id,
        thread_id=_THREAD_ID,
        panel="bottom-up",
        tab_id="tab-1",
        job_group_id=group_id,
        plan={},
    )
    await store.transition_run(run_id=run_id, to=run_table.RUNNING, expect=run_table.QUEUED)
    await store.transition_run(
        run_id=run_id, to=run_table.NEEDS_DECISION, expect=run_table.RUNNING,
    )
    jm = JobManager(
        service=SimpleNamespace(),
        workspace_root=tmp_path,
        store=store,
        lineage_store=LineageStore(),
    )
    return store, jm


def _lose_cas_to_running(store: Any, run_id: str) -> None:
    orig_transition = store.transition_run

    async def fake_transition(**kwargs: Any) -> bool:
        if (
            kwargs.get("run_id") == run_id
            and kwargs.get("to") == run_table.CANCELLED
            and kwargs.get("expect") == run_table.NEEDS_DECISION
        ):
            await orig_transition(
                run_id=run_id,
                to=run_table.RUNNING,
                expect=run_table.NEEDS_DECISION,
            )
            return False
        return await orig_transition(**kwargs)

    store.transition_run = fake_transition


@pytest.mark.asyncio
async def test_cancel_group_waits_for_preparing_task_under_windows_clock_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Delays below 15.625ms collapse to 0ms on a busy Windows loop; the wait must still catch the task."""
    store, jm = await _seed_needs_decision(tmp_path, "r-prep", "g-prep")
    orig_sleep = asyncio.sleep
    runner_task: asyncio.Task[None] | None = None
    observed_delays: list[float] = []
    wait_entered = asyncio.Event()
    jm.pipeline_tables.preparing.add("r-prep")
    _lose_cas_to_running(store, "r-prep")

    async def busy_windows_sleep(delay: float, result: Any = None) -> Any:
        if delay > 0:
            observed_delays.append(delay)
            wait_entered.set()
        if 0 < delay < _WIN_TICK_RESOLUTION_S:
            return await orig_sleep(0, result)
        return await orig_sleep(delay, result)

    async def delayed_decision_launch() -> None:
        nonlocal runner_task
        await wait_entered.wait()
        for _ in range(60):
            await orig_sleep(0)
        runner_task = asyncio.create_task(orig_sleep(30))
        jm.pipeline_tables.tasks["g-prep"] = runner_task
        jm.pipeline_tables.preparing.discard("r-prep")

    launcher = asyncio.create_task(delayed_decision_launch())
    try:
        monkeypatch.setattr(asyncio, "sleep", busy_windows_sleep)
        result = await jm.cancel_group("g-prep", reason="user", grace=0.2)
        await launcher
        assert runner_task is not None
        assert result["task_cancelled"] is True
        assert runner_task.cancelled()
        assert observed_delays and all(d >= _WIN_TICK_RESOLUTION_S for d in observed_delays)
    finally:
        monkeypatch.undo()
        for t in (launcher, runner_task):
            if t is not None and not t.done():
                t.cancel()
        await asyncio.gather(*(t for t in (launcher, runner_task) if t is not None), return_exceptions=True)
        await store.close()


@pytest.mark.asyncio
async def test_cancel_group_preparing_wait_bounds_by_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When a preparing run never registers a task, the wait stops once the monotonic deadline elapses."""
    store, jm = await _seed_needs_decision(tmp_path, "r-stuck", "g-stuck")
    orig_sleep = asyncio.sleep
    real_loop = asyncio.get_running_loop()
    clock_loop = _LoopClockProxy(real_loop, real_loop.time())
    observed_delays: list[float] = []
    jm.pipeline_tables.preparing.add("r-stuck")
    _lose_cas_to_running(store, "r-stuck")

    async def fake_sleep(delay: float, result: Any = None) -> Any:
        if delay > 0:
            observed_delays.append(delay)
            clock_loop.now += delay
        return await orig_sleep(0, result)

    try:
        monkeypatch.setattr(asyncio, "get_running_loop", lambda: clock_loop)
        monkeypatch.setattr(asyncio, "sleep", fake_sleep)
        result = await jm.cancel_group("g-stuck", reason="user", grace=0.1)
        assert result["found"] is True
        assert result["task_cancelled"] is False
        assert observed_delays and all(d >= _WIN_TICK_RESOLUTION_S for d in observed_delays)
        assert len(observed_delays) <= 30
    finally:
        monkeypatch.undo()
        jm.pipeline_tables.preparing.discard("r-stuck")
        await store.close()
