"""Tests for the runner heartbeat writer thread."""
from __future__ import annotations

import asyncio
import time
from pathlib import Path
from types import SimpleNamespace

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.cli import run as cli
from topdown_agent.runtime.experimentalist.heartbeat import heartbeat_thread
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore


def test_heartbeat_beats_then_stops() -> None:
    beats: list[float] = []
    with heartbeat_thread("r1", beat=lambda: beats.append(time.monotonic()), interval=0.02):
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and len(beats) < 2:
            time.sleep(0.01)
        assert len(beats) >= 2
    stopped = len(beats)
    time.sleep(0.1)
    assert len(beats) == stopped


def test_a_failing_beat_is_retried_next_tick() -> None:
    calls: list[int] = []

    def beat() -> None:
        calls.append(1)
        raise RuntimeError("store busy")

    with heartbeat_thread("r1", beat=beat, interval=0.02):
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and len(calls) < 2:
            time.sleep(0.01)
    assert len(calls) >= 2


async def _wait_for_heartbeat(store: ExperimentalistStore, run_id: str) -> None:
    for _ in range(200):
        if (await store.get_run(run_id))["heartbeat_at"] is not None:
            return
        await asyncio.sleep(0.01)


async def test_standalone_heartbeat_goes_through_touch_heartbeat(tmp_path: Path) -> None:
    """Without --backend the runner's own store refreshes heartbeat_at; nothing else opens the file."""
    js = await make_job_store(tmp_path)
    try:
        await seed_thread(js, "t-hb")
        store = ExperimentalistStore(js)
        await store.insert_run("r1", "{}", state="RUNNING", thread_id="t-hb")
        args = SimpleNamespace(backend=None)
        touched: list[str] = []
        real = store.touch_heartbeat

        async def spy(run_id: str) -> None:
            touched.append(run_id)
            await real(run_id)

        store.touch_heartbeat = spy  # type: ignore[method-assign]: a spy replaces the method
        with cli._heartbeat(args, store, "r1"):
            await _wait_for_heartbeat(store, "r1")
        assert touched and touched[0] == "r1"
        assert (await store.get_run("r1"))["heartbeat_at"] is not None
    finally:
        await js.close()
