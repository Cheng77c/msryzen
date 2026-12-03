"""HITL: AWAITING_APPROVAL auto-resolves after timeout."""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.runtime.experimentalist.controller import await_hitl_or_timeout
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore

SWEEP_THREAD = "t-sweep"


@pytest.mark.asyncio
async def test_await_hitl_returns_auto_resolved_after_timeout(tmp_path):
    """Standalone helper test: with no external state change, returns 'auto_resolved'."""
    js = await make_job_store(tmp_path)
    await seed_thread(js, SWEEP_THREAD)
    try:
        store = ExperimentalistStore(js)
        await store.insert_run("r", "{}", state="AWAITING_APPROVAL", thread_id=SWEEP_THREAD)
        result = await await_hitl_or_timeout(
            store=store, run_id="r", timeout_seconds=1, poll_interval=0.1,
        )
        assert result == "auto_resolved"
    finally:
        await js.close()


@pytest.mark.asyncio
async def test_await_hitl_returns_resolved_when_user_responds(tmp_path):
    """If state changes to RUNNING before timeout, returns 'user_resolved'."""
    js = await make_job_store(tmp_path)
    await seed_thread(js, SWEEP_THREAD)
    try:
        store = ExperimentalistStore(js)
        await store.insert_run("r2", "{}", state="AWAITING_APPROVAL", thread_id=SWEEP_THREAD)

        async def _resolve():
            await asyncio.sleep(0.2)
            await store.update_run_state("r2", "RUNNING", expected_state="AWAITING_APPROVAL")

        result, _ = await asyncio.gather(
            await_hitl_or_timeout(
                store=store, run_id="r2", timeout_seconds=5, poll_interval=0.05,
            ),
            _resolve(),
        )
        assert result == "user_resolved"
    finally:
        await js.close()
