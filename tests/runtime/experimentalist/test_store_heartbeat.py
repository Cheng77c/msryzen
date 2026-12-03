"""Tests for INTERRUPTED state + mark_interrupted (migration 009)."""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore

SWEEP_THREAD = "t-sweep"


@pytest.fixture
async def store(tmp_path: Path):
    js = await make_job_store(tmp_path)
    await seed_thread(js, SWEEP_THREAD)
    yield ExperimentalistStore(js)
    await js.close()


async def test_mark_interrupted_flips_running(store):
    await store.insert_run("r1", "{}", state="RUNNING", thread_id=SWEEP_THREAD)
    flipped = await store.mark_interrupted("r1", "dead_process")
    assert flipped is True
    r = await store.get_run("r1")
    assert r["state"] == "INTERRUPTED"
    assert r["interrupt_reason"] == "dead_process"


async def test_mark_interrupted_noop_when_not_running(store):
    await store.insert_run("r2", "{}", state="PAUSED", thread_id=SWEEP_THREAD)
    flipped = await store.mark_interrupted("r2", "dead_process")
    assert flipped is False
    assert (await store.get_run("r2"))["state"] == "PAUSED"


async def test_heartbeat_column_present(store):
    await store.insert_run("r3", "{}", state="RUNNING", thread_id=SWEEP_THREAD)
    r = await store.get_run("r3")
    assert "heartbeat_at" in r
    assert r["heartbeat_at"] is None
