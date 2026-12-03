"""Tests for retry-latest-degraded support: delete_cycle + checkpoint delete."""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.runtime.experimentalist.checkpoint import (
    CheckpointManager,
    RunState as CkptState,
)
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore, SweepConflictError
from tests.helpers.state import make_job_store, state_db_file, seed_thread

SWEEP_THREAD = "t-sweep"


@pytest.fixture
async def store(tmp_path: Path):
    js = await make_job_store(tmp_path)
    await seed_thread(js, SWEEP_THREAD)
    yield ExperimentalistStore(js)
    await js.close()


async def test_delete_cycle_removes_row_and_stage_outputs(store):
    await store.insert_run("r1", "{}", state="ABORTED", thread_id=SWEEP_THREAD)
    await store.insert_cycle("r1", 1)
    await store.finish_cycle("r1", 1, status="ok", best_metric_value=10.0)
    await store.insert_cycle("r1", 2)
    await store.finish_cycle("r1", 2, status="degraded")
    await store.insert_stage_output(
        run_id="r1",
        cycle_id=2,
        stage_order=4,
        stage_name="execute",
        summary="boom",
        metadata={},
        fallback_used=True,
        fallback_reason="LLMCallFailed",
        fallback_from="execute",
    )

    await store.delete_cycle("r1", 2)

    cycles = await store.get_cycles("r1")
    assert [c["cycle_id"] for c in cycles] == [1]
    assert await store.get_stage_outputs_for_cycle("r1", 2) == []


def test_checkpoint_delete_cycle(tmp_path: Path):
    ck = CheckpointManager(tmp_path)
    ck.save(CkptState(run_id="r1", cycle_id=1))
    ck.save(CkptState(run_id="r1", cycle_id=2))
    assert ck.list_cycles() == [1, 2]
    ck.delete_cycle(2)
    assert ck.list_cycles() == [1]
    # idempotent: deleting a missing cycle is a no-op
    ck.delete_cycle(2)
    assert ck.list_cycles() == [1]


# ---------------------------------------------------------------------------
# P1-Task2: retry_latest_degraded orchestration
# ---------------------------------------------------------------------------
from topdown_agent.runtime.experimentalist.agent_bridge import SweepManager  # noqa: E402


@pytest.fixture
async def sm_setup(tmp_path: Path, monkeypatch):
    # This process opened the state, so it holds the state directory: it is the backend.
    monkeypatch.setenv("LANGGRAPH_API_URL", "http://127.0.0.1:9")
    db = state_db_file(tmp_path)
    js = await make_job_store(tmp_path)
    await seed_thread(js, SWEEP_THREAD)
    st = ExperimentalistStore(js)
    outputs = tmp_path / "out"
    outputs.mkdir()
    sm = SweepManager(store=st, db_path=db, outputs_root=outputs)
    yield sm, st, outputs
    await js.close()


async def _seed_degraded_run(st, outputs, run_id="r1", state="ABORTED"):
    """A stopped run whose latest cycle (2) is degraded, with checkpoints."""
    run_dir = outputs / run_id
    (run_dir / "checkpoints").mkdir(parents=True)
    (run_dir / "config.yaml").write_text(f"run_id: {run_id}\n")
    await st.insert_run(run_id, "{}", state=state, outputs_dir=str(run_dir), thread_id=SWEEP_THREAD)
    await st.insert_cycle(run_id, 1)
    await st.finish_cycle(run_id, 1, status="ok", best_metric_value=10.0)
    await st.insert_cycle(run_id, 2)
    await st.finish_cycle(run_id, 2, status="degraded")
    ck = CheckpointManager(run_dir)
    ck.save(CkptState(run_id=run_id, cycle_id=1))
    ck.save(CkptState(run_id=run_id, cycle_id=2))
    return run_dir


async def test_retry_latest_degraded_happy(sm_setup, monkeypatch):
    sm, st, outputs = sm_setup
    run_dir = await _seed_degraded_run(st, outputs)
    async def _respawn(**_):
        await st.mark_started("r1")  # the simulated runner immediately obtains a slot
        return 4242

    monkeypatch.setattr(
        "topdown_agent.runtime.experimentalist.agent_bridge._respawn_runner", _respawn,
    )
    res = await sm.retry_latest_degraded("r1")
    assert res.run_id == "r1"
    assert [c["cycle_id"] for c in await st.get_cycles("r1")] == [1]
    assert CheckpointManager(run_dir).list_cycles() == [1]
    assert (await st.get_run("r1"))["state"] == "RUNNING"


async def test_retry_rejects_when_running(sm_setup):
    sm, st, outputs = sm_setup
    await _seed_degraded_run(st, outputs, state="RUNNING")
    with pytest.raises(ValueError, match="running"):
        await sm.retry_latest_degraded("r1")


async def test_retry_rejects_when_latest_not_degraded(sm_setup):
    sm, st, outputs = sm_setup
    run_dir = outputs / "r1"
    (run_dir / "checkpoints").mkdir(parents=True)
    (run_dir / "config.yaml").write_text("run_id: r1\n")
    await st.insert_run("r1", "{}", state="COMPLETED", outputs_dir=str(run_dir), thread_id=SWEEP_THREAD)
    await st.insert_cycle("r1", 1)
    await st.finish_cycle("r1", 1, status="ok", best_metric_value=10.0)
    with pytest.raises(ValueError, match="degraded"):
        await sm.retry_latest_degraded("r1")


async def test_retry_rejects_when_config_missing_without_deleting(sm_setup):
    sm, st, outputs = sm_setup
    run_dir = await _seed_degraded_run(st, outputs)
    (run_dir / "config.yaml").unlink()  # simulate a partially-cleaned run dir
    with pytest.raises(FileNotFoundError, match="config"):
        await sm.retry_latest_degraded("r1")
    # nothing was deleted — the degraded cycle 2 must still be intact so the
    # user can retry once the config is restored
    assert [c["cycle_id"] for c in await st.get_cycles("r1")] == [1, 2]
    assert CheckpointManager(run_dir).list_cycles() == [1, 2]
    assert (await st.get_run("r1"))["state"] == "ABORTED"


async def test_retry_conflict_preserves_cycle_and_checkpoint(sm_setup, monkeypatch):
    sm, st, outputs = sm_setup
    run_dir = await _seed_degraded_run(st, outputs, state="ABORTED")
    orig_update = st.update_run_state
    raced = {"done": False}

    async def racing_update(run_id, state, **kwargs):
        if state == "PAUSED" and not raced["done"]:
            raced["done"] = True
            await orig_update(run_id, "PAUSED", expected_state="ABORTED")
        return await orig_update(run_id, state, **kwargs)

    monkeypatch.setattr(st, "update_run_state", racing_update)
    with pytest.raises(SweepConflictError):
        await sm.retry_latest_degraded("r1")
    assert [c["cycle_id"] for c in await st.get_cycles("r1")] == [1, 2]
    assert CheckpointManager(run_dir).list_cycles() == [1, 2]
    assert (await st.get_run("r1"))["state"] == "PAUSED"
