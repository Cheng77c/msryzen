"""Non-blocking human steering channel (FR-13)."""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.runtime.experimentalist.checkpoint import CheckpointManager
from topdown_agent.runtime.experimentalist.config import RunConfig
from topdown_agent.runtime.experimentalist.controller import RunController, StubStage
from topdown_agent.runtime.experimentalist.steering import inject_steering, read_steering
from topdown_agent.runtime.experimentalist.stages.llm.prompts import render_gap_user
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore
from tests.helpers.state import make_job_store, seed_thread

SWEEP_THREAD = "t-sweep"


def test_inject_read_roundtrip(tmp_path):
    inject_steering(tmp_path, "stop probing num_shift")
    inject_steering(tmp_path, "switch to TopFD S/N")
    assert read_steering(tmp_path) == ["stop probing num_shift", "switch to TopFD S/N"]


def test_read_empty_when_none(tmp_path):
    assert read_steering(tmp_path) == []


def test_gap_prompt_surfaces_steering():
    user = render_gap_user(
        cycle_id=1, best_pfm=100, recent_history=[100], tried_summary="",
        scratch_lines=[], steering=["switch to TopFD S/N"],
    )
    assert "HUMAN STEERING" in user
    assert "switch to TopFD S/N" in user


def _config(tmp_path: Path) -> RunConfig:
    return RunConfig.from_dict({"thread_id": SWEEP_THREAD, 
        "run_id": "steer-1",
        "dataset_path": str(tmp_path / "x.msalign"),
        "fasta_path": str(tmp_path / "x.fa"),
        "goal": {"threshold": {"metric": "proteoform_pass_count", "op": ">=", "value": 1e9}},
        "budget": {"max_cpu_hours": 100, "max_wall_clock_hours": 100, "max_disk_gb": 100},
    })


async def test_controller_reads_steering_at_cycle_boundary(tmp_path):
    js = await make_job_store(tmp_path)
    await seed_thread(js, SWEEP_THREAD)
    try:
        store = ExperimentalistStore(js)
        outputs = tmp_path / "out"
        outputs.mkdir()
        ckpt = CheckpointManager(outputs)
        cfg = _config(tmp_path)
        stages = [StubStage(name=n) for n in
                  ("gap", "hypothesize", "design", "acquire", "execute", "reflect")]
        ctl = RunController(cfg, store, ckpt, stages, output_dir=outputs)
        await ctl.create()

        inject_steering(outputs, "switch to TopFD S/N")
        await ctl.start(max_cycles=1)

        assert ctl.run_state.metric_history.get("_steering") == ["switch to TopFD S/N"]
    finally:
        await js.close()
