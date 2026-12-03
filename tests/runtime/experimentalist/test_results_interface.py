"""P5: run finalize writes results files + SweepManager read/steer interfaces."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.helpers.state import make_job_store, seed_thread, state_db_file
from topdown_agent.runtime.experimentalist.agent_bridge import SweepManager
from topdown_agent.runtime.experimentalist.checkpoint import CheckpointManager
from topdown_agent.runtime.experimentalist.config import RunConfig
from topdown_agent.runtime.experimentalist.controller import RunController, StubStage
from topdown_agent.runtime.experimentalist.steering import read_steering
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore

SWEEP_THREAD = "t-sweep"


def _config(tmp_path: Path) -> RunConfig:
    return RunConfig.from_dict({"thread_id": SWEEP_THREAD, 
        "run_id": "res-1",
        "dataset_path": str(tmp_path / "x.msalign"),
        "fasta_path": str(tmp_path / "x.fa"),
        "goal": {"threshold": {"metric": "proteoform_pass_count", "op": ">=", "value": 1e9}},
        "budget": {"max_cpu_hours": 100, "max_wall_clock_hours": 100, "max_disk_gb": 100},
    })


async def test_finalize_writes_results_files(tmp_path):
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
        await ctl.start(max_cycles=1)

        results = json.loads((outputs / "results.json").read_text())
        assert results["run_id"] == "res-1"
        assert "best_metric_values" in results
        assert (outputs / "candidate_modifications.json").exists()
    finally:
        await js.close()


async def test_sweepmanager_reads_results_and_injects_steering(tmp_path):
    js = await make_job_store(tmp_path)
    await seed_thread(js, SWEEP_THREAD)
    try:
        store = ExperimentalistStore(js)
        outputs_root = tmp_path / "sweeps"
        run_dir = outputs_root / "run-x"
        run_dir.mkdir(parents=True)
        (run_dir / "results.json").write_text(json.dumps({"run_id": "run-x", "cycles": 3}))
        (run_dir / "candidate_modifications.json").write_text(
            json.dumps({"candidate_modifications": [[199.1, 4]]}))

        sm = SweepManager(store=store, db_path=state_db_file(tmp_path), outputs_root=outputs_root)

        res = await sm.get_results("run-x")
        assert res["cycles"] == 3
        cands = await sm.get_candidate_modifications("run-x")
        assert cands["candidate_modifications"] == [[199.1, 4]]
        assert await sm.get_results("missing") is None

        out = await sm.inject_steering("run-x", "switch to TopFD S/N")
        assert out["status"] == "queued"
        assert read_steering(run_dir) == ["switch to TopFD S/N"]
    finally:
        await js.close()
