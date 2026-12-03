"""A silent stage timeout retains resource measurements and its actual cause."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from tests.helpers.state import make_job_store, seed_thread, state_db_file
from topdown_agent.runtime.experimentalist.stages.execute import SubprocessToppicRunner

SWEEP_THREAD = "t-sweep"


def test_timeout_records_resources_before_reporting_failure(tmp_path):
    runner = SubprocessToppicRunner(sys.executable)
    with pytest.raises(subprocess.TimeoutExpired):
        runner.run(["engine", "-c", "import time; time.sleep(10)"], tmp_path, 1)
    path = tmp_path / "stage-diagnostics.json"
    assert path.is_file(), "timeout must preserve measurements outside transient stage output"
    record = json.loads(path.read_text())
    assert record["status"] == "timeout" and record["timeout_seconds"] == 1
    assert record["wall_seconds"] >= 1
    assert record["samples"] > 0
    assert record["peak_rss_bytes"] > 0 and record["cpu_seconds"] >= 0
    assert record["resource_assessment"]


async def test_status_keeps_stage_failure_when_final_results_are_not_written(tmp_path):
    from topdown_agent.runtime.experimentalist.agent_bridge import SweepManager
    from topdown_agent.runtime.experimentalist.checkpoint import CheckpointManager, RunState
    from topdown_agent.runtime.experimentalist.store import ExperimentalistStore
    js = await make_job_store(tmp_path)
    await seed_thread(js, SWEEP_THREAD)
    try:
        store = ExperimentalistStore(js)
        out = tmp_path / "runs" / "neutral-run"
        out.mkdir(parents=True)
        await store.insert_run("neutral-run", "{}", state="ABORTED", outputs_dir=str(out), thread_id=SWEEP_THREAD)
        state = RunState(run_id="neutral-run", cycle_id=0)
        state.verification = {"decision": "error", "reason": "topfd: timeout after 1800 seconds"}
        CheckpointManager(out).save(state)
        status = await SweepManager(store, state_db_file(tmp_path), out.parent).get_status("neutral-run")
        assert status["failure_reason"] == state.verification["reason"]
    finally:
        await js.close()


def test_timed_out_deconvolution_retains_measurements_and_its_scratch(tmp_path):
    from topdown_agent.runtime.experimentalist.stages.execute import ExecuteStage
    raw = tmp_path / "input.mzML"
    raw.write_text("<mzML/>")

    class Runner:
        def run(self, cmd, cwd, timeout):
            return SubprocessToppicRunner(sys.executable).run(
                ["engine", "-c", "import time; time.sleep(10)"], cwd, timeout)

    stage = ExecuteStage(work_root=tmp_path / "run", mzml_path=raw,
                         mode="joint", topfd_runner=Runner(), topfd_timeout_seconds=1)
    result = stage._topfd_artifact({})
    assert result.msalign is None
    path = stage.work_root / "stage-diagnostics.jsonl"
    assert path.exists(), "the measured timeout evidence must be retained"
    record = json.loads(path.read_text().splitlines()[-1])
    assert record["stage"] == "topfd" and record["status"] == "timeout"
    assert record["samples"] > 0 and record["peak_rss_bytes"] > 0
    assert Path(record["work_dir"]).is_dir() and record["work_dir"] == result.partial_dir


async def test_status_exposes_last_failed_cycle_stage(tmp_path):
    from topdown_agent.runtime.experimentalist.agent_bridge import SweepManager
    from topdown_agent.runtime.experimentalist.store import ExperimentalistStore
    js = await make_job_store(tmp_path)
    await seed_thread(js, SWEEP_THREAD)
    try:
        store = ExperimentalistStore(js)
        await store.insert_run("neutral-run", "{}", state="ABORTED", thread_id=SWEEP_THREAD)
        await store.insert_cycle("neutral-run", 1)
        await store.finish_cycle("neutral-run", 1, status="degraded")
        await store.insert_stage_output(run_id="neutral-run", cycle_id=1, stage_order=0,
                                        stage_name="execute", summary="stage failed",
                                        metadata={"failed_stage": "execute", "error": "engine timed out"})
        status = await SweepManager(store, state_db_file(tmp_path), tmp_path / "runs").get_status("neutral-run")
        assert status.get("failure_reason") == "execute: engine timed out"
    finally:
        await js.close()


def test_failed_launch_does_not_relabel_a_previous_resource_record(tmp_path):
    from topdown_agent.runtime.experimentalist.stages.execute import ExecuteStage
    work = tmp_path / "run"
    trial = work / "trial"
    trial.mkdir(parents=True)
    (trial / "stage-diagnostics.json").write_text(json.dumps({"status": "exited", "samples": 7}))

    class Runner:
        def run(self, cmd, cwd, timeout):
            raise RuntimeError("engine did not start")

    stage = ExecuteStage(work_root=work)
    with pytest.raises(RuntimeError, match="engine did not start"):
        stage._run_measured(Runner(), ["engine"], trial, 1, "topfd")
    assert not (work / "stage-diagnostics.jsonl").exists(), "old measurements belong to the earlier attempt"
