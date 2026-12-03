from types import SimpleNamespace

import pytest

from tests.runtime.experimentalist.test_joint_pipeline import _prop
from tests.runtime.experimentalist.test_wall_budget_fake_tools import Clock, _setup, store
from topdown_agent.runtime.experimentalist.checkpoint import CheckpointManager
from topdown_agent.runtime.experimentalist.controller import RunController, StageOutput
from topdown_agent.runtime.experimentalist.stages.execute import (
    SubprocessToppicRunner, ToppicRunResult, _missing_options,
)


@pytest.mark.parametrize("exit_code", [0, 1])
def test_partial_help_cannot_exclude_an_unlisted_option(monkeypatch, exit_code):
    monkeypatch.setattr("subprocess.run", lambda *args, **kwargs: SimpleNamespace(
        stdout="Usage: synthetic-tool [--visible]", returncode=exit_code))
    runner = SubprocessToppicRunner(binary="synthetic-tool")

    assert _missing_options(runner, ["--hidden"]) == set()


@pytest.mark.parametrize("channel", ["stderr", "stdout"])
async def test_repeated_rejected_candidate_keeps_failure_receipts(tmp_path, store, monkeypatch, channel):
    program = tmp_path / "synthetic-tool"
    program.write_text('#!/usr/bin/python3\nimport sys\nprint("Usage: synthetic-tool --visible")\nsys.exit(1)\n')
    program.chmod(0o755)
    clock = Clock()
    config, stages, output = _setup(tmp_path, clock, toppic_h=0.01, max_wall=20)

    class Repeat:
        name = "acquire"

        async def run(self, state, prior):
            return StageOutput(proposals=[_prop("candidate", {"toppic": {"mass_error_tolerance": 5}})])

    stages[3] = Repeat()
    runner = stages[4]._inner.runner
    runner.supported_options = SubprocessToppicRunner(binary=str(program)).supported_options
    original = runner.run

    def reject(cmd, cwd, timeout):
        if "--mass-error-tolerance" in cmd:
            runner.calls.append((list(cmd), cwd))
            return ToppicRunResult(returncode=2, **{channel: "unsupported option --mass-error-tolerance"})
        return original(cmd, cwd, timeout)

    monkeypatch.setattr(runner, "run", reject)
    controller = RunController(config, store, CheckpointManager(output), stages, output_dir=output, clock=clock)
    await controller.create()

    assert await controller.start(max_cycles=3) == "cycle_cap_hit"
    failed = [trial for trial in controller.run_state.trials if trial["status"] == "failed"]
    assert failed and all("unsupported option" in trial["note"] for trial in failed)
