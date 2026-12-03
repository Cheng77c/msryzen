"""Only an option named in the submitted command is an option rejection."""

import pytest

from tests.runtime.experimentalist.test_joint_pipeline import FakeTopfd, ScoringToppic, _joint_stage, _prop
from tests.runtime.experimentalist.test_wall_budget_fake_tools import Clock, _setup, store  # noqa: F401
from topdown_agent.runtime.experimentalist.checkpoint import CheckpointManager, RunState
from topdown_agent.runtime.experimentalist.controller import RunController, StageOutput
from topdown_agent.runtime.experimentalist.stages.execute import ToppicRunResult


@pytest.mark.parametrize("code,stdout,stderr,expected", [
    (1, "", "unknown option --mass-error-tolerance", "cycle_cap_hit"),
    (1, 'unrecognized option: "--mass-error-tolerance"', "other output", "cycle_cap_hit"),
    (1, "invalid option --mass-error-tolerance", "", "cycle_cap_hit"),
    (2, "", "unsupported option --mass-error-tolerance", "cycle_cap_hit"),
    (2, "", "unknown option --mass-error-tolerance-extra", "degraded_limit"),
    (1, "", "unknown option --other; submitted --mass-error-tolerance", "degraded_limit"),
    (2, "", "unknown option", "degraded_limit"),
    (1, "", "failed to process --mass-error-tolerance", "degraded_limit"),
])
async def test_option_rejection_matches_the_submitted_command(tmp_path, store, monkeypatch,
                                                               code, stdout, stderr, expected):
    clock = Clock()
    config, stages, output = _setup(tmp_path, clock, toppic_h=0.01, max_wall=20)

    class Repeat:
        name = "acquire"

        async def run(self, state, prior):
            return StageOutput(proposals=[_prop("candidate", {"toppic": {"mass_error_tolerance": 5}})])

    stages[3] = Repeat()
    runner = stages[4]._inner.runner
    original = runner.run

    def run(cmd, cwd, timeout):
        if "--mass-error-tolerance" in cmd:
            runner.calls.append((list(cmd), cwd))
            return ToppicRunResult(returncode=code, stdout=stdout, stderr=stderr)
        return original(cmd, cwd, timeout)

    monkeypatch.setattr(runner, "run", run)
    controller = RunController(config, store, CheckpointManager(output), stages, output_dir=output, clock=clock)
    await controller.create()

    assert await controller.start(max_cycles=3) == expected
    failures = [trial for trial in controller.run_state.trials if trial["status"] == "failed"]
    assert failures
    if stdout.startswith("unrecognized"):
        assert all(stdout in trial["note"] for trial in failures)


@pytest.mark.parametrize("reported,recognized", [
    ("unknown option --ms-one-sn-ratio", True),
    ("unknown option --other", False),
])
async def test_each_programs_receipt_is_matched_against_its_own_command(tmp_path, monkeypatch,
                                                                         reported, recognized):
    topfd = FakeTopfd()
    stage = _joint_stage(tmp_path, ScoringToppic(lambda cmd, n, cwd: 7), topfd)
    original = topfd.run

    def run(cmd, cwd, timeout):
        if "--ms-one-sn-ratio" in cmd:
            return ToppicRunResult(returncode=1, stderr=reported)
        return original(cmd, cwd, timeout)

    monkeypatch.setattr(topfd, "run", run)
    state = RunState(run_id="local", cycle_id=1)
    proposal = StageOutput(proposals=[_prop("candidate", {"topfd": {"ms_one_sn_ratio": 1.5}})])
    if recognized:
        await stage.run(state, proposal)
        assert state.trials[0]["status"] == "failed"
        assert reported in state.trials[0]["note"]
    else:
        with pytest.raises(RuntimeError, match="all toppic proposals failed"):
            await stage.run(state, proposal)
