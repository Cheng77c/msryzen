"""Execute stage materializes ptm_strategy → var-mod file + flag."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pytest

from topdown_agent.runtime.experimentalist.checkpoint import RunState
from topdown_agent.runtime.experimentalist.controller import StageOutput
from topdown_agent.runtime.experimentalist.stages.execute import (
    ExecuteStage,
    ToppicRunResult,
)


@dataclass
class CapturingRunner:
    """Captures the cmd + cwd of the toppic invocation for inspection."""
    cmd_seen: list[str] = field(default_factory=list)
    cwd_seen: Path | None = None
    returncode: int = 0

    def run(self, cmd, cwd, timeout):
        self.cmd_seen = list(cmd)
        self.cwd_seen = Path(cwd)
        return ToppicRunResult(returncode=self.returncode, stdout="ok", stderr="")


@pytest.mark.asyncio
async def test_ptm_strategy_histone_hybrid_creates_mod_file_and_flag(tmp_path):
    fasta = tmp_path / "x.fasta"; fasta.write_text(">A\nMK\n")
    msalign = tmp_path / "s_ms2.msalign"; msalign.write_text("# ms\n")
    work = tmp_path / "work"; work.mkdir()
    runner = CapturingRunner()

    stage = ExecuteStage(
        fasta_path=fasta, msalign_path=msalign, work_root=work, runner=runner,
        timeout_seconds=10,
    )
    state = RunState(run_id="r", cycle_id=1)
    prior = StageOutput(proposals=[{
        "proposal_id": "p1",
        "op_type": "submit_toppic",
        "op_args": {"mass_error_tolerance": 15, "ptm_strategy": "histone_hybrid"},
    }])

    # The stub runner reports success but writes no TSV, so the stage raises after
    # building the command — a cycle whose candidates all produced nothing must not
    # be folded into history. The command line is captured before that check.
    with pytest.raises(RuntimeError, match="all toppic proposals failed"):
        await stage.run(state, prior)

    # Mod file written to work dir
    mod_file = runner.cwd_seen / "ptm_mod.txt"
    assert mod_file.exists()
    text = mod_file.read_text()
    assert "scenario=histone" in text
    # CLI contains --variable-ptm-file-name pointing at the file (relative name)
    assert "--variable-ptm-file-name" in runner.cmd_seen
    idx = runner.cmd_seen.index("--variable-ptm-file-name")
    assert runner.cmd_seen[idx + 1] == "ptm_mod.txt"
    # num_shift forced to scenario hybrid value (1), even if op_args had different
    assert "--num-shift" in runner.cmd_seen
    idx = runner.cmd_seen.index("--num-shift")
    assert runner.cmd_seen[idx + 1] == "1"


@pytest.mark.asyncio
async def test_ptm_strategy_unknown_only_uses_caller_num_shift(tmp_path):
    fasta = tmp_path / "x.fasta"; fasta.write_text(">A\nMK\n")
    msalign = tmp_path / "s_ms2.msalign"; msalign.write_text("# ms\n")
    work = tmp_path / "work"; work.mkdir()
    runner = CapturingRunner()

    stage = ExecuteStage(
        fasta_path=fasta, msalign_path=msalign, work_root=work, runner=runner,
        timeout_seconds=10,
    )
    state = RunState(run_id="r", cycle_id=1)
    prior = StageOutput(proposals=[{
        "proposal_id": "p1",
        "op_type": "submit_toppic",
        "op_args": {"num_shift": 3, "ptm_strategy": "unknown_only"},
    }])

    # The stub runner reports success but writes no TSV, so the stage raises after
    # building the command — a cycle whose candidates all produced nothing must not
    # be folded into history. The command line is captured before that check.
    with pytest.raises(RuntimeError, match="all toppic proposals failed"):
        await stage.run(state, prior)

    assert not (runner.cwd_seen / "ptm_mod.txt").exists()
    assert "--variable-ptm-file-name" not in runner.cmd_seen
    assert runner.cmd_seen[runner.cmd_seen.index("--num-shift") + 1] == "3"


@pytest.mark.asyncio
async def test_no_ptm_strategy_preserves_v1_behavior(tmp_path):
    """Without ptm_strategy, args identical to v1."""
    fasta = tmp_path / "x.fasta"; fasta.write_text(">A\nMK\n")
    msalign = tmp_path / "s_ms2.msalign"; msalign.write_text("# ms\n")
    work = tmp_path / "work"; work.mkdir()
    runner = CapturingRunner()

    stage = ExecuteStage(
        fasta_path=fasta, msalign_path=msalign, work_root=work, runner=runner,
        timeout_seconds=10,
    )
    state = RunState(run_id="r", cycle_id=1)
    prior = StageOutput(proposals=[{
        "proposal_id": "p1",
        "op_type": "submit_toppic",
        "op_args": {"mass_error_tolerance": 10, "num_shift": 1},
    }])
    # The stub runner reports success but writes no TSV, so the stage raises after
    # building the command — a cycle whose candidates all produced nothing must not
    # be folded into history. The command line is captured before that check.
    with pytest.raises(RuntimeError, match="all toppic proposals failed"):
        await stage.run(state, prior)
    assert "--variable-ptm-file-name" not in runner.cmd_seen
    assert "--mass-error-tolerance" in runner.cmd_seen


@pytest.mark.parametrize("supported", [False, True])
async def test_strategy_generated_option_respects_program_capabilities(tmp_path, supported):
    from .test_joint_pipeline import FakeTopfd, ScoringToppic, _joint_stage, _prop
    from .test_knobs import _TOPFD_CAPS, _TOPPIC_CAPS
    runner = ScoringToppic(lambda cmd, n, cwd: 12)
    runner.supported_options = _TOPPIC_CAPS | (
        {"--variable-ptm-file-name"} if supported else set()
    )
    topfd = FakeTopfd()
    topfd.supported_options = _TOPFD_CAPS
    stage = _joint_stage(tmp_path, runner, topfd)
    state = RunState(run_id="r", cycle_id=1)
    out = await stage.run(state, StageOutput(proposals=[
        _prop("strategy", {"toppic": {"ptm_strategy": "histone_hybrid"}})]))
    if supported:
        assert state.trials[-1]["status"] == "ok"
        assert "--variable-ptm-file-name" in runner.calls[0][0]
    else:
        assert state.trials[-1]["status"] == "skipped"
        assert "--variable-ptm-file-name" in state.trials[-1]["note"]
        assert "--variable-ptm-file-name" in str(out.metadata)
        assert not runner.calls and not topfd.calls
