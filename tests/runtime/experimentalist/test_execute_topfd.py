"""TopFD in the loop (modes topfd/joint): run TopFD → TopPIC → fixed-FDR score.

TopFD runs because the sweep's mode includes it, not because a plan happened to
carry TopFD parameters: a toppic sweep never runs it, whatever a plan says.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.runtime.experimentalist.checkpoint import RunState
from topdown_agent.runtime.experimentalist.controller import StageOutput
from topdown_agent.runtime.experimentalist.stages.execute import (
    ExecuteStage, ToppicRunResult, _build_topfd_args,
)

_TSV_HEAD = (
    "# proteoform_cutoff_type\tFDR\n# proteoform_cutoff_value\t0.01\n"
    "Data file name\tProtein accession\tProteoform\tE-value\t"
    "Spectrum-level Q-value\tProteoform-level Q-value\n"
)


def _write_tsv(path: Path, n: int) -> None:
    body = "".join(f"d\tACC{i}\tPF\t0.001\t0.005\t0.005\n" for i in range(n))
    path.write_text(_TSV_HEAD + body)


class FakeTopfd:
    def __init__(self):
        self.calls: list[list[str]] = []

    def run(self, cmd, cwd, timeout):
        self.calls.append(list(cmd))
        (Path(cwd) / "sample_ms2.msalign").write_text(      # TopFD output
            "BEGIN IONS\nSPECTRUM_ID=0\n100.0 5 1\nEND IONS\n")
        (Path(cwd) / "sample_ms2.feature").write_text("Spectrum_ID\n0\n")
        return ToppicRunResult(returncode=0)


class FakeToppic:
    def __init__(self):
        self.calls: list[list[str]] = []

    def run(self, cmd, cwd, timeout):
        self.calls.append(list(cmd))
        stem = Path(cmd[-1]).stem
        _write_tsv(Path(cwd) / f"{stem}_toppic_proteoform.tsv", 42)
        return ToppicRunResult(returncode=0)


def test_build_topfd_args_maps_via_the_knob_registry():
    args = _build_topfd_args({"ms_one_sn_ratio": 2.0, "max_charge": 40})
    # TopFD 1.8.1 long flags; integral floats rendered as integers
    assert args == ["--ms-one-sn-ratio", "2", "--max-charge", "40"]


async def test_topfd_runs_then_toppic_scores(tmp_path):
    mzml = tmp_path / "sample.mzML"
    mzml.write_text("")
    fasta = tmp_path / "db.fasta"
    fasta.write_text(">p\nMEYP\n")

    topfd = FakeTopfd()
    toppic = FakeToppic()
    stage = ExecuteStage(
        fasta_path=fasta, msalign_path=None,
        work_root=tmp_path / "jobs", mzml_path=mzml, mode="joint",
        runner=toppic, topfd_runner=topfd,
    )
    state = RunState(run_id="r", cycle_id=1)
    prior = StageOutput(proposals=[{
        "proposal_id": "p1", "op_type": "submit_toppic",
        "op_args": {"num_shift": 1, "ptm_strategy": "unknown_only",
                    "topfd_params": {"ms_one_sn_ratio": 2.0}},
    }])

    out = await stage.run(state, prior)
    assert topfd.calls, "TopFD runs in joint mode"
    assert "--ms-one-sn-ratio" in topfd.calls[0]
    res = stage.last_results[0]
    assert res.proteoform_pass_count == 42              # scored at fixed 1% FDR
    assert "execute" in out.summary or out.summary


async def test_toppic_mode_never_runs_topfd(tmp_path):
    """mode=toppic searches the configured msalign; TopFD never runs even when a
    plan carries TopFD parameters — they are dropped, not silently ignored."""
    msalign = tmp_path / "input_ms2.msalign"
    msalign.write_text("")
    fasta = tmp_path / "db.fasta"
    fasta.write_text(">p\nMEYP\n")

    topfd = FakeTopfd()
    toppic = FakeToppic()
    stage = ExecuteStage(
        fasta_path=fasta, msalign_path=msalign, work_root=tmp_path / "jobs",
        mzml_path=tmp_path / "sample.mzML", runner=toppic, topfd_runner=topfd,
    )
    state = RunState(run_id="r", cycle_id=1)
    prior = StageOutput(proposals=[{
        "proposal_id": "p1", "op_type": "submit_toppic",
        "op_args": {"num_shift": 1, "ptm_strategy": "unknown_only",
                    "topfd_params": {"ms_one_sn_ratio": 2.0}},
    }])

    await stage.run(state, prior)
    assert not topfd.calls, "TopFD must NOT run in toppic mode"
    assert toppic.calls
    assert "topfd.ms_one_sn_ratio" not in stage.last_results[0].params
