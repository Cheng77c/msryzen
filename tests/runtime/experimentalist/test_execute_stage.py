"""Tests for stages.execute — mock + real toppic invocation."""
from __future__ import annotations

import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from topdown_agent.runtime.experimentalist.checkpoint import RunState
from topdown_agent.runtime.experimentalist.controller import StageOutput
from topdown_agent.runtime.experimentalist.stages.execute import (
    METRIC_NAME,
    ExecuteStage,
    ToppicResult,
    ToppicRunResult,
    _build_args,
)


# ---- Tests for _build_args (no I/O) ----

class TestBuildArgs:
    def test_basic_flag_mapping(self):
        args = _build_args({"mass_error_tolerance": 15, "num_shift": 1})
        assert "--mass-error-tolerance" in args
        idx = args.index("--mass-error-tolerance")
        assert args[idx + 1] == "15"
        assert "--num-shift" in args
        assert args[args.index("--num-shift") + 1] == "1"

    def test_bool_flags(self):
        args = _build_args({"lookup_table": True, "decoy": False})
        assert "--lookup-table" in args
        assert "--decoy" not in args

    def test_unknown_keys_dropped(self):
        args = _build_args({"mass_error_tolerance": 15, "bogus_key": "x"})
        assert "--bogus-key" not in args
        assert "--mass-error-tolerance" in args


# ---- Mock runner for Execute stage tests ----

@dataclass
class MockToppicRunner:
    """Records calls + writes fake proteoform.tsv with N rows passing cutoff."""
    fake_pf_count_by_proposal: dict[str, int] = field(default_factory=dict)
    fake_returncode: int = 0
    calls: list[tuple[list[str], Path]] = field(default_factory=list)

    def run(self, cmd: list[str], cwd: Path, timeout: int) -> ToppicRunResult:
        self.calls.append((list(cmd), Path(cwd)))
        # Figure out msalign stem from cmd (last positional)
        msalign_name = cmd[-1]
        stem = Path(msalign_name).stem
        # Determine which proposal this is by parent dir name
        proposal_id = cwd.name
        n = self.fake_pf_count_by_proposal.get(proposal_id, 100)
        _write_fake_proteoform_tsv(cwd / f"{stem}_toppic_proteoform.tsv", n)
        return ToppicRunResult(returncode=self.fake_returncode, stdout="ok", stderr="")


def _write_fake_proteoform_tsv(path: Path, n_passing: int) -> None:
    """Minimal TSV that analyze_toppic_proteoforms can parse + count `n_passing` rows passing 0.01 evalue cutoff."""
    # Header lines mimic TopPIC output structure (params block + tab header)
    header_block = (
        "# proteoform_cutoff_type\tEVALUE\n"
        "# proteoform_cutoff_value\t0.01\n"
        "# spectrum_cutoff_type\tEVALUE\n"
        "# spectrum_cutoff_value\t0.01\n"
        "Data file name\tPrSM ID\tSpectrum ID\tFragmentation\tScans\t"
        "Retention time\t#peaks\tCharge\tPrecursor mass\tAdjusted precursor mass\t"
        "Proteoform ID\tFeature intensity\tFeature score\tFeature apex time\t"
        "#Protein hits\tProtein accession\tProtein description\tFirst residue\t"
        "Last residue\tSpecial amino acids\tDatabase protein sequence\tProteoform\t"
        "Proteoform mass\t#unexpected modifications\tMIScore\t#variable PTMs\t"
        "#matched peaks\t#matched fragment ions\tE-value\tSpectrum-level Q-value\t"
        "Proteoform-level Q-value\n"
    )
    rows = []
    for i in range(n_passing):
        rows.append(
            f"d.mzml\t{i}\t{i}\tCID\t{i}\t10\t100\t10\t1000\t1000\t"
            f"pf-{i}\t\t\t\t1\tACC{i}\tdesc\t1\t10\t\tSEQ\tSEQ\t1000\t0\t1\t0\t"
            f"5\t5\t0.001\t0.005\t0.005\n"
        )
    path.write_text(header_block + "".join(rows), encoding="utf-8")


# ---- Fixtures ----

@pytest.fixture
def stage_setup(tmp_path: Path):
    # Real-ish msalign + feature paths (empty content is fine; runner is mocked)
    fasta = tmp_path / "db.fasta"
    fasta.write_text(">p\nMEYP\n")
    msalign = tmp_path / "input_ms2.msalign"
    msalign.write_text("")
    feat = tmp_path / "input_ms2.feature"
    feat.write_text("")
    work = tmp_path / "jobs"
    return fasta, msalign, feat, work


# ---- Execute stage tests ----

@dataclass
class _SlowConcurrencyRunner(MockToppicRunner):
    """Sleeps inside run() and records how many calls overlap."""
    delay: float = 0.3
    peak_concurrent: int = 0
    _live: int = 0
    _lock: object = field(default_factory=threading.Lock)

    def run(self, cmd, cwd, timeout):
        with self._lock:
            self._live += 1
            self.peak_concurrent = max(self.peak_concurrent, self._live)
        try:
            time.sleep(self.delay)
            return super().run(cmd, cwd, timeout)
        finally:
            with self._lock:
                self._live -= 1


class TestExecuteConcurrency:
    async def test_candidates_run_in_parallel(self, stage_setup):
        """A cycle's candidates must not be searched one after another.

        Each search is minutes of CPU-bound work; running them serially left most
        of the machine idle and made a cycle take as long as the sum of its
        candidates.
        """
        fasta, ms, feat, work = stage_setup
        runner = _SlowConcurrencyRunner(delay=0.4)
        stage = ExecuteStage(
            fasta_path=fasta, msalign_path=ms,
            feature_path=feat, work_root=work, runner=runner,
        )
        state = RunState(run_id="r", cycle_id=1)
        props = [
            {"proposal_id": f"p-{i}", "op_type": "submit_toppic",
             "op_args": {"num_shift": i}} for i in range(1, 4)
        ]
        started = time.monotonic()
        out = await stage.run(state, prior_output=StageOutput(proposals=props))
        elapsed = time.monotonic() - started

        assert runner.peak_concurrent >= 2, "candidates were executed serially"
        assert elapsed < 0.4 * 3, f"wall time {elapsed:.2f}s suggests serial execution"
        assert len(runner.calls) == 3
        # results must still be reported in proposal order
        assert [r.proposal_id for r in stage.last_results] == ["p-1", "p-2", "p-3"]


class TestExecuteStage:
    async def test_no_proposals_short_circuits(self, stage_setup):
        fasta, ms, feat, work = stage_setup
        runner = MockToppicRunner()
        stage = ExecuteStage(
            fasta_path=fasta, msalign_path=ms,
            feature_path=feat, work_root=work, runner=runner,
        )
        state = RunState(run_id="r", cycle_id=1)
        out = await stage.run(state, prior_output=StageOutput(proposals=[]))
        assert "no toppic proposals" in out.summary
        assert runner.calls == []

    async def test_single_proposal_updates_metric(self, stage_setup):
        fasta, ms, feat, work = stage_setup
        runner = MockToppicRunner(fake_pf_count_by_proposal={"p-1": 500})
        stage = ExecuteStage(
            fasta_path=fasta, msalign_path=ms,
            feature_path=feat, work_root=work, runner=runner,
        )
        state = RunState(run_id="r", cycle_id=1)
        out = await stage.run(state, prior_output=StageOutput(proposals=[
            {"proposal_id": "p-1", "op_type": "submit_toppic",
             "op_args": {"mass_error_tolerance": 15}},
        ]))
        assert state.best_metric_values[METRIC_NAME] == 500.0
        assert state.metric_history[METRIC_NAME] == [500.0]
        assert "p-1=500" in out.summary

    async def test_multiple_proposals_tracks_best(self, stage_setup):
        fasta, ms, feat, work = stage_setup
        runner = MockToppicRunner(
            fake_pf_count_by_proposal={"p-a": 200, "p-b": 800, "p-c": 600},
        )
        stage = ExecuteStage(
            fasta_path=fasta, msalign_path=ms,
            feature_path=feat, work_root=work, runner=runner,
        )
        state = RunState(run_id="r", cycle_id=1)
        await stage.run(state, prior_output=StageOutput(proposals=[
            {"proposal_id": p, "op_type": "submit_toppic", "op_args": {}}
            for p in ("p-a", "p-b", "p-c")
        ]))
        assert state.best_metric_values[METRIC_NAME] == 800.0
        assert sorted(state.metric_history[METRIC_NAME]) == [200.0, 600.0, 800.0]

    async def test_best_params_captured(self, stage_setup):
        """state.best_params records the op_args of the best-scoring proposal."""
        fasta, ms, feat, work = stage_setup
        runner = MockToppicRunner(
            fake_pf_count_by_proposal={"p-a": 200, "p-b": 800},
        )
        stage = ExecuteStage(
            fasta_path=fasta, msalign_path=ms,
            feature_path=feat, work_root=work, runner=runner,
        )
        state = RunState(run_id="r", cycle_id=1)
        await stage.run(state, prior_output=StageOutput(proposals=[
            {"proposal_id": "p-a", "op_type": "submit_toppic",
             "op_args": {"num_shift": 0}},
            {"proposal_id": "p-b", "op_type": "submit_toppic",
             "op_args": {"num_shift": 1, "topfd_params": {"x": 1}}},
        ]))
        assert state.best_metric_values[METRIC_NAME] == 800.0
        # params of the winning proposal, with nested topfd_params stripped
        assert state.best_params == {"num_shift": 1}

    async def test_across_cycles_keeps_best(self, stage_setup):
        fasta, ms, feat, work = stage_setup
        runner = MockToppicRunner(fake_pf_count_by_proposal={"p-1": 1000})
        stage = ExecuteStage(
            fasta_path=fasta, msalign_path=ms,
            feature_path=feat, work_root=work, runner=runner,
        )
        state = RunState(run_id="r", cycle_id=1)
        await stage.run(state, StageOutput(proposals=[
            {"proposal_id": "p-1", "op_type": "submit_toppic", "op_args": {}},
        ]))
        # Cycle 2: worse result
        runner.fake_pf_count_by_proposal = {"p-2": 500}
        state.cycle_id = 2
        await stage.run(state, StageOutput(proposals=[
            {"proposal_id": "p-2", "op_type": "submit_toppic", "op_args": {}},
        ]))
        # Best metric retains cycle-1 value
        assert state.best_metric_values[METRIC_NAME] == 1000.0
        assert state.metric_history[METRIC_NAME] == [1000.0, 500.0]

    async def test_failed_run_no_metric_update(self, stage_setup):
        fasta, ms, feat, work = stage_setup
        runner = MockToppicRunner(fake_returncode=1)
        # Don't write proteoform tsv on failure
        class FailingRunner:
            calls = []
            def run(self, cmd, cwd, timeout):
                self.calls.append((cmd, cwd))
                return ToppicRunResult(returncode=1, stderr="failed")
        stage = ExecuteStage(
            fasta_path=fasta, msalign_path=ms,
            feature_path=feat, work_root=work, runner=FailingRunner(),
        )
        state = RunState(run_id="r", cycle_id=1)
        with pytest.raises(RuntimeError, match="all toppic proposals failed"):
            await stage.run(state, StageOutput(proposals=[
                {"proposal_id": "p-x", "op_type": "submit_toppic", "op_args": {}},
            ]))
        assert METRIC_NAME not in state.best_metric_values
        # last_results recorded the failure
        assert stage.last_results[0].returncode == 1
        assert stage.last_results[0].proteoform_pass_count is None

    async def test_args_are_built_for_toppic(self, stage_setup):
        fasta, ms, feat, work = stage_setup
        runner = MockToppicRunner(fake_pf_count_by_proposal={"p": 50})
        stage = ExecuteStage(
            fasta_path=fasta, msalign_path=ms,
            feature_path=feat, work_root=work, runner=runner,
        )
        state = RunState(run_id="r", cycle_id=1)
        await stage.run(state, StageOutput(proposals=[
            {"proposal_id": "p", "op_type": "submit_toppic",
             "op_args": {"mass_error_tolerance": 20, "lookup_table": True}},
        ]))
        cmd, cwd = runner.calls[0]
        assert "--mass-error-tolerance" in cmd
        assert "--lookup-table" in cmd
        # fasta and msalign positional are last
        assert cmd[-2].endswith("db.fasta")
        assert cmd[-1] == "input_ms2.msalign"

    async def test_non_toppic_proposals_ignored(self, stage_setup):
        fasta, ms, feat, work = stage_setup
        runner = MockToppicRunner()
        stage = ExecuteStage(
            fasta_path=fasta, msalign_path=ms,
            feature_path=feat, work_root=work, runner=runner,
        )
        state = RunState(run_id="r", cycle_id=1)
        out = await stage.run(state, StageOutput(proposals=[
            {"proposal_id": "p", "op_type": "swap_fasta", "op_args": {}},
        ]))
        assert "no toppic proposals" in out.summary
        assert runner.calls == []


# ---- Real toppic test (skipped by default; opt in with RUN_SLOW=1) ----

import os

@pytest.mark.skipif(
    not (shutil.which("toppic") and os.getenv("RUN_SLOW")),
    reason="slow real-toppic test; set RUN_SLOW=1 to enable",
)
class TestRealToppic:
    @pytest.mark.slow
    async def test_smoke_runs_and_parses(self, tmp_path: Path):
        """End-to-end real toppic on tutorial dataset.

        Slow (~minutes). Marked but not run by default; enable via
            pytest -m slow
        """
        # Skip if tutorial data not downloaded
        data_dir = Path(__file__).parent.parent.parent.parent / "dataset" / "toppic_tutorial_1"
        msalign = data_dir / "tutorial-1-msalign" / "st_1_ms2.msalign"
        fasta = data_dir / "uniprot-st.fasta"
        if not msalign.exists() or not fasta.exists():
            pytest.skip("tutorial dataset not present")
        stage = ExecuteStage(
            fasta_path=fasta, msalign_path=msalign,
            work_root=tmp_path / "jobs",
            timeout_seconds=900,
        )
        state = RunState(run_id="real-test", cycle_id=1)
        out = await stage.run(state, StageOutput(proposals=[
            {"proposal_id": "real-1", "op_type": "submit_toppic", "op_args": {}},
        ]))
        # Should have populated the metric
        assert METRIC_NAME in state.best_metric_values
        assert state.best_metric_values[METRIC_NAME] > 0


@pytest.mark.parametrize(
    ("token", "expected"),
    [
        ("-f/abs/dir/a.txt", "-fa.txt"),
        ("-f\\abs\\dir\\a.txt", "-fa.txt"),
        ("--flag=/abs/dir/a.txt", "--flag=a.txt"),
        ("/abs/dir/a.txt", "a.txt"),
        ("-e", "-e"),
        ("-e 15", "-e 15"),
        ("-ab/c/d", "-ab/c/d"),
        ("-ab\\c\\d", "-ab\\c\\d"),
        ("-e=/p/a.txt", "-e=a.txt"),
    ],
)
def test_sanitize_arg_token_strips_paths_glued_to_short_options(token, expected):
    from topdown_agent.runtime.experimentalist.stages.execute import _sanitize_arg_token

    assert _sanitize_arg_token(token) == expected
