"""End-to-end integration: the six stages (model mocked) + RunController + mocked toppic.

``call_structured`` is patched per model-facing stage; Acquire, the verdicts and
Execute run for real, so the loop exercises bootstrap → propose → select →
execute → judge → finalize without a model or a TopPIC binary.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from topdown_agent.runtime.experimentalist.checkpoint import CheckpointManager
from topdown_agent.runtime.experimentalist.config import RunConfig
from topdown_agent.runtime.experimentalist.controller import CycleStop, RunController
from topdown_agent.runtime.experimentalist.factory import make_stages
from topdown_agent.runtime.experimentalist.scratch import ScratchPad
from topdown_agent.runtime.experimentalist.stages.execute import ToppicRunResult
from topdown_agent.runtime.experimentalist.stages.llm.schemas import (
    DesignOutput, GapOutput, Hypothesis, HypothesisOutput,
    Plan, ReflectNote, ReflectOutput,
)
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore
from tests.helpers.state import make_job_store, seed_thread

SWEEP_THREAD = "t-sweep"


def _config_yaml(dataset: Path, fasta: Path, target_pfm: int = 1000) -> str:
    return f"""
run_id: integ-1
dataset_path: {dataset}
fasta_path: {fasta}
goal:
  threshold: {{ metric: proteoform_pass_count, op: ">=", value: {target_pfm} }}
budget:
  max_cpu_hours: 100
  max_wall_clock_hours: 100
  max_disk_gb: 100
"""


@dataclass
class FakeLLM:
    """Patched ``call_structured`` — Design proposes the i-th tolerance of
    ``e_sequence`` as a change to the incumbent."""
    e_sequence: tuple[int, ...] = (15, 20)
    design_calls: int = 0

    async def __call__(self, *, tool_name, schema, system, user):
        name = schema.__name__
        if name == "GapOutput":
            return GapOutput(
                knobs=[{"name": "toppic.mass_error_tolerance", "rationale": "sweep e"}],
                should_stop=False,
            )
        if name == "HypothesisOutput":
            return HypothesisOutput(hypotheses=[Hypothesis(
                knob="toppic.mass_error_tolerance", claim="varying e changes PFM",
                mechanism="tolerance affects fragment matching",
                expected_direction="up", expected_pct=5,
                falsifier="paired z < 1 against the incumbent", confidence=0.6,
            )])
        if name == "DesignOutput":
            e = self.e_sequence[min(self.design_calls, len(self.e_sequence) - 1)]
            self.design_calls += 1
            return DesignOutput(plans=[Plan(
                changes={"toppic.mass_error_tolerance": e},
                plan_kind="explore", justification=f"probe e={e}",
            )])
        if name == "ReflectOutput":
            return ReflectOutput(
                note_lines=[ReflectNote(section="high_leverage", content="tolerance is the lever here")],
            )
        raise AssertionError(f"unexpected schema {name}")


def _patch_llm(monkeypatch, fake: FakeLLM) -> None:
    for mod in ("gap", "hypothesize", "design", "reflect"):
        monkeypatch.setattr(
            f"topdown_agent.runtime.experimentalist.stages.llm.{mod}.call_structured",
            fake,
        )


@dataclass
class CurveToppicRunner:
    """Mock returning PFM count as a unimodal function of mass_error_tolerance
    (peak at 15 PPM)."""
    calls: list[dict] = field(default_factory=list)

    def run(self, cmd, cwd, timeout):
        self.calls.append({"cmd": list(cmd), "cwd": Path(cwd).name})
        e_val = 10                                   # toppic's own default
        try:
            idx = cmd.index("--mass-error-tolerance")
            e_val = int(cmd[idx + 1])
        except (ValueError, IndexError):
            pass
        pf = max(0, 1500 - abs(e_val - 15) * 200)
        msalign_name = cmd[-1]
        stem = Path(msalign_name).stem
        _write_fake_tsv(Path(cwd) / f"{stem}_toppic_proteoform.tsv", pf)
        return ToppicRunResult(returncode=0, stdout="ok", stderr="")


def _write_fake_tsv(path: Path, n_pass: int) -> None:
    header = (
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
    rows = "".join(
        f"d\t{i}\t{i}\tCID\t{i}\t10\t100\t10\t1000\t1000\t"
        f"pf{i}\t\t\t\t1\tACC{i}\tx\t1\t10\t\tS\tS\t1000\t0\t1\t0\t5\t5\t0.001\t0.005\t0.005\n"
        for i in range(n_pass)
    )
    path.write_text(header + rows)


@pytest.fixture
async def integ_setup(tmp_path: Path, monkeypatch):
    fasta = tmp_path / "db.fasta"
    fasta.write_text(">p\nMEYP\n")
    msalign = tmp_path / "input_ms2.msalign"
    msalign.write_text("")
    (tmp_path / "input_ms2.feature").write_text("")

    cfg_path = tmp_path / "run.yaml"
    cfg_path.write_text(_config_yaml(msalign, fasta, target_pfm=1400))

    js = await make_job_store(tmp_path)
    await seed_thread(js, SWEEP_THREAD)
    store = ExperimentalistStore(js)

    outputs = tmp_path / "out" / "integ-1"
    outputs.mkdir(parents=True)
    ckpt = CheckpointManager(outputs)
    scratch = ScratchPad(outputs, "integ-1")

    cfg = dataclasses.replace(RunConfig.from_yaml(cfg_path), thread_id=SWEEP_THREAD)
    runner = CurveToppicRunner()
    fake = FakeLLM(e_sequence=(15, 20))
    _patch_llm(monkeypatch, fake)

    stages = make_stages(
        fasta_path=fasta, msalign_path=msalign,
        work_root=outputs / "jobs", scratch=scratch,
        top_n_per_cycle=1, toppic_runner=runner,
    )
    ctl = RunController(cfg, store, ckpt, stages)
    await ctl.create()

    yield ctl, store, scratch, outputs, runner
    await js.close()


class TestFullLoop:
    async def test_metric_climbs_to_peak(self, integ_setup):
        ctl, store, scratch, outputs, runner = integ_setup
        # bootstrap: defaults (e=10) -> 500 PFM. One slot per cycle: the measured
        # prior (e=2, from the zero-error fake table) runs first, the model's e=15
        # waits in the backlog and reaches the goal (1500 ≥ 1400) a cycle later.
        reason = await ctl.start(max_cycles=5)
        assert reason == CycleStop.GOAL_MET
        assert ctl.run_state.best_metric_values["proteoform_pass_count"] == 1500.0
        assert ctl.run_state.best_config["toppic"]["mass_error_tolerance"] == 15
        tolerances = [c["cmd"][c["cmd"].index("--mass-error-tolerance") + 1]
                      for c in runner.calls if "--mass-error-tolerance" in c["cmd"]]
        assert tolerances[0] == "2", "the measured prior goes first"
        assert "15" in tolerances, "a model plan not selected at once must not be lost"

    async def test_checkpoints_record_history(self, integ_setup):
        ctl, store, scratch, outputs, runner = integ_setup
        await ctl.start(max_cycles=2)
        loaded = CheckpointManager(outputs).load_latest()
        assert loaded is not None
        assert "proteoform_pass_count" in loaded.metric_history
        assert len(loaded.metric_history["proteoform_pass_count"]) >= 1

    async def test_scratch_records_per_cycle(self, integ_setup):
        ctl, store, scratch, outputs, runner = integ_setup
        await ctl.start(max_cycles=2)
        # Reflect writes a scratch note each cycle with results + a hypothesis.
        assert len(scratch.list()) >= 1

    async def test_sqlite_cycles_recorded(self, integ_setup):
        ctl, store, scratch, outputs, runner = integ_setup
        await ctl.start(max_cycles=2)
        cycles = await store.get_cycles(ctl.config.run_id)
        assert len(cycles) == ctl.cycle_id
        assert all(c["status"] == "ok" for c in cycles)

    async def test_full_diagnostic_metrics_reflow(self, integ_setup):
        """FR-11: Execute reflows the full analyzer metric set into RunState,
        beyond just the optimization target."""
        ctl, store, scratch, outputs, runner = integ_setup
        await ctl.start(max_cycles=2)
        diag = ctl.run_state.diagnostic_metrics
        assert "proteoform_total" in diag           # a diagnostic metric, not the target
        assert len(diag["proteoform_total"]) >= 1
        # Objective still tracked separately as the only best-metric.
        assert "proteoform_pass_count" in ctl.run_state.best_metric_values
