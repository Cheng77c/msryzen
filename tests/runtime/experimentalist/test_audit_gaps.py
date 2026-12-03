"""Verify the audit gaps filled (items 1,2,4,5).

- FR-3  confirmation_runs → mean/std (item 1)
- FR-1  effective-FDR anomaly → comparability_uncertain (item 2)
- NFR-4 tool CPU-time accumulated into the run budget (item 4)
- FR-5  TopFD deconv reuse via idempotency key + mzml_path config (item 5)
"""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.runtime.experimentalist.checkpoint import RunState
from topdown_agent.runtime.experimentalist.config import RunConfig
from topdown_agent.runtime.experimentalist.controller import StageOutput
from topdown_agent.runtime.experimentalist.stages.execute import (
    ExecuteStage, ToppicRunResult, topfd_idempotency_key,
)
from topdown_agent.runtime.experimentalist.stages.llm.prompts import render_reflect_user

_HEAD = (
    "# proteoform_cutoff_type\tFDR\n# proteoform_cutoff_value\t0.01\n"
    "Data file name\tProtein accession\tProteoform\tProteoform mass\t"
    "#unexpected modifications\tPrecursor mass\tAdjusted precursor mass\t"
    "Protein N-terminal form\tE-value\tSpectrum-level Q-value\tProteoform-level Q-value\n"
)


def _write_tsv(path: Path, n: int, q: float = 0.005) -> None:
    rows = "".join(
        f"d\tACC{i}\tPF\t1000\t0\t1000\t1000\tNONE\t0.001\t{q}\t{q}\n" for i in range(n)
    )
    path.write_text(_HEAD + rows)


class SeqToppic:
    """Writes a TSV whose passing-count follows a sequence across calls."""
    def __init__(self, counts, q=0.005):
        self.counts = list(counts); self.i = 0; self.q = q; self.calls = []

    def run(self, cmd, cwd, timeout):
        self.calls.append(list(cmd))
        n = self.counts[min(self.i, len(self.counts) - 1)]; self.i += 1
        stem = Path(cmd[-1]).stem
        _write_tsv(Path(cwd) / f"{stem}_toppic_proteoform.tsv", n, self.q)
        return ToppicRunResult(returncode=0)


def _prop(pid="p1", topfd=None):
    op = {"num_shift": 1, "ptm_strategy": "unknown_only"}
    if topfd is not None:
        op["topfd_params"] = topfd
    return {"proposal_id": pid, "op_type": "submit_toppic", "op_args": op}


# ── Item 1: confirmation_runs → mean/std ─────────────────────────────────────
async def test_confirmation_runs_produce_mean_and_std(tmp_path):
    msalign = tmp_path / "x_ms2.msalign"; msalign.write_text("")
    fasta = tmp_path / "db.fa"; fasta.write_text(">p\nMEYP\n")
    runner = SeqToppic([28, 30, 26])
    stage = ExecuteStage(fasta_path=fasta, msalign_path=msalign,
                         work_root=tmp_path / "j", runner=runner, confirmation_runs=3)
    state = RunState(run_id="r", cycle_id=1)
    await stage.run(state, StageOutput(proposals=[_prop()]))
    res = stage.last_results[0]
    assert runner.i == 3                          # ran 3 times
    assert res.proteoform_pass_count == 28        # round(mean(28,30,26))
    assert res.pfm_std > 0                         # variance captured
    assert "pfm_std" in state.diagnostic_metrics


def test_subsample_msalign_keeps_fraction_and_header(tmp_path):
    from topdown_agent.runtime.experimentalist.stages.execute import _subsample_msalign
    src = tmp_path / "ms2.msalign"
    blocks = "".join(f"BEGIN IONS\nID={i}\n100.0 5\nEND IONS\n\n" for i in range(10))
    src.write_text("#header line\n#params\n" + blocks)
    dst1 = tmp_path / "s1.msalign"; _subsample_msalign(src, dst1, 0.8, seed=1)
    txt = dst1.read_text()
    assert txt.startswith("#header line")          # header preserved
    assert 4 <= txt.count("BEGIN IONS") <= 10      # about 0.8 * 10
    # deterministic per seed; different seed → (likely) different subset
    dst1b = tmp_path / "s1b.msalign"; _subsample_msalign(src, dst1b, 0.8, seed=1)
    assert dst1b.read_text() == txt                # same seed → identical (reproducible)


def test_subsample_keeps_the_same_spectra_under_another_deconvolution(tmp_path):
    """Subsample i must hold the same spectrum ids whatever TopFD produced, or
    two configurations' noise bands are over different spectra."""
    import re
    from topdown_agent.runtime.experimentalist.stages.execute import _subsample_msalign
    a, b = tmp_path / "a.msalign", tmp_path / "b.msalign"
    a.write_text("".join(f"BEGIN IONS\nSPECTRUM_ID={i}\n100.0 5 1\nEND IONS\n" for i in range(200)))
    b.write_text("".join(f"BEGIN IONS\nSPECTRUM_ID={i}\n{300 + i}.0 9 2\n{400 + i}.0 3 1\nEND IONS\n"
                         for i in range(200)))
    ids = []
    for src in (a, b):
        dst = tmp_path / f"s-{src.name}"
        _subsample_msalign(src, dst, 0.7, seed=3)
        ids.append(re.findall(r"SPECTRUM_ID=(\d+)", dst.read_text()))
    assert ids[0] == ids[1] and 100 < len(ids[0]) < 180


def test_reflect_verdict_requires_paired_evidence():
    """A count difference inside the noise is judged NOISE, whatever its sign.

    The noise band used to be a sentence in the reflect prompt that the model
    was asked to respect; it is now the verdict rule itself (paired z).
    """
    from topdown_agent.runtime.experimentalist import trials as T
    from topdown_agent.runtime.experimentalist.stages.llm.reflect import compute_verdicts

    def verdict(gained, lost):
        st = RunState(run_id="r", cycle_id=2)
        led = T.Ledger(st.trials)
        led.add(T.Trial(trial_id="a", cycle_id=1, config={"toppic": {}}, split="A", pfm=28))
        from topdown_agent.runtime.experimentalist import evidence as E
        paired = E.mcnemar({(f"L{i}", float(i)) for i in range(lost)},
                           {(f"G{i}", 100.0 + i) for i in range(gained)})
        led.add(T.Trial(trial_id="b", cycle_id=2, config={"toppic": {"num_shift": 2}}, split="A",
                        pfm=28 + gained - lost, parent_id="a", paired=paired))
        return compute_verdicts(st, ["b"])[0]["verdict"]

    assert verdict(3, 2) == "noise"                  # +1 made of 3 gains and 2 losses
    assert verdict(12, 0) == "resolved_gain"


# ── Item 2: effective-FDR anomaly → comparability_uncertain ──────────────────
async def test_fdr_anomaly_sets_comparability_uncertain(tmp_path):
    msalign = tmp_path / "x_ms2.msalign"; msalign.write_text("")
    fasta = tmp_path / "db.fa"; fasta.write_text(">p\nMEYP\n")
    # all proteoforms fail the 1% FDR (Q=0.9) → near_zero_id → anomaly
    runner = SeqToppic([5], q=0.9)
    stage = ExecuteStage(fasta_path=fasta, msalign_path=msalign,
                         work_root=tmp_path / "j", runner=runner)
    state = RunState(run_id="r", cycle_id=1)
    await stage.run(state, StageOutput(proposals=[_prop()]))
    assert stage.last_results[0].fdr_anomaly is True
    assert state.comparability_uncertain is True


# ── Item 4: tool CPU-time accumulated into budget ────────────────────────────
async def test_cpu_seconds_accumulate_into_state(tmp_path):
    msalign = tmp_path / "x_ms2.msalign"; msalign.write_text("")
    fasta = tmp_path / "db.fa"; fasta.write_text(">p\nMEYP\n")
    stage = ExecuteStage(fasta_path=fasta, msalign_path=msalign,
                         work_root=tmp_path / "j", runner=SeqToppic([10]))
    state = RunState(run_id="r", cycle_id=1)
    await stage.run(state, StageOutput(proposals=[_prop()]))
    res = stage.last_results[0]
    assert res.cpu_seconds >= 0
    assert state.cpu_hours_used == pytest.approx(res.cpu_seconds / 3600.0)


# ── Item 5: TopFD reuse + config wiring ──────────────────────────────────────
def test_idempotency_key_stable_and_param_sensitive():
    a = topfd_idempotency_key("x.mzML", {"ms_one_sn_ratio": 2.0})
    b = topfd_idempotency_key("x.mzML", {"ms_one_sn_ratio": 2.0})
    c = topfd_idempotency_key("x.mzML", {"ms_one_sn_ratio": 3.0})
    assert a == b and a != c


class FakeTopfd:
    def __init__(self): self.calls = []
    def run(self, cmd, cwd, timeout):
        self.calls.append(list(cmd))
        (Path(cwd) / "sample_ms2.msalign").write_text(
            "BEGIN IONS\nSPECTRUM_ID=0\n100.0 5 1\nEND IONS\n")
        (Path(cwd) / "sample_ms2.feature").write_text("Spectrum_ID\n0\n")
        return ToppicRunResult(returncode=0)


async def test_topfd_deconv_reused_across_cycles(tmp_path):
    mzml = tmp_path / "sample.mzML"; mzml.write_text("")
    fasta = tmp_path / "db.fa"; fasta.write_text(">p\nMEYP\n")
    topfd = FakeTopfd()
    stage = ExecuteStage(fasta_path=fasta, msalign_path=None,
                         work_root=tmp_path / "j", mzml_path=mzml, mode="joint",
                         runner=SeqToppic([20, 20]), topfd_runner=topfd)
    same_topfd = {"ms_one_sn_ratio": 2.0}
    await stage.run(RunState(run_id="r", cycle_id=1), StageOutput(proposals=[_prop("a", same_topfd)]))
    await stage.run(RunState(run_id="r", cycle_id=2), StageOutput(proposals=[_prop("b", same_topfd)]))
    assert len(topfd.calls) == 1, "identical TopFD params should reuse the cached deconvolution"


def test_config_parses_mzml_path(tmp_path):
    cfg = RunConfig.from_dict({
        "dataset_path": str(tmp_path / "x.msalign"),
        "fasta_path": str(tmp_path / "x.fa"),
        "mzml_path": str(tmp_path / "x.mzML"),
        "confirmation_runs": 3,
        "goal": {"threshold": {"metric": "proteoform_pass_count", "op": ">=", "value": 100}},
        "budget": {"max_cpu_hours": 1, "max_wall_clock_hours": 1, "max_disk_gb": 1},
    })
    assert cfg.mzml_path == Path(tmp_path / "x.mzML")
    assert cfg.confirmation_runs == 3
