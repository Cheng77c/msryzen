"""Noise baseline — fixed params × 5 reps → σ₀."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from topdown_agent.runtime.experimentalist.noise_baseline import (
    measure_noise_baseline, NoiseBaselineResult, COLD_START_PARAMS,
)
from topdown_agent.runtime.experimentalist.stages.execute import ToppicRunResult


@dataclass
class _SeqRunner:
    """Returns a scripted PFM sequence by writing fake proteoform.tsv."""
    pfms: list[int]
    idx: int = 0
    calls: list[list[str]] = field(default_factory=list)

    def run(self, cmd, cwd, timeout):
        self.calls.append(list(cmd))
        pf = self.pfms[self.idx]
        self.idx += 1
        cwd_path = Path(cwd)
        msalign = next((f for f in cwd_path.iterdir() if f.suffix == ".msalign"), None)
        if msalign:
            out = cwd_path / f"{msalign.stem}_toppic_proteoform.tsv"
            rows = "\n".join(["x"] * pf) if pf > 0 else ""
            out.write_text(f"# header\nData_file_name\tPrSM_ID\n{rows}\n")
        return ToppicRunResult(returncode=0, stdout="ok", stderr="")


@pytest.mark.asyncio
async def test_measure_noise_baseline_writes_json(tmp_path):
    fasta = tmp_path / "x.fasta"; fasta.write_text(">A\nMK\n")
    msalign = tmp_path / "s_ms2.msalign"; msalign.write_text("# ms\n")
    work_root = tmp_path / "work"
    import topdown_agent.runtime.experimentalist.noise_baseline as nb
    monkey_pfms = iter([100, 105, 95, 102, 98])
    nb._parse_pfm = lambda *a, **kw: next(monkey_pfms)  # type: ignore[attr-defined]

    runner = _SeqRunner(pfms=[100, 105, 95, 102, 98])
    res: NoiseBaselineResult = await measure_noise_baseline(
        fasta_path=fasta, msalign_path=msalign, work_root=work_root,
        params=COLD_START_PARAMS, runner=runner, output_dir=tmp_path,
    )
    assert res.n_reps == 5
    assert len(res.pfms) == 5
    assert res.sigma_0 > 0
    j = json.loads((tmp_path / "noise_baseline.json").read_text())
    assert j["n_reps"] == 5
    assert "sigma_0" in j


def test_cold_start_params_match_spec_default():
    """Spec §10.2 cold start: mass_error_tolerance=10ppm, num_shift=0, unknown_only."""
    assert COLD_START_PARAMS["mass_error_tolerance"] == 10
    assert COLD_START_PARAMS["num_shift"] == 0
    assert COLD_START_PARAMS["ptm_strategy"] == "unknown_only"
