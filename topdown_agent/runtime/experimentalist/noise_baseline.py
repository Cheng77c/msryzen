"""Noise baseline protocol (spec §10.2).

Before each LLM-driven sweep, run the dataset at fixed cold-start params
5 times to measure σ₀ = std(PFM). All downstream thresholds (RiskAssessor
distance, Reflect promotion '> 2·σ₀') reference this σ₀.

Output: <run_output_dir>/noise_baseline.json
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import pstdev
from typing import Any

from topdown_agent.analysis.proteoform import analyze_toppic_proteoforms
from topdown_agent.service import staging
from .stages.execute import TOPPIC_TIMEOUT_SECONDS, ToppicRunner, _build_args
from .tool_roles import SEARCH_TOOL

logger = logging.getLogger(__name__)


# Spec §10.2: cold-start params used when no prior best exists for the dataset
COLD_START_PARAMS: dict[str, Any] = {
    "mass_error_tolerance": 10,
    "num_shift": 0,
    "ptm_strategy": "unknown_only",
}


@dataclass(frozen=True, slots=True)
class NoiseBaselineResult:
    params: dict[str, Any]
    pfms: list[int]
    sigma_0: float
    n_reps: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _parse_pfm(work_dir: Path, msalign_stem: str) -> int | None:
    """Parse proteoform_pass_count from a proteoform TSV via the analyzer; local
    copy to avoid a cyclic import (small enough to be cheap)."""
    candidates = list(work_dir.glob(f"{msalign_stem}*_toppic_proteoform.tsv"))
    if not candidates:
        return None
    res = analyze_toppic_proteoforms(str(candidates[0]))
    if res.error:
        return None
    for m in res.metrics:
        if m.id == "proteoform_pass_count":
            return int(m.value)
    return None


async def measure_noise_baseline(
    *,
    fasta_path: Path,
    msalign_path: Path,
    work_root: Path,
    params: dict[str, Any],
    runner: ToppicRunner,
    output_dir: Path,
    n_reps: int = 5,
    timeout_seconds: int = TOPPIC_TIMEOUT_SECONDS,
) -> NoiseBaselineResult:
    """Run params × n_reps, return σ₀; write noise_baseline.json."""
    work_root.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    pfms: list[int] = []
    for rep in range(n_reps):
        work = work_root / f"rep_{rep:02d}"
        work.mkdir(parents=True, exist_ok=True)
        # Symlink msalign into work (a hard link on Windows: the search engine only reads it)
        msalign_in_work = work / msalign_path.name
        if not msalign_in_work.exists():
            staging.pipeline_link_or_copy(msalign_path.resolve(), msalign_in_work)
        context = staging.indexed_database_context(fasta_path, work)
        with staging.run_scope(work_root, (fasta_path,), None, {}):
            staged_db = staging.stage_indexed_database(fasta_path, work, root=work_root)
        cmd = [SEARCH_TOOL, *_build_args(params, work_dir=work),
               staged_db.name, msalign_in_work.name]
        logger.info("noise_baseline rep %d/%d: %s", rep + 1, n_reps, " ".join(cmd))
        run_result = runner.run(cmd, work, timeout_seconds)
        if run_result.returncode != 0:
            logger.warning("noise_baseline index context: %s; current: %s", context,
                           staging.indexed_database_context(fasta_path, work, staged_db))
        pfm = _parse_pfm(work, msalign_in_work.stem)
        if pfm is None:
            logger.warning("noise_baseline rep %d returned no PFM", rep)
            continue
        pfms.append(pfm)

    if len(pfms) < 2:
        # Conservative fallback per spec §10.2 if measurement fails
        sigma_0 = max(5.0, 0.02 * (pfms[0] if pfms else 100.0))
    else:
        sigma_0 = pstdev(pfms)

    result = NoiseBaselineResult(
        params=dict(params), pfms=pfms, sigma_0=sigma_0, n_reps=len(pfms),
    )
    (output_dir / "noise_baseline.json").write_text(
        json.dumps(result.to_dict(), indent=2)
    , encoding="utf-8")
    return result


__all__ = ["NoiseBaselineResult", "COLD_START_PARAMS", "measure_noise_baseline"]
