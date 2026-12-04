"""Factory: assemble the six-stage pipeline for a sweep run.

Gap, Hypothesize and Design call the model (with `proposer="classic"` they are
skipped); Acquire, Execute and the verdicts in Reflect are statistical. A model
failure in a proposing stage degrades that cycle to the classical proposer
rather than aborting it.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .objective import DEFAULT_OBJECTIVE, Objective
from .scratch import ScratchPad
from .stages.acquire import AcquireStage
from .stages.execute import (
    TOPFD_TIMEOUT_SECONDS,
    TOPPIC_TIMEOUT_SECONDS,
    ExecuteStage,
    ToppicRunner,
    SubprocessToppicRunner,
)
from .stages.llm._ctx import SweepContext
from .stages.llm.design import LLMDesignStage
from .stages.llm.gap import LLMGapStage
from .stages.llm.hypothesize import LLMHypothesizeStage
from .stages.llm.reflect import LLMReflectStage


def make_stages(
    fasta_path: Path,
    msalign_path: Path | None,
    work_root: Path,
    scratch: ScratchPad,
    top_n_per_cycle: int = 2,
    budget_total_cycles: int = 30,
    toppic_runner: ToppicRunner | None = None,
    toppic_timeout_seconds: int = TOPPIC_TIMEOUT_SECONDS,
    feature_path: Path | None = None,
    toppic_extra_args: tuple[str, ...] = (),
    mzml_path: Path | None = None,
    topfd_runner: ToppicRunner | None = None,
    topfd_extra_args: tuple[str, ...] = (),
    topfd_timeout_seconds: int = TOPFD_TIMEOUT_SECONDS,
    confirmation_runs: int = 1,
    confirmation_subsample: float = 0.9,
    mode: str = "toppic",
    validation: str = "none",
    split_salt: str = "autosearch",
    fixed_params: dict[str, dict[str, Any]] | None = None,
    depth_gate: int = 0,
    final_full_run: bool = True,
    proposer: str = "hybrid",
    ptm_min_occurrences: int | None = None,
    objective: Objective = DEFAULT_OBJECTIVE,
) -> list:
    """Returns the 6 stages in canonical order (gap/hyp/des/acq/exec/refl).

    Execute uses a real subprocess runner by default; tests inject a mock via
    ``toppic_runner``. Modes `topfd` and `joint` need ``mzml_path``; their
    TopFD runner defaults to the `topfd` binary.
    """
    if mzml_path is not None and topfd_runner is None:
        topfd_runner = SubprocessToppicRunner(binary="topfd")
    ctx = SweepContext(mode=mode, fixed_params=dict(fixed_params or {}),
                       validation=validation, proposer=proposer, objective=objective)
    return [
        LLMGapStage(ctx=ctx),
        LLMHypothesizeStage(ctx=ctx),
        LLMDesignStage(budget_total_cycles=budget_total_cycles, ctx=ctx),
        AcquireStage(budget_total_cycles=budget_total_cycles, top_n=top_n_per_cycle, ctx=ctx),
        ExecuteStage(
            fasta_path=fasta_path, msalign_path=msalign_path,
            feature_path=feature_path, work_root=work_root,
            timeout_seconds=toppic_timeout_seconds,
            runner=toppic_runner or SubprocessToppicRunner(),
            mzml_path=mzml_path, topfd_runner=topfd_runner,
            topfd_extra_args=topfd_extra_args,
            topfd_timeout_seconds=topfd_timeout_seconds,
            confirmation_runs=confirmation_runs,
            confirmation_subsample=confirmation_subsample,
            extra_args=toppic_extra_args,
            mode=mode, validation=validation, split_salt=split_salt,
            fixed_params=dict(fixed_params or {}), depth_gate=depth_gate,
            final_full_run=final_full_run, ptm_min_occurrences=ptm_min_occurrences,
            objective=objective,
        ),
        LLMReflectStage(scratch=scratch, ctx=ctx),
    ]
