"""make_stages — three proposing stages call the model; selection and judging do not."""
from __future__ import annotations

from pathlib import Path

from topdown_agent.runtime.experimentalist.factory import make_stages
from topdown_agent.runtime.experimentalist.scratch import ScratchPad
from topdown_agent.runtime.experimentalist.stages.acquire import AcquireStage
from topdown_agent.runtime.experimentalist.stages.execute import ExecuteStage
from topdown_agent.runtime.experimentalist.stages.llm.design import LLMDesignStage
from topdown_agent.runtime.experimentalist.stages.llm.gap import LLMGapStage
from topdown_agent.runtime.experimentalist.stages.llm.hypothesize import LLMHypothesizeStage
from topdown_agent.runtime.experimentalist.stages.llm.reflect import LLMReflectStage


def test_make_stages_returns_6_stages_in_order(tmp_path):
    scratch = ScratchPad(tmp_path, "r")
    stages = make_stages(
        fasta_path=Path("/tmp/x.fa"), msalign_path=Path("/tmp/x.msalign"),
        work_root=tmp_path, scratch=scratch, budget_total_cycles=20,
    )
    assert len(stages) == 6
    names = [s.name for s in stages]
    assert names == ["gap", "hypothesize", "design", "acquire", "execute", "reflect"]
    assert isinstance(stages[0], LLMGapStage)
    assert isinstance(stages[1], LLMHypothesizeStage)
    assert isinstance(stages[2], LLMDesignStage)
    assert isinstance(stages[3], AcquireStage)          # statistical, no model call
    assert isinstance(stages[4], ExecuteStage)
    assert isinstance(stages[5], LLMReflectStage)


def test_every_stage_shares_one_sweep_context(tmp_path):
    stages = make_stages(
        fasta_path=Path("/tmp/x.fa"), msalign_path=None, work_root=tmp_path,
        scratch=ScratchPad(tmp_path, "r"), mzml_path=Path("/tmp/x.mzML"),
        mode="joint", validation="holdout", proposer="classic",
        fixed_params={"toppic": {"num_shift": 2}},
    )
    ctxs = {id(s.ctx) for s in stages if hasattr(s, "ctx")}
    assert len(ctxs) == 1
    ctx = stages[0].ctx
    assert ctx.tuned_tools == ("topfd", "toppic") and ctx.split == "A"
    assert stages[4].mode == "joint" and stages[4].fixed_params == {"toppic": {"num_shift": 2}}
