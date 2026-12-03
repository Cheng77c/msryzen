"""LLM Design stage — proposes changes to the incumbent for the candidate pool."""
from __future__ import annotations

import pytest

from topdown_agent.runtime.experimentalist import trials as T
from topdown_agent.runtime.experimentalist.checkpoint import RunState
from topdown_agent.runtime.experimentalist.controller import StageOutput
from topdown_agent.runtime.experimentalist.stages.llm import design as design_mod
from topdown_agent.runtime.experimentalist.stages.llm._client import LLMCallFailed
from topdown_agent.runtime.experimentalist.stages.llm._ctx import SweepContext
from topdown_agent.runtime.experimentalist.stages.llm.schemas import DesignOutput, Plan


def _state_with_incumbent(pfm: float = 135.0) -> RunState:
    st = RunState(run_id="r", cycle_id=1)
    T.Ledger(st.trials).add(T.Trial(trial_id="t-base", cycle_id=0, config={"toppic": {}},
                                    split="full", pfm=pfm, role="baseline"))
    st.baseline_id = st.incumbent_id = "t-base"
    st.best_metric_values["proteoform_pass_count"] = pfm
    return st


@pytest.mark.asyncio
async def test_design_invokes_llm_with_hypotheses_and_returns_plans(monkeypatch):
    captured = {}

    async def fake_call(*, tool_name, schema, system, user):
        captured["user"] = user
        captured["system"] = system
        return DesignOutput(plans=[
            Plan(changes={"toppic.num_shift": 2}, knob="toppic.num_shift",
                 plan_kind="exploit", justification="t-base 上验证 num_shift 假设"),
            Plan(changes={"toppic.ptm_strategy": "histone_var_only"},
                 plan_kind="explore", justification="PTM 轴未测"),
        ])
    monkeypatch.setattr(design_mod, "call_structured", fake_call)

    stage = design_mod.LLMDesignStage()
    prior = StageOutput(metadata={"hypotheses": [
        {"knob": "toppic.num_shift", "claim": "raising num_shift lifts PFM",
         "mechanism": "more PTM slots", "falsifier": "paired z < 1",
         "expected_direction": "up", "expected_pct": 5},
    ]})
    out = await stage.run(_state_with_incumbent(), prior)
    plans = out.metadata["plans"]
    assert len(plans) == 2
    assert plans[0]["changes"] == {"toppic.num_shift": 2}
    assert plans[1]["changes"]["toppic.ptm_strategy"] == "histone_var_only"
    # the incumbent's score, its trial and the hypothesis falsifier are all in the prompt
    assert "135" in captured["user"] and "t-base" in captured["user"]
    assert "paired z < 1" in captured["user"]
    # the block's knobs are offered by the key form `changes` accepts
    assert "- toppic.num_shift" in captured["system"]


@pytest.mark.asyncio
async def test_design_passes_knowledge_card_in_system_prompt(monkeypatch):
    captured = {}

    async def fake_call(*, tool_name, schema, system, user):
        captured["system"] = system
        return DesignOutput(plans=[Plan(changes={"toppic.num_shift": 2}, plan_kind="exploit",
                                        justification="x")])
    monkeypatch.setattr(design_mod, "call_structured", fake_call)
    await design_mod.LLMDesignStage().run(_state_with_incumbent(), StageOutput(metadata={}))
    assert "scenario" in captured["system"].lower()


@pytest.mark.asyncio
async def test_joint_design_offers_only_the_active_block(monkeypatch):
    """A joint sweep's cycle varies one tool; its prompt must not offer the other."""
    captured = {}

    async def fake_call(*, tool_name, schema, system, user):
        captured["system"] = system
        return DesignOutput(plans=[Plan(changes={"toppic.num_shift": 2}, plan_kind="exploit",
                                        justification="x")])
    monkeypatch.setattr(design_mod, "call_structured", fake_call)
    stage = design_mod.LLMDesignStage(ctx=SweepContext(mode="joint", validation="holdout"))
    await stage.run(_state_with_incumbent(), StageOutput(metadata={}))
    assert "- toppic.mass_error_tolerance" in captured["system"]      # first block: TopPIC
    assert "- topfd.ms_one_sn_ratio" not in captured["system"]


@pytest.mark.asyncio
async def test_model_failure_degrades_to_the_classical_proposer(monkeypatch):
    async def boom(**_):
        raise LLMCallFailed("provider down")
    monkeypatch.setattr(design_mod, "call_structured", boom)
    out = await design_mod.LLMDesignStage().run(_state_with_incumbent(), StageOutput(metadata={}))
    assert out.metadata["plans"] == [] and out.metadata["fallback_used"] is True


@pytest.mark.asyncio
async def test_classic_proposer_never_calls_the_model(monkeypatch):
    async def must_not_run(**_):
        raise AssertionError("model called under proposer=classic")
    monkeypatch.setattr(design_mod, "call_structured", must_not_run)
    stage = design_mod.LLMDesignStage(ctx=SweepContext(proposer="classic"))
    out = await stage.run(_state_with_incumbent(), StageOutput(metadata={}))
    assert out.metadata["plans"] == [] and out.metadata["skipped"] is True
