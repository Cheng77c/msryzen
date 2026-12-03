"""LLM Hypothesize — falsifier validation enforced by schema."""
from __future__ import annotations

import pytest

from topdown_agent.runtime.experimentalist.checkpoint import RunState
from topdown_agent.runtime.experimentalist.controller import StageOutput
from topdown_agent.runtime.experimentalist.stages.llm import hypothesize as hyp_mod
from topdown_agent.runtime.experimentalist.stages.llm.schemas import (
    Hypothesis, HypothesisOutput,
)


@pytest.mark.asyncio
async def test_hypothesize_emits_valid_hypotheses(monkeypatch):
    captured = {}
    async def fake_call(*, tool_name, schema, system, user):
        captured["user"] = user
        return HypothesisOutput(hypotheses=[
            Hypothesis(
                knob="num_shift", claim="raising lifts PFM",
                mechanism="more PTM slots allow more proteoform IDs",
                expected_direction="up", expected_pct=5,
                falsifier="PFM drops ≥ 5% relative to baseline",
                confidence=0.7,
            ),
        ])
    monkeypatch.setattr(hyp_mod, "call_structured", fake_call)

    stage = hyp_mod.LLMHypothesizeStage()
    prior = StageOutput(metadata={"gaps": [{"name": "num_shift", "rationale": "未试过 3"}]})
    out = await stage.run(
        RunState(run_id="r", cycle_id=2,
                 metric_history={"proteoform_pass_count": [100.0, 110.0]}),
        prior,
    )
    assert len(out.metadata["hypotheses"]) == 1
    h = out.metadata["hypotheses"][0]
    assert h["expected_direction"] == "up"
    assert h["expected_pct"] == 5
    # Prompt includes gap knobs
    assert "num_shift" in captured["user"]


@pytest.mark.asyncio
async def test_hypothesize_no_gaps_returns_empty(monkeypatch):
    """No upstream gaps → degenerate output (don't even call LLM)."""
    called = {"n": 0}
    async def fake_call(**kw):
        called["n"] += 1
        return HypothesisOutput(hypotheses=[Hypothesis(
            knob="x", claim="c", mechanism="mmmmmmmmmm",
            expected_direction="up", expected_pct=1,
            falsifier="f" * 10, confidence=0.5,
        )])
    monkeypatch.setattr(hyp_mod, "call_structured", fake_call)
    stage = hyp_mod.LLMHypothesizeStage()
    out = await stage.run(
        RunState(run_id="r", cycle_id=1),
        StageOutput(metadata={"gaps": []}),
    )
    assert out.metadata.get("hypotheses") == []
    assert called["n"] == 0  # short-circuit, no LLM call
