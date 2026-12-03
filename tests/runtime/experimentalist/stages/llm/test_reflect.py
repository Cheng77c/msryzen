"""Reflect — verdicts come from the ledger's paired comparison; the model only annotates.

The model used to issue the verdict from a score and the hypothesis under test,
and it credited gains to knobs the cycle never ran. The verdict is now computed
before the model is called; what the model writes is kept only if every number
in it appears in the evidence it was shown.
"""
from __future__ import annotations

import pytest

from topdown_agent.runtime.experimentalist import trials as T
from topdown_agent.runtime.experimentalist.checkpoint import RunState
from topdown_agent.runtime.experimentalist.controller import StageOutput
from topdown_agent.runtime.experimentalist.scratch import ScratchPad
from topdown_agent.runtime.experimentalist.stages.llm import reflect as ref_mod
from topdown_agent.runtime.experimentalist.stages.llm._client import LLMCallFailed
from topdown_agent.runtime.experimentalist.stages.llm._ctx import SweepContext
from topdown_agent.runtime.experimentalist.stages.llm.schemas import ReflectNote, ReflectOutput

_HYP = {"knob": "toppic.num_shift", "claim": "x", "mechanism": "m" * 10,
        "expected_direction": "up", "expected_pct": 5, "falsifier": "paired z < 1",
        "confidence": 0.7, "_id": "h-1"}


def _state(child_cfg, pfm, paired, cycle=1, note="", diag=None, parent_diag=None) -> RunState:
    st = RunState(run_id="r", cycle_id=cycle)
    led = T.Ledger(st.trials)
    led.add(T.Trial(trial_id="t-base", cycle_id=0, config={"toppic": {}}, split="A", pfm=100,
                    diagnostics=parent_diag or {}))
    led.add(T.Trial(trial_id="t-new", cycle_id=cycle, config=child_cfg, split="A", pfm=pfm,
                    parent_id="t-base", paired=paired, note=note, diagnostics=diag or {}))
    st.baseline_id, st.incumbent_id = "t-base", "t-base"
    st.metric_history["_active_hypotheses"] = [dict(_HYP)]
    st.metric_history["_active_hyp_cycle"] = cycle
    return st


def _prior() -> StageOutput:
    return StageOutput(metadata={"results": [{"trial_id": "t-new", "proteoform_pass_count": 1}]})


def _no_model(monkeypatch):
    async def fake_call(*, tool_name, schema, system, user):
        return ReflectOutput(note_lines=[])
    monkeypatch.setattr(ref_mod, "call_structured", fake_call)


# exact McNemar: +9/−1 is two-sided p = 22/1024; +3/−2 is one-sided p = 0.5
GAIN = {"ref": "t-base", "gained": 9, "lost": 1, "delta": 8, "z": 2.53,
        "p_gain": 0.0107, "p_loss": 0.999, "p_two_sided": 0.0215}
NOISE = {"ref": "t-base", "gained": 3, "lost": 2, "delta": 1, "z": 0.45,
         "p_gain": 0.5, "p_loss": 0.8125, "p_two_sided": 1.0}


@pytest.mark.asyncio
async def test_resolvable_gain_is_resolved_and_recorded(tmp_path, monkeypatch):
    _no_model(monkeypatch)
    scratch = ScratchPad(tmp_path, "r")
    st = _state({"toppic": {"num_shift": 2}}, 108, GAIN)
    out = await ref_mod.LLMReflectStage(scratch=scratch).run(st, _prior())
    row = out.metadata["verdicts"][0]
    assert row["verdict"] == "resolved_gain" and row["knob"] == "toppic.num_shift"
    assert out.metadata["verdict"] == "provisional_confirmed"       # hypothesis, first time
    notes = scratch.list()
    assert any("toppic.num_shift" in n.content and n.section == "high_leverage" for n in notes)


@pytest.mark.asyncio
async def test_second_consistent_cycle_upgrades_the_hypothesis(tmp_path, monkeypatch):
    _no_model(monkeypatch)
    st = _state({"toppic": {"num_shift": 2}}, 108, GAIN, cycle=2)
    st.metric_history["_verdict_log"] = [{"hypothesis_id": "h-1", "fresh": "provisional_confirmed",
                                          "effective": "provisional_confirmed", "cycle_id": 1}]
    out = await ref_mod.LLMReflectStage().run(st, _prior())
    assert out.metadata["verdict"] == "confirmed"


@pytest.mark.asyncio
async def test_small_difference_is_noise_whatever_the_hypothesis_says(monkeypatch):
    _no_model(monkeypatch)
    st = _state({"toppic": {"num_shift": 2}}, 101, NOISE)
    out = await ref_mod.LLMReflectStage().run(st, _prior())
    assert out.metadata["verdicts"][0]["verdict"] == "noise"
    assert out.metadata["verdict"] == "noisy"


@pytest.mark.asyncio
async def test_four_to_nothing_is_suggestive_not_resolved(monkeypatch):
    """Audit #14: +4/−0 has z = 2 but exact two-sided p = 0.125."""
    from topdown_agent.runtime.experimentalist import evidence as E
    _no_model(monkeypatch)
    paired = {"ref": "t-base", **E.mcnemar({("C", 1.0)}, {("C", 1.0)} | {(f"N{i}", 9.0 + i) for i in range(4)})}
    assert paired["z"] == 2.0 and paired["p_two_sided"] == 0.125
    st = _state({"toppic": {"num_shift": 2}}, 104, paired)
    out = await ref_mod.LLMReflectStage().run(st, _prior())
    assert out.metadata["verdicts"][0]["verdict"] == "suggestive_gain"


@pytest.mark.asyncio
async def test_two_knobs_changed_attributes_nothing(monkeypatch):
    _no_model(monkeypatch)
    st = _state({"toppic": {"num_shift": 2, "mass_error_tolerance": 5}}, 108, GAIN)
    out = await ref_mod.LLMReflectStage().run(st, _prior())
    row = out.metadata["verdicts"][0]
    assert row["verdict"] == "confounded" and row["knob"] is None
    assert out.metadata["verdict"] == "inconclusive"


@pytest.mark.asyncio
async def test_topfd_gain_with_more_isotope_errors_is_suspect(monkeypatch):
    _no_model(monkeypatch)
    st = _state({"toppic": {}, "topfd": {"ecscore_cutoff": 0.0}}, 108, GAIN,
                diag={"isotope_error_fraction": 0.20}, parent_diag={"isotope_error_fraction": 0.05})
    out = await ref_mod.LLMReflectStage().run(st, _prior())
    row = out.metadata["verdicts"][0]
    assert row["verdict"] == "suspect_gain" and "0.05 → 0.20" in row["why"]


@pytest.mark.asyncio
async def test_notes_citing_unseen_numbers_are_dropped(tmp_path, monkeypatch):
    async def fake_call(*, tool_name, schema, system, user):
        return ReflectOutput(note_lines=[
            ReflectNote(section="high_leverage", content="num_shift 2 gained 9 IDs (p=0.0215)"),
            ReflectNote(section="high_leverage", content="num_shift 2 lifts PFM by 37%"),
        ])
    monkeypatch.setattr(ref_mod, "call_structured", fake_call)
    scratch = ScratchPad(tmp_path, "r")
    st = _state({"toppic": {"num_shift": 2}}, 108, GAIN)
    out = await ref_mod.LLMReflectStage(scratch=scratch).run(st, _prior())
    contents = [n.content for n in scratch.list()]
    assert any("gained 9" in c for c in contents)
    assert not any("37%" in c for c in contents)
    assert out.metadata["rejected_notes"][0]["unverifiable"] == ["37"]


@pytest.mark.asyncio
async def test_model_failure_keeps_the_computed_verdict(monkeypatch):
    async def boom(**_):
        raise LLMCallFailed("down")
    monkeypatch.setattr(ref_mod, "call_structured", boom)
    st = _state({"toppic": {"num_shift": 2}}, 108, GAIN)
    out = await ref_mod.LLMReflectStage().run(st, _prior())
    assert out.metadata["verdicts"][0]["verdict"] == "resolved_gain"
    assert out.metadata["fallback_used"] is True


@pytest.mark.asyncio
async def test_classic_proposer_writes_only_factual_notes(tmp_path, monkeypatch):
    async def must_not_run(**_):
        raise AssertionError("model called under proposer=classic")
    monkeypatch.setattr(ref_mod, "call_structured", must_not_run)
    scratch = ScratchPad(tmp_path, "r")
    st = _state({"toppic": {"num_shift": 2}}, 108, GAIN)
    await ref_mod.LLMReflectStage(scratch=scratch, ctx=SweepContext(proposer="classic")).run(st, _prior())
    assert len(scratch.list()) == 1


@pytest.mark.asyncio
async def test_reflect_mirrors_hypotheses_into_metric_history_for_audit(monkeypatch):
    _no_model(monkeypatch)
    st = _state({"toppic": {"num_shift": 2}}, 108, GAIN)
    await ref_mod.LLMReflectStage().run(st, _prior())
    assert st.metric_history["_last_hypotheses"][0]["_id"] == "h-1"


@pytest.mark.asyncio
async def test_reflect_ignores_stale_stash_from_prior_cycle(monkeypatch):
    _no_model(monkeypatch)
    st = _state({"toppic": {"num_shift": 2}}, 108, GAIN, cycle=3)
    st.metric_history["_active_hyp_cycle"] = 2          # written by an earlier cycle
    out = await ref_mod.LLMReflectStage().run(st, _prior())
    assert out.metadata["hypothesis_id"] is None
    assert out.metadata["verdicts"][0]["verdict"] == "resolved_gain"
