"""LLM Gap stage — ranks the active block's knobs from the ledger's evidence."""
from __future__ import annotations

import pytest

from topdown_agent.runtime.experimentalist import trials as T
from topdown_agent.runtime.experimentalist.checkpoint import RunState
from topdown_agent.runtime.experimentalist.stages.llm import gap as gap_mod
from topdown_agent.runtime.experimentalist.stages.llm._client import LLMCallFailed
from topdown_agent.runtime.experimentalist.stages.llm._ctx import SweepContext
from topdown_agent.runtime.experimentalist.stages.llm.schemas import GapOutput


def _state() -> RunState:
    st = RunState(run_id="r", cycle_id=2)
    led = T.Ledger(st.trials)
    led.add(T.Trial(trial_id="t-base", cycle_id=0, config={"toppic": {}}, split="full", pfm=120))
    led.add(T.Trial(trial_id="t-e5", cycle_id=1, config={"toppic": {"mass_error_tolerance": 5}},
                    split="full", pfm=135, parent_id="t-base",
                    paired={"ref": "t-base", "gained": 17, "lost": 2, "delta": 15, "z": 3.44,
                            "p_gain": 0.000364, "p_loss": 1.0, "p_two_sided": 0.000729}))
    st.baseline_id, st.incumbent_id = "t-base", "t-e5"
    st.evidence["mass_error"] = {"n": 12, "median_ppm": 1.2, "sigma_ppm": 0.8,
                                 "p95_abs_ppm": 3.1, "tolerance_ppm": 10,
                                 "suggested_tolerance_ppm": 4}
    return st


@pytest.mark.asyncio
async def test_gap_emits_ranked_knobs(monkeypatch):
    captured = {}

    async def fake_call(*, tool_name, schema, system, user):
        captured["user"] = user
        return GapOutput(knobs=[
            {"name": "toppic.num_shift", "rationale": "未试过 2", "values": [2]},
        ])
    monkeypatch.setattr(gap_mod, "call_structured", fake_call)

    st = _state()
    out = await gap_mod.LLMGapStage().run(st, None)
    assert out.metadata["gaps"][0]["name"] == "toppic.num_shift"
    user = captured["user"]
    assert "135" in user and "+17/−2, p=0.000729" in user   # the incumbent and its paired evidence
    assert "toppic.mass_error_tolerance" in user        # the single-knob effect table
    assert "4 ppm" in user                              # the measured tolerance prior
    # the ranking and its prior values travel to Acquire through state, tagged by cycle
    assert st.metric_history["_gap_knobs"][0]["values"] == [2]
    assert st.metric_history["_gap_cycle"] == 2


@pytest.mark.asyncio
async def test_gap_should_stop_signal_propagated(monkeypatch):
    async def fake_call(*, tool_name, schema, system, user):
        return GapOutput(knobs=[{"name": "x", "rationale": "y"}], should_stop=True)
    monkeypatch.setattr(gap_mod, "call_structured", fake_call)
    out = await gap_mod.LLMGapStage().run(_state(), None)
    assert out.metadata.get("should_stop") is True


@pytest.mark.asyncio
async def test_model_failure_is_recorded_not_raised(monkeypatch):
    async def boom(**_):
        raise LLMCallFailed("timeout")
    monkeypatch.setattr(gap_mod, "call_structured", boom)
    out = await gap_mod.LLMGapStage().run(_state(), None)
    assert out.metadata["fallback_used"] is True and out.metadata["gaps"] == []


@pytest.mark.asyncio
async def test_converged_schedule_stops_proposing(monkeypatch):
    async def must_not_run(**_):
        raise AssertionError("no block left; the model must not be asked")
    monkeypatch.setattr(gap_mod, "call_structured", must_not_run)
    st = _state()
    st.scheduler = {"order": ["toppic"], "block": "toppic", "cycles": 0, "stall": 0,
                    "improved_in_visit": False, "fruitless": {"toppic": 2},
                    "exhausted": ["toppic"], "log": []}
    out = await gap_mod.LLMGapStage(ctx=SweepContext()).run(st, None)
    assert out.metadata["should_stop"] is True and out.metadata["block"] is None


@pytest.mark.asyncio
async def test_gap_forwards_ptm_min_occurrences_and_filters_sav_clues(tmp_path, monkeypatch):
    tsv = tmp_path / "sav_2hit_toppic_proteoform.tsv"
    hdr = (
        "Data file name\tProtein accession\tDatabase protein sequence\tProteoform\t"
        "Proteoform mass\t# Unexpected modifications\tUnexpected modifications\tProteoform-level Q-value\n"
    )
    rows = "".join(
        f"d\tP{i}\tMKGGGG\tM.K(GGGG)[+30.0106]\t{1000 + i}\t1\t+30.0106:[3-6]\t0.0\n"
        for i in range(2)
    )
    tsv.write_text(hdr + rows, encoding="utf-8")

    st = _state()
    st.trials.append(T.Trial(
        trial_id="t-shift", cycle_id=1, config={"toppic": {"num_shift": 2}},
        split="full", pfm=120, result_tsv=str(tsv),
    ).to_dict())
    st.metric_history["_shift_masses"] = [30.0106, 30.0106]
    st.metric_history["_shift_evidence"] = "累计搜索报告 2 个未知质量偏移。反复出现但无法解释的质量：+30.0106×2。"

    captured: dict = {}
    orig_render = gap_mod.render_gap_user

    def spy_render(**kwargs):
        captured["kwargs"] = dict(kwargs)
        return orig_render(**kwargs)

    async def fake_call(*, tool_name, schema, system, user):
        captured["user"] = user
        return GapOutput(knobs=[{"name": "toppic.num_shift", "rationale": "check sav", "values": [2]}])

    monkeypatch.setattr(gap_mod, "render_gap_user", spy_render)
    monkeypatch.setattr(gap_mod, "call_structured", fake_call)

    # Unset threshold preserves default behavior (min_occurrences=None forwarded).
    await gap_mod.LLMGapStage().run(st, None)
    assert "min_occurrences" in captured["kwargs"]
    assert captured["kwargs"]["min_occurrences"] is None
    assert "候选 SAV" not in captured["user"]

    # Explicit threshold 2 forwards min_occurrences=2 and surfaces 2-hit SAV clue.
    st.metric_history["_ptm_min_occurrences"] = 2
    await gap_mod.LLMGapStage().run(st, None)
    assert captured["kwargs"]["min_occurrences"] == 2
    assert "候选 SAV" in captured["user"] and "G→S" in captured["user"]

    # Explicit threshold 3 suppresses 2-hit SAV clue.
    st.metric_history["_ptm_min_occurrences"] = 3
    await gap_mod.LLMGapStage().run(st, None)
    assert captured["kwargs"]["min_occurrences"] == 3
    assert "候选 SAV" not in captured["user"]
