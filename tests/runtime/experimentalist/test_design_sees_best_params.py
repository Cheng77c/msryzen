"""Design must be told which parameters achieved the best score, not just the score.

The design prompt carried `Best PFM so far: 66` and a list of tried fingerprints,
but never the configuration behind that 66. The model inferred it from the
fingerprint list and got it wrong — it built two cycles of candidates on a shift
window that had measured three identifications worse than the one that actually
held the best. The revert rule added to the prompt could not help: reverting to
the best configuration is impossible when the best configuration is not shown.
"""
from __future__ import annotations

from topdown_agent.runtime.experimentalist.stages.llm.prompts import (
    render_design_user,
)


def _render(best_params=None):
    return render_design_user(
        cycle_id=3, best_pfm=66.0, recent_history=[63.0, 66.0, 63.0],
        tried_summary="e10s1, e10s2", hypotheses=[], budget_remaining=9,
        best_params=best_params,
    )


class TestBestParamsAreShown:
    def test_best_configuration_appears_in_the_prompt(self):
        text = _render({"num_shift": 2, "mass_error_tolerance": 10.0,
                        "min_shift": -500.0, "max_shift": 500.0})
        assert "num_shift=2" in text
        assert "min_shift=-500.0" in text
        assert "max_shift=500.0" in text

    def test_the_score_is_attached_to_that_configuration(self):
        text = _render({"num_shift": 2})
        assert "66" in text

    def test_internal_keys_are_not_shown(self):
        text = _render({"num_shift": 2, "_plan_kind": "exploit"})
        assert "_plan_kind" not in text

    def test_none_valued_knobs_are_omitted(self):
        """`fixed_mod: null` means unset; printing it invites re-testing it."""
        text = _render({"num_shift": 2, "fixed_mod": None})
        assert "fixed_mod" not in text

    def test_absent_best_params_renders_without_error(self):
        text = _render(None)
        assert "Best PFM" in text


def test_the_stage_actually_passes_it(monkeypatch):
    """A prompt parameter nothing supplies is dead weight; wire it end to end."""
    import asyncio
    from topdown_agent.runtime.experimentalist.checkpoint import RunState
    from topdown_agent.runtime.experimentalist.stages.llm import design as design_mod

    captured = {}

    async def fake_call_structured(*, tool_name, schema, system, user):
        captured["user"] = user
        return schema.model_construct(plans=[])

    monkeypatch.setattr(design_mod, "call_structured", fake_call_structured)
    state = RunState(run_id="r", cycle_id=4)
    state.best_metric_values["proteoform_pass_count"] = 66.0
    state.best_params = {"num_shift": 2, "min_shift": -500.0}

    asyncio.run(design_mod.LLMDesignStage().run(state, None))
    assert "num_shift=2" in captured["user"]
    assert "min_shift=-500.0" in captured["user"]
