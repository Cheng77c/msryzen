"""Rules the search needs but the heuristics did not state.

Two gaps surfaced watching a run cycle by cycle. A change measured worse than the
configuration it came from stayed in the base for every later candidate — the run
recovered only because a second knob happened to interact positively, not because
it reverted. And when two configurations tie for best, nothing said which one to
build on, so the anchor could drift toward the more heavily modified of the two.
"""
from __future__ import annotations

from topdown_agent.runtime.experimentalist.stages.llm.prompts import (
    render_design_system,
)


class TestRevertRuleIsStated:
    def test_design_prompt_tells_the_model_to_revert_a_losing_change(self):
        text = render_design_system()
        assert "退回" in text
        assert "更差" in text

    def test_tie_break_prefers_the_configuration_nearer_the_default(self):
        text = render_design_system()
        assert "并列" in text
        assert "默认" in text


class TestMeasuredLeverageIsHonest:
    """A single sample's result must not be presented as a general rule."""

    def test_shift_window_heuristic_reports_both_directions(self):
        from topdown_agent.runtime.experimentalist.knobs import KNOB_BY_NAME
        h = KNOB_BY_NAME["max_shift"].heuristic
        assert "组蛋白" in h and "豌豆" in h, "both measured samples must appear"
        assert "取决于" in h, "the heuristic must say the sign is sample-dependent"
