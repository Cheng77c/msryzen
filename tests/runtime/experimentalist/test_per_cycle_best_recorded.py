"""The cycle boundary must be recorded, not inferred from a count.

The first attempt at this divided the number of metric values by the number of
cycles. A fifteen-cycle run wrote 29 values — most cycles ran two candidates, one
ran a single one — so the division yielded 1 and the fold became a no-op. The run
then sat at exactly 77 for ten consecutive cycles and still reported
`cycle_cap_hit` rather than converging, because the plateau goal was reading
per-candidate values again.
"""
from __future__ import annotations

from topdown_agent.runtime.experimentalist.checkpoint import RunState
from topdown_agent.runtime.experimentalist.controller import (
    PER_CYCLE_BEST_KEY, RunStateGoalAdapter, record_cycle_best,
)

METRIC = "proteoform_pass_count"


class TestRecording:
    def test_cycle_best_is_appended_once_per_cycle(self):
        state = RunState(run_id="r", cycle_id=1)
        state.metric_history[METRIC] = [63.0, 66.0]
        record_cycle_best(state, METRIC, candidates=2)
        assert state.metric_history[PER_CYCLE_BEST_KEY] == [66.0]

    def test_an_uneven_cycle_is_handled(self):
        """One cycle with three candidates, the next with one."""
        state = RunState(run_id="r", cycle_id=1)
        state.metric_history[METRIC] = [63.0, 66.0, 60.0]
        record_cycle_best(state, METRIC, candidates=3)
        state.metric_history[METRIC].append(70.0)
        state.cycle_id = 2
        record_cycle_best(state, METRIC, candidates=1)
        assert state.metric_history[PER_CYCLE_BEST_KEY] == [66.0, 70.0]

    def test_a_degraded_cycle_records_nothing(self):
        state = RunState(run_id="r", cycle_id=1)
        state.metric_history[METRIC] = [63.0]
        record_cycle_best(state, METRIC, candidates=1)
        state.cycle_id = 2
        record_cycle_best(state, METRIC, candidates=0)
        assert state.metric_history[PER_CYCLE_BEST_KEY] == [63.0]


class TestAdapterPrefersTheRecord:
    def test_history_comes_from_the_recorded_bests(self):
        state = RunState(run_id="r", cycle_id=3)
        state.metric_history[METRIC] = [63.0, 66.0, 50.0, 70.0, 71.0, 75.0]
        state.metric_history[PER_CYCLE_BEST_KEY] = [66.0, 70.0, 75.0]
        got = RunStateGoalAdapter(state=state).get_metric_history(METRIC, 3)
        assert got == [66.0, 70.0, 75.0]

    def test_ten_flat_cycles_satisfy_the_plateau_goal(self):
        """The shape the SW620 pea run actually produced: 77 held for ten cycles."""
        from topdown_agent.runtime.experimentalist.goal_dsl import GoalPlateau
        state = RunState(run_id="r", cycle_id=15)
        state.metric_history[PER_CYCLE_BEST_KEY] = [
            66.0, 70.0, 75.0, 76.0, 77.0] + [77.0] * 10
        goal = GoalPlateau(metric=METRIC, cycles=5, eps=0.02)
        assert goal.evaluate(RunStateGoalAdapter(state=state)) is True
