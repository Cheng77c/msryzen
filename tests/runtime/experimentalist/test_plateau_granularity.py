"""Plateau is about the run's best per cycle, not every candidate it tried.

`GoalPlateau` documents "last up-to-k cycles' best values", but the history it
reads is appended once per candidate, so a cycle running two candidates writes
two entries. Any exploratory probe that scores low — `fixed_mod=C58` returning 50
against a best of 71 — then reads as a 30% swing and resets the plateau. A search
that explores could therefore never satisfy its own convergence criterion, which
is why fifteen benchmark runs exhausted their cycle budget instead of stopping.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from topdown_agent.runtime.experimentalist.goal_dsl import GoalPlateau


@dataclass
class _State:
    """Minimal GoalState: per-cycle bests, oldest first."""
    per_cycle_best: list[float] = field(default_factory=list)

    def get_metric(self, name):            # pragma: no cover - unused here
        return self.per_cycle_best[-1] if self.per_cycle_best else None

    def get_baseline(self, baseline_id):   # pragma: no cover - unused here
        return None

    def get_metric_history(self, name, k):
        return self.per_cycle_best[-k:]

    def novel_combos_discovered(self):     # pragma: no cover - unused here
        return 0


class TestPlateauUsesCycleBests:
    def test_flat_bests_satisfy_the_goal(self):
        g = GoalPlateau(metric="proteoform_pass_count", cycles=5, eps=0.02)
        assert g.evaluate(_State([71, 71, 71, 71, 71, 72])) is True

    def test_a_real_improvement_still_resets_it(self):
        g = GoalPlateau(metric="proteoform_pass_count", cycles=5, eps=0.02)
        assert g.evaluate(_State([63, 63, 70, 71, 71, 71])) is False

    def test_too_little_history_is_not_a_plateau(self):
        g = GoalPlateau(metric="proteoform_pass_count", cycles=5, eps=0.02)
        assert g.evaluate(_State([71, 71])) is False


class TestHistoryGranularity:
    """The controller must hand the goal one value per cycle."""

    def test_adapter_exposes_per_cycle_bests(self):
        from topdown_agent.runtime.experimentalist.controller import (
            per_cycle_bests,
        )
        # two candidates per cycle; the low one is an exploratory probe
        raw = [63.0, 60.0, 63.0, 60.0, 50.0, 70.0, 71.0, 67.0]
        assert per_cycle_bests(raw, candidates_per_cycle=2) == [63.0, 63.0, 70.0, 71.0]

    def test_an_odd_tail_is_kept_as_its_own_cycle(self):
        from topdown_agent.runtime.experimentalist.controller import (
            per_cycle_bests,
        )
        assert per_cycle_bests([63.0, 60.0, 72.0], candidates_per_cycle=2) == [63.0, 72.0]

    def test_empty_history_stays_empty(self):
        from topdown_agent.runtime.experimentalist.controller import (
            per_cycle_bests,
        )
        assert per_cycle_bests([], candidates_per_cycle=2) == []
