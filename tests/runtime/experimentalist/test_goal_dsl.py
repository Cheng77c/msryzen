"""Tests for runtime.experimentalist.goal_dsl."""
from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from topdown_agent.runtime.experimentalist.goal_dsl import (
    GoalAll,
    GoalAny,
    GoalComparative,
    GoalExploratory,
    GoalPlateau,
    GoalThreshold,
    parse_goal,
)


@dataclass
class FakeState:
    metrics: dict[str, float] = field(default_factory=dict)
    baselines: dict[str, float] = field(default_factory=dict)
    history: dict[str, list[float]] = field(default_factory=dict)
    novel: int = 0

    def get_metric(self, name: str) -> float | None:
        return self.metrics.get(name)

    def get_baseline(self, baseline_id: str) -> float | None:
        return self.baselines.get(baseline_id)

    def get_metric_history(self, name: str, k: int) -> list[float]:
        h = self.history.get(name, [])
        return h[-k:]

    def novel_combos_discovered(self) -> int:
        return self.novel


class TestGoalThreshold:
    def test_ge_met(self):
        g = GoalThreshold("pfm", ">=", 1800)
        assert g.evaluate(FakeState(metrics={"pfm": 1800}))
        assert g.evaluate(FakeState(metrics={"pfm": 2000}))

    def test_ge_not_met(self):
        g = GoalThreshold("pfm", ">=", 1800)
        assert not g.evaluate(FakeState(metrics={"pfm": 1700}))

    def test_missing_metric(self):
        g = GoalThreshold("pfm", ">=", 1800)
        assert not g.evaluate(FakeState())
        assert g.progress_pct(FakeState()) == 0.0

    def test_progress_ge(self):
        g = GoalThreshold("pfm", ">=", 1000)
        assert g.progress_pct(FakeState(metrics={"pfm": 500})) == 50.0
        assert g.progress_pct(FakeState(metrics={"pfm": 1500})) == 100.0

    def test_le(self):
        g = GoalThreshold("fdr", "<=", 0.01)
        assert g.evaluate(FakeState(metrics={"fdr": 0.005}))
        assert not g.evaluate(FakeState(metrics={"fdr": 0.02}))


class TestGoalComparative:
    def test_met(self):
        g = GoalComparative("pfm", ">=", "tabb", 5.0)
        # baseline=1000, target = 1050
        assert g.evaluate(FakeState(metrics={"pfm": 1100}, baselines={"tabb": 1000}))

    def test_not_met(self):
        g = GoalComparative("pfm", ">=", "tabb", 5.0)
        assert not g.evaluate(FakeState(metrics={"pfm": 1040}, baselines={"tabb": 1000}))

    def test_missing_baseline(self):
        g = GoalComparative("pfm", ">=", "tabb", 5.0)
        assert not g.evaluate(FakeState(metrics={"pfm": 1100}))

    def test_progress(self):
        g = GoalComparative("pfm", ">=", "tabb", 5.0)
        # target = 1050; current=525 → 50%
        assert g.progress_pct(FakeState(metrics={"pfm": 525}, baselines={"tabb": 1000})) == 50.0


class TestGoalPlateau:
    def test_flat_history_triggers(self):
        g = GoalPlateau("pfm", cycles=3, eps=0.01)
        # 4 values: baseline=100, then 3 within 1%
        s = FakeState(history={"pfm": [100.0, 100.5, 100.2, 99.8]})
        assert g.evaluate(s)

    def test_improvement_breaks_plateau(self):
        g = GoalPlateau("pfm", cycles=3, eps=0.01)
        s = FakeState(history={"pfm": [100.0, 100.5, 100.2, 105.0]})
        assert not g.evaluate(s)

    def test_insufficient_history(self):
        g = GoalPlateau("pfm", cycles=3, eps=0.01)
        s = FakeState(history={"pfm": [100.0, 100.5]})
        assert not g.evaluate(s)


class TestGoalExploratory:
    def test_met(self):
        g = GoalExploratory("novel_param_combos", 10)
        assert g.evaluate(FakeState(novel=10))
        assert g.evaluate(FakeState(novel=15))

    def test_progress(self):
        g = GoalExploratory("novel_param_combos", 10)
        assert g.progress_pct(FakeState(novel=3)) == 30.0
        assert g.progress_pct(FakeState(novel=15)) == 100.0


class TestComposite:
    def test_any_one_child(self):
        g = GoalAny(
            children=(
                GoalThreshold("pfm", ">=", 1800),
                GoalThreshold("fdr", "<=", 0.005),
            )
        )
        # Neither met
        assert not g.evaluate(FakeState(metrics={"pfm": 1000, "fdr": 0.01}))
        # First met
        assert g.evaluate(FakeState(metrics={"pfm": 1900, "fdr": 0.01}))
        # Second met
        assert g.evaluate(FakeState(metrics={"pfm": 1000, "fdr": 0.001}))

    def test_all_requires_both(self):
        g = GoalAll(
            children=(
                GoalThreshold("pfm", ">=", 1800),
                GoalThreshold("fdr", "<=", 0.01),
            )
        )
        assert not g.evaluate(FakeState(metrics={"pfm": 1900, "fdr": 0.02}))
        assert g.evaluate(FakeState(metrics={"pfm": 1900, "fdr": 0.005}))

    def test_any_progress_is_max(self):
        g = GoalAny(
            children=(
                GoalThreshold("pfm", ">=", 1000),
                GoalThreshold("pfm", ">=", 100),
            )
        )
        # 50 → 5% on big goal, 50% on small goal
        assert g.progress_pct(FakeState(metrics={"pfm": 50})) == 50.0

    def test_all_progress_is_min(self):
        g = GoalAll(
            children=(
                GoalThreshold("pfm", ">=", 1000),
                GoalThreshold("pfm", ">=", 100),
            )
        )
        # 50 → 5% on big goal, 50% on small goal; AND takes min
        assert g.progress_pct(FakeState(metrics={"pfm": 50})) == 5.0


class TestParser:
    def test_threshold(self):
        g = parse_goal({"threshold": {"metric": "pfm", "op": ">=", "value": 1800}})
        assert isinstance(g, GoalThreshold)
        assert g.metric == "pfm"
        assert g.value == 1800

    def test_comparative(self):
        g = parse_goal({
            "comparative": {
                "metric": "pfm", "op": ">=",
                "baseline_id": "tabb", "delta_pct": 5.0,
            }
        })
        assert isinstance(g, GoalComparative)
        assert g.baseline_id == "tabb"
        assert g.delta_pct == 5.0

    def test_plateau(self):
        g = parse_goal({"plateau": {"metric": "pfm", "cycles": 5, "eps": 0.01}})
        assert isinstance(g, GoalPlateau)
        assert g.cycles == 5

    def test_exploratory(self):
        g = parse_goal({"exploratory": {"target": "novel_param_combos", "n": 10}})
        assert isinstance(g, GoalExploratory)
        assert g.n == 10

    def test_composite_any(self):
        g = parse_goal({
            "any": [
                {"threshold": {"metric": "pfm", "op": ">=", "value": 1800}},
                {"plateau": {"metric": "pfm", "cycles": 3, "eps": 0.01}},
            ]
        })
        assert isinstance(g, GoalAny)
        assert len(g.children) == 2

    def test_composite_all_nested(self):
        g = parse_goal({
            "all": [
                {"threshold": {"metric": "pfm", "op": ">=", "value": 1800}},
                {"any": [
                    {"threshold": {"metric": "fdr", "op": "<=", "value": 0.01}},
                    {"threshold": {"metric": "fdr", "op": "<=", "value": 0.05}},
                ]},
            ]
        })
        assert isinstance(g, GoalAll)
        assert isinstance(g.children[1], GoalAny)

    def test_invalid_op_threshold(self):
        with pytest.raises(ValueError, match="threshold.op"):
            parse_goal({"threshold": {"metric": "x", "op": "!=", "value": 1}})

    def test_invalid_op_comparative(self):
        with pytest.raises(ValueError, match="comparative.op"):
            parse_goal({"comparative": {
                "metric": "x", "op": "<=", "baseline_id": "b", "delta_pct": 5.0,
            }})

    def test_unknown_key(self):
        with pytest.raises(ValueError, match="Unknown goal key"):
            parse_goal({"foo": {}})

    def test_empty_composite(self):
        with pytest.raises(ValueError, match="non-empty list"):
            parse_goal({"all": []})

    def test_multi_key_dict(self):
        with pytest.raises(ValueError, match="single-key dict"):
            parse_goal({"threshold": {}, "extra": {}})
