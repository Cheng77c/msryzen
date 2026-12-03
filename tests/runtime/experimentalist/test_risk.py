"""Tests for runtime.experimentalist.risk."""
from __future__ import annotations

import json

import pytest

from topdown_agent.runtime.experimentalist.risk import (
    ModifierContext,
    OpRiskSpec,
    RiskAssessor,
    base_risk_for,
    max_risk,
    upgrade,
)


class TestBaseMatrix:
    @pytest.mark.parametrize("rec,blast,expected", [
        ("cheap", "this-run", "safe"),
        ("cheap", "cross-run", "safe"),
        ("cheap", "system-wide", "medium"),
        ("expensive", "this-run", "safe"),
        ("expensive", "cross-run", "medium"),
        ("expensive", "system-wide", "high"),
        ("irreversible", "this-run", "medium"),
        ("irreversible", "cross-run", "high"),
        ("irreversible", "system-wide", "high"),
    ])
    def test_all_cells(self, rec, blast, expected):
        assert base_risk_for(rec, blast) == expected


class TestHelpers:
    def test_max_risk(self):
        assert max_risk("safe", "medium", "high") == "high"
        assert max_risk("safe", "safe") == "safe"

    def test_upgrade(self):
        assert upgrade("safe") == "medium"
        assert upgrade("medium") == "high"
        assert upgrade("high") == "high"   # capped


class TestRuleTable:
    def setup_method(self):
        self.a = RiskAssessor()
        self.ctx = ModifierContext()

    def test_known_safe_op(self):
        r = self.a.assess("p1", "lookup_tool_knowledge", self.ctx)
        assert r.final_risk == "safe"
        assert r.source == "rule_table"
        assert r.modifiers_triggered == ()

    def test_known_high_override(self):
        # propose_knowledge_entry has override='high' even though base would be safe
        r = self.a.assess("p2", "propose_knowledge_entry", self.ctx)
        assert r.final_risk == "high"
        assert r.source == "rule_table+override"

    def test_irreversible_op(self):
        r = self.a.assess("p3", "swap_fasta", self.ctx)
        assert r.final_risk == "high"
        assert "irreversible" in r.recoverability

    def test_unknown_op_defaults_medium(self):
        r = self.a.assess("p4", "unknown_op_xyz", self.ctx)
        assert r.final_risk == "medium"
        assert r.source == "default_unknown"
        assert "defaulting" in r.rationale

    def test_user_override_wins(self):
        a = RiskAssessor(overrides={"submit_toppic": "high"})
        r = a.assess("p5", "submit_toppic", ModifierContext())
        assert r.final_risk == "high"


class TestModifiers:
    def setup_method(self):
        self.a = RiskAssessor()

    def test_budget_critical_upgrades(self):
        ctx = ModifierContext(budget_used_pct=0.85)
        r = self.a.assess("p", "submit_toppic", ctx)
        assert r.final_risk == "medium"  # safe -> medium
        assert "budget_critical" in r.modifiers_triggered

    def test_death_loop_triggers_after_3(self):
        ctx = ModifierContext(op_recent_history=["submit_toppic"] * 3)
        r = self.a.assess("p", "submit_toppic", ctx)
        assert "death_loop" in r.modifiers_triggered
        assert r.final_risk == "medium"

    def test_death_loop_does_not_trigger_at_2(self):
        ctx = ModifierContext(op_recent_history=["submit_toppic"] * 2)
        r = self.a.assess("p", "submit_toppic", ctx)
        assert "death_loop" not in r.modifiers_triggered

    def test_goal_close_only_promotes_medium(self):
        # safe op stays safe even at high progress
        ctx = ModifierContext(goal_progress_pct=0.95)
        r = self.a.assess("p", "submit_toppic", ctx)
        assert "goal_close" not in r.modifiers_triggered

        # medium op gets promoted
        ctx2 = ModifierContext(goal_progress_pct=0.95)
        a2 = RiskAssessor(overrides={"submit_toppic": "medium"})
        r2 = a2.assess("p", "submit_toppic", ctx2)
        assert r2.final_risk == "high"
        assert "goal_close" in r2.modifiers_triggered

    def test_out_of_range_safe_to_medium(self):
        ctx = ModifierContext(out_of_range=True, run_progress_pct=0.5)
        r = self.a.assess("p", "submit_toppic", ctx)
        assert r.final_risk == "medium"
        assert "out_of_range" in r.modifiers_triggered

    def test_out_of_range_skipped_early_run(self):
        # Same as above but in first 20% of run
        ctx = ModifierContext(out_of_range=True, run_progress_pct=0.1)
        r = self.a.assess("p", "submit_toppic", ctx)
        assert "out_of_range" not in r.modifiers_triggered
        assert r.final_risk == "safe"

    def test_multi_modifier_directly_high(self):
        # budget_critical + death_loop both fire on safe op
        ctx = ModifierContext(
            budget_used_pct=0.85,
            op_recent_history=["submit_toppic"] * 3,
        )
        r = self.a.assess("p", "submit_toppic", ctx)
        assert "budget_critical" in r.modifiers_triggered
        assert "death_loop" in r.modifiers_triggered
        assert "multi_modifier" in r.modifiers_triggered
        assert r.final_risk == "high"

    def test_high_op_unaffected_by_modifiers(self):
        # propose_knowledge_entry is already high; modifiers should stay
        # but final remains high (capped)
        ctx = ModifierContext(budget_used_pct=0.9)
        r = self.a.assess("p", "propose_knowledge_entry", ctx)
        assert r.final_risk == "high"


class TestSerialization:
    def test_to_json(self):
        a = RiskAssessor()
        r = a.assess("px", "submit_toppic", ModifierContext(budget_used_pct=0.85))
        data = json.loads(r.to_json())
        assert data["proposal_id"] == "px"
        assert data["op_type"] == "submit_toppic"
        assert data["final_risk"] == "medium"
        assert "budget_critical" in data["modifiers_triggered"]
