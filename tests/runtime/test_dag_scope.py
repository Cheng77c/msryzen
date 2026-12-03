"""dag_plan.plan_scope — which steps a run executes and which it reuses (P14/P15).

Case ③ (NOTES §5.3): `scope=from` pruned the upstream search out of the graph,
so the resumed validate bound nothing (and a binding to `search` named a step
that was gone); a whole-graph run ignored the pinned search and recomputed it
for 15 minutes. The plan keeps what a run reads as *reused* instead.
"""
from __future__ import annotations

import pytest

from topdown_agent.runtime.dag_plan import plan_scope

LFQ = ["search", "validate", "report", "quant"]
CHAIN = [("search", "validate"), ("validate", "report"), ("report", "quant")]


def test_resuming_from_a_step_reuses_every_completed_ancestor() -> None:
    plan = plan_scope(LFQ, CHAIN, scope="forward", target="report",
                      completed={"search", "validate"})
    assert plan.run == ("report", "quant")
    assert plan.reused == {"search": "latest", "validate": "latest"}
    assert plan.skipped == ()


def test_a_pinned_run_wins_over_the_latest_one() -> None:
    plan = plan_scope(LFQ, CHAIN, scope="single", target="quant",
                      pinned={"report"}, completed={"search", "validate", "report"})
    assert plan.run == ("quant",)
    assert plan.reused == {"search": "latest", "validate": "latest", "report": "pinned"}


def test_a_direct_upstream_with_nothing_to_reuse_is_refused() -> None:
    with pytest.raises(ValueError, match="step validate: upstream search"):
        plan_scope(LFQ, CHAIN, scope="forward", target="validate")


def test_a_far_ancestor_with_nothing_to_reuse_is_left_out() -> None:
    plan = plan_scope(LFQ, CHAIN, scope="single", target="report",
                      completed={"validate"})
    assert plan.reused == {"validate": "latest"}
    assert plan.skipped == ("search", "quant")


def test_an_explicit_binding_counts_as_an_upstream() -> None:
    """quant reads the search's products through a binding, not an edge, so
    resuming it needs them as much as the report's."""
    deps = [*CHAIN, ("search", "quant")]
    with pytest.raises(ValueError, match="upstream search"):
        plan_scope(LFQ, deps, scope="single", target="quant", completed={"report"})
    plan = plan_scope(LFQ, deps, scope="single", target="quant",
                      completed={"report", "search"})
    assert plan.reused == {"search": "latest", "report": "latest"}


def test_a_whole_graph_run_reuses_the_pinned_step_and_runs_the_rest() -> None:
    plan = plan_scope(LFQ, CHAIN, scope=None, pinned={"search"})
    assert plan.run == ("validate", "report", "quant")
    assert plan.reused == {"search": "pinned"}


def test_a_step_that_only_feeds_pinned_steps_is_left_out() -> None:
    plan = plan_scope(LFQ, CHAIN, scope=None, pinned={"report"})
    assert plan.run == ("quant",)
    assert plan.reused == {"report": "pinned"}
    assert plan.skipped == ("search", "validate")


def test_without_pins_a_whole_graph_run_runs_everything() -> None:
    assert plan_scope(LFQ, CHAIN, scope=None).run == tuple(LFQ)


def test_nothing_left_to_run_is_refused() -> None:
    with pytest.raises(ValueError, match="nothing would run"):
        plan_scope(LFQ, CHAIN, scope=None, pinned={"quant"})


def test_a_pin_on_a_run_that_did_not_complete_is_refused() -> None:
    with pytest.raises(ValueError, match="pinned run of step search"):
        plan_scope(LFQ, CHAIN, scope=None, broken_pins={"search"})
    with pytest.raises(ValueError, match="pinned run of step search"):
        plan_scope(LFQ, CHAIN, scope="forward", target="validate",
                   broken_pins={"search"}, completed={"search"})


def test_to_target_runs_the_ancestors_and_reuses_nothing() -> None:
    plan = plan_scope(LFQ, CHAIN, scope="to_target", target="report",
                      pinned={"search"}, completed={"search"})
    assert plan.run == ("search", "validate", "report")
    assert plan.reused == {}
    assert plan.skipped == ("quant",)


def test_an_unknown_scope_is_refused() -> None:
    with pytest.raises(ValueError, match="scope"):
        plan_scope(LFQ, CHAIN, scope="sideways", target="report")
