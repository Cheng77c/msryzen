"""DEC-366: without a duration from the user, an AutoSearch start gets a 6 h wall budget."""
from __future__ import annotations

from tests.agent.test_g6fixr1_autosearch_budget import started  # noqa: F401
from tests.agent.test_run_workflow import adapter  # noqa: F401
from topdown_agent.agent.tools.sweep import DEFAULT_WALL_CLOCK_HOURS, StartSweepRunSchema


def test_the_default_wall_budget_is_six_hours() -> None:
    assert DEFAULT_WALL_CLOCK_HOURS == 6.0
    assert StartSweepRunSchema.model_fields["max_wall_clock_hours"].default == 6.0


async def test_a_start_without_a_budget_runs_with_a_six_hour_wall_clock(started) -> None:  # noqa: F811
    env = await started.call()
    assert env["ok"] is True and len(started.calls) == 1, env
    assert started.calls[0]["max_wall_clock_hours"] == 6.0
