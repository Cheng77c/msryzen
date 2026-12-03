"""g6merge7: rvR1 P2-3 and P2-4 on the AutoSearch start check.

P2-3: the refusal of a too-short budget does not steer the model to set budget_from_user; it only
says when that may be declared. P2-4: with the default budget, or one no shorter than it, the
receipt does not caution that the budget may not cover the baseline."""
from __future__ import annotations

import pytest

from tests.agent.test_g6fixr1_autosearch_budget import _with_history, started  # noqa: F401
from tests.agent.test_run_workflow import adapter  # noqa: F401


async def test_the_refusal_only_says_when_budget_from_user_may_be_declared(started, tmp_path) -> None:  # noqa: F811
    await _with_history(started, tmp_path, baseline_s=7200, cycles=[0.5])
    env = await started.call(max_wall_clock_hours=2.0)
    assert env["error_code"] == "BUDGET_TOO_SHORT", env
    msg = env["message"]
    assert "仅当用户明确给出这个时长时才可声明" in msg, msg
    assert "设为 true" not in msg and "再启动" not in msg, msg


@pytest.mark.parametrize("hours", [None, 6.0, 24.0, 48.0])
async def test_no_caution_with_the_default_budget_or_longer(started, hours) -> None:  # noqa: F811
    env = await started.call(**({} if hours is None else {"max_wall_clock_hours": hours}))
    assert env["ok"] is True, env
    assert "可能不足以完成基线" not in env["message"], env["message"]
    assert env["status"] == "background" and "data" not in env and "budget_warning" not in env, env


async def test_a_budget_below_the_default_without_an_estimate_still_cautions(started) -> None:  # noqa: F811
    env = await started.call(max_wall_clock_hours=5.0)
    assert env["ok"] is True and "可能不足以完成基线" in env["message"], env["message"]
