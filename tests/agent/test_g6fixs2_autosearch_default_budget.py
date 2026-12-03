"""Without a duration from the user, the AutoSearch budget is set for a same-day delivery:
the baseline and at least two rounds, as a rule no more than 6 hours; the result is then
reported with the option of a new run with a longer budget (DEC-361)."""
from __future__ import annotations

from pathlib import Path

from topdown_agent.agent.tools.sweep import StartSweepRunSchema

ROOT = Path(__file__).resolve().parents[2]


def _texts() -> dict[str, str]:
    return {"description": StartSweepRunSchema.model_fields["max_wall_clock_hours"].description,
            "card": (ROOT / "topdown_agent/skills/autosearch/SKILL.md").read_text(encoding="utf-8")}


def test_the_default_budget_is_for_a_same_day_delivery() -> None:
    for name, text in _texts().items():
        assert "当天交付" in text, name
        assert "不超过 6 小时" in text, name
        assert "至少两轮" in text, name
        assert "另起一次" in text, name
        assert "用户给了时长就按用户的" in text, name
        assert text.count("另起一次") == 1, name


def test_the_earlier_rule_is_not_left_beside_it() -> None:
    d = _texts()["description"]
    # The floor stays (R1), as the lower bound of the same-day budget, not as the rule itself.
    assert "用户没说时，预算至少要能完成基线和一轮搜索" not in d
    assert "按用户可接受的总时长设置" not in d
    assert "不能少于完成基线和一轮搜索所需" in d
    assert StartSweepRunSchema.model_fields["max_wall_clock_hours"].default == 6.0
