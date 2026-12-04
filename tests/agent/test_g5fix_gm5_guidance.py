"""FIX-GM5 (D): goal-mode guidance on sample lists; non-goal behaviour unchanged."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _skill() -> str:
    return (ROOT / "topdown_agent/skills/sample-manifest/SKILL.md").read_text(encoding="utf-8")


def test_skill_has_the_goal_mode_branch_and_keeps_the_user_confirmation_rule() -> None:
    s = _skill()
    assert "目标模式例外" in s and "不提交清单，按文件直接处理" in s and "分组假设" in s
    assert "清单只能由用户确认，你不能确认" in s and "非目标模式照常规流程提交并等确认" in s


def test_system_prompt_mentions_both_modes_and_did_not_grow() -> None:
    from topdown_agent.agent.prompts import SYSTEM_PROMPT

    assert "按卡内规则决定是否提交清单确认" in SYSTEM_PROMPT
    assert 'load_skill("sample-manifest")' in SYSTEM_PROMPT and "提交清单" in SYSTEM_PROMPT


def test_goal_mode_text_only_appears_in_the_goal_block() -> None:
    from topdown_agent.agent import run_wake

    assert "do not propose a list" not in run_wake.notice_text("{}")
