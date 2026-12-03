"""Fix #3 regression tests: review_prompt ordering & budget, skill registration order, and U-1 stop-loss."""
from __future__ import annotations

from pathlib import Path

from topdown_agent.agent import continuation
from topdown_agent.agent.prompts import SYSTEM_PROMPT
from topdown_agent.runtime.skills import parse_manifest

ROOT = Path(__file__).resolve().parents[2]


def test_tool_integration_skill_requires_workflow_pass_before_register_and_teaches_reopen() -> None:
    skill_dir = ROOT / "topdown_agent" / "skills" / "tool-integration"
    parent_body = parse_manifest(skill_dir).body
    sub_body = (skill_dir / "SUBAGENT.md").read_text(encoding="utf-8")

    assert "严禁未过 `check` 与核对就注册" in sub_body
    assert "action='check'" in sub_body and "trial_report.py" in sub_body
    assert "立即调用 `register_toolpack`" in parent_body
    assert "不要攒到最后" in parent_body
    assert "无示例看 `startup`" in sub_body

    assert "不另起名" in parent_body
    assert "reopen" in parent_body and "replace=True" in parent_body


def test_rvbu5_u1_stop_loss_adjacency_and_system_prompt_budget_preserved() -> None:
    assert not hasattr(continuation, "prompt_block")
    retry_line = next(line for line in SYSTEM_PROMPT.splitlines() if "同一错误在修正后再次出现" in line)
    assert "不以未改动输入重发" in retry_line
    assert "确定性失败" in retry_line
    assert "停止重试" in retry_line
