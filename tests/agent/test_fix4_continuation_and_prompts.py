"""Fix #4 tests: local-error retry discipline, continuation.notice next_step forwarding, and per-tool registration."""
from __future__ import annotations

from pathlib import Path

from topdown_agent.agent import continuation
from topdown_agent.agent.prompts import SYSTEM_PROMPT
from topdown_agent.runtime.skills import parse_manifest

ROOT = Path(__file__).resolve().parents[2]


def test_system_prompt_keeps_budget_and_local_fix_discipline() -> None:
    assert not hasattr(continuation, "prompt_block")
    retry_line = next(
        line for line in SYSTEM_PROMPT.splitlines() if "预检或校验拒绝、且报错点名了坏文件或补救办法时" in line
    )
    assert "去掉坏文件或按补救办法修好并重提其余部分" in retry_line
    assert "同一错误在修正后再次出现" in retry_line
    assert "不以未改动输入重发" in retry_line and "说明卡在哪一步" in retry_line
    assert "确定性失败" in retry_line and "停止重试" in retry_line
    stop_line = next(line for line in SYSTEM_PROMPT.splitlines() if "仅在真正完成" in line)
    assert "需要用户决定或用户独占输入" in stop_line


from tests.agent.test_conversation_continuation import CFG, call, decision, setup_graph, state  # noqa: F401


def test_tool_integration_skill_requires_immediate_registration_per_tool() -> None:
    skill_dir = ROOT / "topdown_agent" / "skills" / "tool-integration"
    assert (skill_dir / "SUBAGENT.md").is_file()
    body = parse_manifest(skill_dir).body
    assert "register_toolpack" in body
    assert "立即调用 `register_toolpack`" in body
    assert "不要攒到最后" in body
