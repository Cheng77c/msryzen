"""Chinese completion word in the status rule (rvQ2 P2-1)."""
from topdown_agent.agent.prompts import SYSTEM_PROMPT


def test_status_rule_names_completion_in_chinese() -> None:
    start = SYSTEM_PROMPT.index("Never assert a status you have not confirmed")
    rule = SYSTEM_PROMPT[start:SYSTEM_PROMPT.index("\n", start)]
    assert "已完成" in rule
    assert "## Status-Check Discipline" not in SYSTEM_PROMPT
