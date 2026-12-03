"""Narrow English AutoSearch trigger (rvQ2 P2-2)."""
from topdown_agent.agent.prompts import SYSTEM_PROMPT


def test_autosearch_english_trigger_is_narrow() -> None:
    start = SYSTEM_PROMPT.index("## 场景入口")
    para = next(
        line for line in SYSTEM_PROMPT[start:].splitlines() if "AutoSearch" in line
    )
    assert "parameter optimization" not in para
    assert "optimize … parameters for a run" in para
    assert "held-out" in para
