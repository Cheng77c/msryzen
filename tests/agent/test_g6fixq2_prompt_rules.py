"""Prompt rules: on-demand skill loading, batched read-only calls, English
AutoSearch routing triggers."""
from topdown_agent.agent.prompts import _SKILL_USAGE_RULES, SYSTEM_PROMPT


def _autosearch_para() -> str:
    start = SYSTEM_PROMPT.index("## 场景入口")
    return next(
        line for line in SYSTEM_PROMPT[start:].splitlines() if "AutoSearch" in line
    )


def test_skill_loading_is_on_demand() -> None:
    from topdown_agent.agent.prompt_budget import MAX_SKILL_LOADS_PER_SEGMENT

    assert _SKILL_USAGE_RULES in SYSTEM_PROMPT
    r = _SKILL_USAGE_RULES
    assert "多个都符合就都读" not in r
    assert "最相关的那一张" in r
    assert f"最多装 {MAX_SKILL_LOADS_PER_SEGMENT} 张" in r
    assert "不重读" in r and "SKILL.md" in r


def test_readonly_calls_are_batched() -> None:
    assert "互不依赖的只读查看" in SYSTEM_PROMPT
    assert "同一轮" in SYSTEM_PROMPT and "并行调用" in SYSTEM_PROMPT


def test_autosearch_routing_has_english_triggers() -> None:
    p = _autosearch_para()
    assert "跑一晚上优化参数" in p  # existing trigger kept
    for phrase in ("optimize … parameters for a run", "held-out"):
        assert phrase in p, phrase
