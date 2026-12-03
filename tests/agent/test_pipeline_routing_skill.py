"""TD pipeline routing lives in a skill card; the prompt keeps two lines and a pointer."""
from __future__ import annotations

from topdown_agent.agent.prompts import SYSTEM_PROMPT
from topdown_agent.runtime.knowledge_loader import list_card_index, load_card


def test_the_skill_card_carries_the_decision_tree() -> None:
    body = load_card("pipeline-routing")
    assert body is not None
    assert "管线关键词锁定" in body
    assert "冷启动默认" in body
    assert "严禁跨管线混接" in body
    assert "功能词到工具分派" in body


def test_the_skill_card_is_listed_for_the_agent() -> None:
    assert "pipeline-routing" in dict(list_card_index())


def test_the_prompt_points_at_the_card_instead_of_inlining_it() -> None:
    assert 'load_skill("pipeline-routing")' in SYSTEM_PROMPT
    assert "Pipeline keyword lock" not in SYSTEM_PROMPT
    assert "Functional word → tool dispatch" not in SYSTEM_PROMPT
