"""FIX-G7: guidance on reading results, loading skills and naming a number's source.

Evidence: /share/jubao/c2-logs/exec/phase5/g5-diag6/A/DIAG.txt item 5, A/over-runs-cluster.txt,
B/REVIEW-DIAG.txt items 4 and 5. The texts are the ones the model receives (run-end notice, result card,
load_skill description); the system prompt is not touched. Wording is generic - no task or tool names.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _card() -> str:
    return (ROOT / "topdown_agent/skills/result-analysis/SKILL.md").read_text(encoding="utf-8")


def _load_skill_desc() -> str:
    from topdown_agent.agent.tools.knowledge import build_knowledge_tools

    return {t.name: t for t in build_knowledge_tools(object())}["load_skill"].description


# 2: read recorded facts first, query a truncated big file by condition instead of paging through it
def test_result_card_reads_facts_first_and_queries_by_condition() -> None:
    c = _card()
    assert "先读步骤事实与摘要" in c and "不反复分页通读" in c and "按条件查询" in c, c


# 3: skills are loaded as the current step needs them
def test_load_skill_description_forbids_bulk_parallel_loading() -> None:
    d = _load_skill_desc()
    assert "不要一次并行加载" in d and "与当前步骤无关" in d, d


# 4: the source file of an error-rate / decoy number is named
def test_result_card_names_the_source_of_error_rate_numbers() -> None:
    c = _card()
    assert "说明出处" in c and "不自拼表格当作筛选结果" in c, c
