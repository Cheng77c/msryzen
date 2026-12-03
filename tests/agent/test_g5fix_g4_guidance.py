"""FIX-G4: fourth round of agent-facing guidance (run notice, audit prompt, tool descriptions, result card).

Evidence: /share/jubao/c2-logs/exec/phase5/g5-diag4/A/BUDGET-DIAG.txt items 2/3/5/6, B/REVIEW-DIAG.txt
clusters 6/8, DEC-187. Each case reads the text the model actually receives; the anti-teaching guard
(test_agent_visible_text_has_no_task_data) scans skill cards, tool texts, goal.py (audit/goal prompts) and
run_wake.py (notice_text); the system prompt is not touched.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _card() -> str:
    return (ROOT / "topdown_agent/skills/result-analysis/SKILL.md").read_text(encoding="utf-8")


def _ops() -> str:
    from topdown_agent.agent.tools.edit_workflow import EditWorkflowSchema

    return EditWorkflowSchema.model_fields["ops"].description


def _find_desc() -> str:
    from topdown_agent.agent.tools.find_tools import build_find_tools

    return {t.name: t for t in build_find_tools(object())}["find_tools"].description


def _continuation() -> str:
    from topdown_agent.agent.goal import continuation_prompt

    return continuation_prompt({"objective": "x", "budget": {}})


# 1: known-cause disagreement between tools is recorded and delivered, no endless cross-checks
def test_continuation_prompt_delivers_a_known_cause_disagreement_with_both_numbers() -> None:
    p = _continuation()
    assert re.search(r"cause is already known|known-cause disagreement", p), p
    assert re.search(r"both numbers and that cause", p), p
    assert re.search(r"no further cross-checks", p), p


def test_result_card_records_known_contradictions_and_delivers() -> None:
    c = _card()
    assert "原因已知" in c and "如实记录后交付" in c and "无止境的交叉核验" in c, c


# 2: decoy prefix and count come from the build step's facts, not from reverse-engineering the rule
def test_result_card_reads_decoy_facts() -> None:
    c = _card()
    assert "建库产物里的事实读回执" in c and "不去反推" in c, c


# 3: a missing tool / acquisition mode is confirmed once
def test_find_tools_confirms_missing_tool_and_acquisition_once() -> None:
    f = _find_desc()
    assert "只向用户确认一次" in f and "采集方式" in f and "不再重复确认" in f, f


# 4: key-parameter policy moved from edit_workflow to system prompt
def test_ops_asks_before_changing_a_key_parameter() -> None:
    from topdown_agent.agent.prompts import SYSTEM_PROMPT

    # L2 §10.1 deleted the ask-first rule from edit_workflow; prompts carries default/report policy.
    assert "Do not change a key parameter" not in _ops()
    assert "非默认值要回报" in SYSTEM_PROMPT


# 5: the final reply restates changes and estimates
def test_result_card_final_reply_restates_changes() -> None:
    c = _card()
    interpretation = c.partition("## 结果怎么解读\n")[2].partition("\n## ")[0]
    assert re.search(r"终答[^。\n]*非默认参数[^。\n]*取值[^。\n]*来源", interpretation), interpretation
    assert "自算数字若是估计要注明" in interpretation and "不只留在中途消息里" in interpretation
    assert "非目标模式先问用户" not in c and "目标模式不擅改" not in c, c


# FIX-G6: a missing tool is named in the reply; the guard keeps the text free of task data
def test_find_tools_requires_naming_the_missing_program() -> None:
    f = _find_desc()
    assert "写出该程序的名称" in f and "不要只写「该程序」" in f, f
