"""FIX-G3: third round of agent-facing guidance (tool descriptions, run notice, audit prompt, skill cards).

Evidence per item: /share/jubao/c2-logs/exec/phase5/g5fix3/g3/EVIDENCE.md. Each case reads the text the
model actually receives; the anti-teaching guard (test_agent_visible_text_has_no_task_data) checks the
same files for task data, and the system prompt is not touched (test_prompts length guard).
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _tools_by_name(builder) -> dict:
    return {t.name: t for t in builder(object())}


def _card(name: str) -> str:
    return (ROOT / "topdown_agent/skills" / name / "SKILL.md").read_text(encoding="utf-8")


def _ops() -> str:
    from topdown_agent.agent.tools.edit_workflow import EditWorkflowSchema

    return EditWorkflowSchema.model_fields["ops"].description


def _run_desc() -> str:
    from topdown_agent.agent.tools.run_workflow import build_run_workflow_tools

    return _tools_by_name(build_run_workflow_tools)["run_workflow"].description


def _find_desc() -> str:
    from topdown_agent.agent.tools.find_tools import build_find_tools

    return _tools_by_name(build_find_tools)["find_tools"].description


# 1: "confirm the pairing" means the manifest confirmed in the UI; keys are the file's main name verbatim
def test_propose_samples_says_confirmation_is_the_manifest_not_a_text_reply() -> None:
    d = _ops()
    assert "样本清单界面确认" in d and "not in text reply" in d, d


def test_propose_samples_says_sample_key_is_the_main_name_dots_kept() -> None:
    d = _ops()
    assert "sample_key 逐字取文件主名保点" in d, d


def test_run_workflow_description_ties_pairing_confirmation_to_the_manifest() -> None:
    # Moved to sample-manifest card & edit_workflow ops per L2 §10.2
    c = _card("sample-manifest")
    assert re.search(r"确认对应关系|对应关系.{0,12}确认", c) and "样本清单界面" in c, c
    assert "sample_key" in _ops() and "样本清单界面确认" in _ops(), _ops()


def test_sample_manifest_card_defines_confirm_and_key_spelling() -> None:
    c = _card("sample-manifest")
    assert re.search(r"确认对应关系|对应关系.{0,12}确认", c), c
    assert "不是在回复里写文字" in c or "不是发一段文字" in c, c
    assert "逐字" in c and "含点" in c, c


# 2: do not re-read an unchanged result table; compute every count in one script
def test_result_card_has_read_once_rule() -> None:
    c = _card("result-analysis")
    assert "读过且没有变化" in c and "一次脚本" in c, c
    assert "不追查" in c, c


# 3: a matching template is loaded, not hand-built
def test_template_match_is_loaded_before_hand_building() -> None:
    wf = _card("workflow-authoring")
    tpl = (ROOT / "topdown_agent/skills/workflow-authoring/references/templates.md").read_text(encoding="utf-8")
    assert "load_template" in wf and "不要用 `add_step`" in tpl, tpl
    f = _find_desc()
    assert "模板" in f and "优先" in f and "load_template" in f, f


# 4: claim strength follows the self-check
def test_update_goal_blocks_claim_over_an_open_contradiction() -> None:
    from topdown_agent.agent.tools.goal import UpdateGoalSchema, build_goal_tools

    d = _tools_by_name(build_goal_tools)["update_goal"].description
    assert "audit_passed" not in UpdateGoalSchema.model_fields
    assert re.search(r"unresolved|still open", d) and re.search(r"contradict", d), d
    assert re.search(r"not (stronger|more certain)|no stronger", d), d
    assert "recommendation" in d, d


def test_goal_prompt_blocks_claim_over_an_open_contradiction() -> None:
    from topdown_agent.agent.goal import prompt_block

    p = prompt_block({"objective": "x", "budget": {}})
    assert re.search(r"contradiction", p), p
    assert re.search(r"headline.{0,40}recommendation|recommendation.{0,40}headline", p), p


# 5: before calling a result real or reliable, read the step log and the warnings
def test_result_card_requires_log_before_real_or_reliable() -> None:
    c = _card("result-analysis")
    assert "真实" in c and "可靠" in c and "日志" in c and "告警" in c, c


# 6: a requested run is submitted; an unavailable tool is claimed only from a tool result
def test_run_workflow_description_requires_submitting_a_requested_run() -> None:
    d = _run_desc()
    assert "用户要求运行" in d and "提交" in d and "预检" in d, d
    assert "没有提交" in d or "未提交" in d, d


def test_unavailable_tool_claims_need_a_tool_result() -> None:
    f = _find_desc()
    assert re.search(r"查过|返回", f) and "没有查过" in f, f
    d = _run_desc()
    assert "工具返回" in d, d


# FIX-GD8: "stop after answering" must not suppress the input check when the user asked for a failure cause
def test_result_card_cause_question_exempts_answer_and_stop() -> None:
    c = _card("result-analysis")
    assert re.search(r"答完即止.{0,60}只有用户要求时才继续。用户问失败原因时不适用.{0,40}输入文件", c), c
