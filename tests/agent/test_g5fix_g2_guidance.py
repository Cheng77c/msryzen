"""FIX-G2: second round of agent-facing guidance (tool descriptions, run notice, skill card).

Evidence per item: /share/jubao/c2-logs/exec/phase5/g5fix2/g2/EVIDENCE.md. Each case reads the text the
model actually receives; the anti-teaching guard (test_agent_visible_text_has_no_task_data) checks the
same files for task data, and the system prompt is not touched (test_prompts length guard).
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _desc(builder) -> str:
    (tool,) = builder(object())
    return tool.description


def _tools_by_name(builder) -> dict:
    return {t.name: t for t in builder(object())}


def _card(name: str) -> str:
    return (ROOT / "topdown_agent/skills" / name / "SKILL.md").read_text(encoding="utf-8")


# 2: a missing tool is told to the user first; the final reply names what is unavailable
def test_run_workflow_description_asks_before_switching_route_when_a_tool_is_missing() -> None:
    from topdown_agent.agent.tools.run_workflow import build_run_workflow_tools

    d = _desc(build_run_workflow_tools)
    assert "不可用" in d and "先告知用户并询问" in d, d
    assert "不要自行换" in d, d
    assert "最终回复" in d and "复述" in d, d


# 3: update_goal uses evidence claims and platform verification without audit_passed/status
def test_update_goal_uses_evidence_claim_schema_without_audit_passed() -> None:
    from topdown_agent.agent.tools.goal import UpdateGoalSchema, build_goal_tools

    d = _tools_by_name(build_goal_tools)["update_goal"].description
    assert "audit_passed" not in UpdateGoalSchema.model_fields
    assert "status" not in UpdateGoalSchema.model_fields
    assert "note" in UpdateGoalSchema.model_fields
    req_desc = UpdateGoalSchema.model_fields["requirements"].description or ""
    assert "claim" in req_desc and "outcome" in req_desc
    assert re.search(r"platform verification|verifies", d, re.I), d


# 4: failed or refused plans carry no number; a self-computed estimate is not the headline
def test_result_card_keeps_tool_result_as_the_headline() -> None:
    c = _card("result-analysis")
    assert "失败或被拒的方案不报数" in c, "failed plans"
    assert "头条" in c and "自算" in c


# 6: directory and slot names are read, not guessed
def test_directory_listing_and_bind_input_say_names_are_read_not_guessed() -> None:
    from topdown_agent.agent.tools.file_ops import build_file_tools

    ls = _tools_by_name(build_file_tools)["list_directory"].description
    assert re.search(r"Chinese|non-English", ls) and re.search(r"read .{0,30}(from|in) this listing", ls), ls
    from topdown_agent.agent.tools.edit_workflow import EditWorkflowSchema

    ew = EditWorkflowSchema.model_fields["ops"].description
    assert "不要凭印象" in ew and "目录名" in ew, ew


# 7: Delta Mass in psm.tsv is not isotope-corrected
def test_psm_table_description_states_delta_mass_is_not_isotope_corrected() -> None:
    from topdown_agent.service.specs import TOOL_SPECS

    d = TOOL_SPECS["philosopher-report"].param_defs["psm_fdr"].description
    assert "Delta Mass" in d and re.search(r"not (corrected|adjusted)", d) and "isotope" in d, d
    c = _card("result-analysis")
    assert "Delta Mass" in c and "同位素" in c
