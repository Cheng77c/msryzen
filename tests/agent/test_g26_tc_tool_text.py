"""g6fixTC: the ten largest tool definitions were shortened — repetition, examples and wording only.

Each tool keeps its key rules: the phrases below are read from the definition as the model receives
it (description plus every parameter description). A rule removed from a definition turns one red.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from langchain_core.utils.function_calling import convert_to_openai_tool

from topdown_agent.agent.tools import build_agent_tools

# characters of each definition as a compact JSON before the change; a definition may not grow back
BEFORE_CHARS = {
    "edit_workflow": 4906, "run_workflow": 3697, "start_autosearch": 2960, "find_tools": 2782,
    "visualize": 3098, "show_result": 3230, "inspect_autosearch": 1793, "update_goal": 3800,
    "ptm_lookup": 1539,
}

KEY_RULES = {
    "edit_workflow": [
        "要么全成功、要么一个都不改", "不要凭印象猜",
        "share_upstream_of", "fork_step", "样本清单界面确认",
        "sample_key 逐字取文件主名", "load_template 之后",
    ],
    "run_workflow": [
        "NEEDS_DECISION", "工具不可用", "未提交", "用户没有要求",
    ],
    "find_tools": [
        "missing/broken", "没有查过",
        "不要到文件系统里查找", "load_template",
    ],
    "start_autosearch": [
        "FDR/decoy 不可设", "不能 resume 或延长",
        "须如实转述给用户", "fasta_path 必须显式提供",
    ],
    "visualize": [
        "Not for:", "names the correct id",
        "have no interactive view at present",
    ],
    "show_result": [
        "Go straight to show", "Every number in props must come from",
        "message is plain text and always required",
    ],
    "inspect_autosearch": ["无副作用", "finalized=false", "view='list' 时不填", "首选"],
    "update_goal": [
        "Platform verification checks every evidence item", "no audit turn",
        "no stronger than the evidence supports", "three turns in a row",
        "You cannot create, pause or resume a goal",
    ],
    "ptm_lookup": [
        "返回的是推荐，不是默认值改写", "by_mass",
        "已有不同内容的文件不覆盖", "ptm 技能",
    ],
}


@pytest.fixture(scope="module")
def defs() -> dict[str, str]:
    tools = build_agent_tools(SimpleNamespace(_workspace_root="/tmp"))
    return {
        t.name: json.dumps(convert_to_openai_tool(t), ensure_ascii=False)
        for t in tools
    }


@pytest.mark.parametrize("tool", sorted(KEY_RULES))
def test_the_key_rules_are_still_in_the_definition(defs, tool: str) -> None:
    for phrase in KEY_RULES[tool]:
        assert phrase in defs[tool], (tool, phrase)


@pytest.mark.parametrize("tool", sorted(BEFORE_CHARS))
def test_the_definition_is_shorter_than_before(defs, tool: str) -> None:
    assert len(defs[tool]) < BEFORE_CHARS[tool], (tool, len(defs[tool]), BEFORE_CHARS[tool])
