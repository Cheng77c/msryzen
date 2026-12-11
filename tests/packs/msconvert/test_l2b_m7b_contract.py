"""Per-suite tests split from tests/service/test_l2b_m7b_contract.py."""
from __future__ import annotations

from tests.service.test_l2b_m7b_contract import REPO_ROOT
from topdown_agent.service.specs import TOOL_SPECS


def test_msconvert_filters_workflow_rule_migrated_to_skill() -> None:
    """Workflow instruction is absent from msconvert.filters description and generic in SKILL.md."""
    desc = TOOL_SPECS["msconvert"].param_defs["filters"].description
    assert "Keep the default unless" not in desc and "tell the user" not in desc
    skill_text = (REPO_ROOT / "topdown_agent/skills/workflow-authoring/SKILL.md").read_text(encoding="utf-8")
    assert "msconvert" not in skill_text.lower()
    assert "格式转换" in skill_text and "filters" in skill_text and "peakPicking" in skill_text
