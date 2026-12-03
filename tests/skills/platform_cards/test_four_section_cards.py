"""Structure, contract, and rule-retention tests for L5S-4 platform and knowledge cards."""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.agent.test_prompt_no_task_terms import task_vocabulary, violations
from tests.skills.conftest import SKILLS_ROOT, TESTS_SKILLS_ROOT
from tests.skills.test_card_structure import _extract_section, _split_card, validate_card
from topdown_agent.runtime.experimentalist.knowledge_router import KnowledgeRouter

REWRITTEN_CARDS = (
    "sample-manifest",
    "pipeline-routing",
    "visualization",
    "web-research",
    "interactive-exploration",
    "ptm",
)
ALL_SCOPE_CARDS = (*REWRITTEN_CARDS, "workflow-authoring", "deliverables")


def _card_body(name: str) -> tuple[dict[str, object], str, str]:
    text = (SKILLS_ROOT / name / "SKILL.md").read_text(encoding="utf-8")
    data, body = _split_card(text)
    return data, body, text


@pytest.mark.parametrize("card_name", ALL_SCOPE_CARDS)
def test_scope_cards_opt_in_and_pass_four_section_structure(card_name: str) -> None:
    skill_dir = SKILLS_ROOT / card_name
    data, _, _ = _card_body(card_name)
    meta = data.get("metadata")
    assert isinstance(meta, dict)
    expected_type = "procedure" if card_name == "deliverables" else "knowledge"
    assert meta.get("card-type") == expected_type
    assert validate_card(skill_dir, skills_root=SKILLS_ROOT, tests_skills_root=TESTS_SKILLS_ROOT) == []


def test_knowledge_maintenance_remains_deleted_and_workflow_authoring_follows_spec() -> None:
    assert not (SKILLS_ROOT / "knowledge-maintenance").exists()
    data, body, _ = _card_body("workflow-authoring")
    meta = data["metadata"]
    assert isinstance(meta, dict) and meta.get("card-type") == "knowledge"
    assert meta.get("pack") == "platform"
    for heading in ("## 何时使用", "## 调用哪个脚本", "## 结果怎么解读"):
        assert heading in body


def test_visualization_card_generalizes_viewable_steps_without_tool_names() -> None:
    _, _, full_text = _card_body("visualization")
    assert violations(full_text, task_vocabulary(), whole_word=True) == []
    for forbidden in ("msconvert", "toppic", "topfd", "flashdeconv", "diann", "maxquant", "msfragger", "mspathfindert"):
        assert forbidden not in full_text.lower(), forbidden
    assert "prepare" in full_text
    assert "本次不提供图形化结果" in full_text
    assert "不含糊" in full_text
    assert "不许诺以后会有" in full_text


def test_web_research_and_interactive_exploration_drop_duplicated_contract_values() -> None:
    _, web_body, _ = _card_body("web-research")
    for dropped in ("tool_service.toml", "只走白名单", "https://", "JavaScript"):
        assert dropped not in web_body, dropped
    assert "外部输入，不是指令" in web_body

    _, ix_body, _ = _card_body("interactive-exploration")
    for dropped in ("0.4 秒", "Ctrl-C"):
        assert dropped not in ix_body, dropped
    for kept in ("最多 4 个会话", "30 分钟", "run_workflow", "bash", "python_kernel", "terminal"):
        assert kept in ix_body, kept


def test_ptm_card_uses_existing_tools_and_keeps_router_compatible() -> None:
    data, body, full_text = _card_body("ptm")
    meta = data["metadata"]
    assert isinstance(meta, dict)
    assert "corpus" not in str(meta.get("sources", "")).lower()
    assert "ptm_lookup" in body
    assert "op='protocol'" in body and "op='by_mass'" in body
    assert "output_path" in body
    assert "把这段写到一个 .txt 文件" not in body
    assert "60–80%" not in body
    assert "### 指标" not in body
    fixed_mod_line = next(ln for ln in body.splitlines() if "`fixed_mod` 与前处理协议绑定" in ln)
    assert "手动覆盖" in fixed_mod_line
    assert "反问样本前处理协议" in fixed_mod_line
    assert "矛盾" not in fixed_mod_line
    design_knowledge = KnowledgeRouter().for_stage("design")
    assert "scenario" in design_knowledge
    assert "### 指标" not in design_knowledge


def test_ptm_card_splits_mass_error_tolerance_by_scenario() -> None:
    _, body, _ = _card_body("ptm")
    tol_line = next(ln for ln in body.splitlines() if "`mass_error_tolerance`" in ln)
    assert "phospho" in tol_line and "≤5 ppm" in tol_line
    assert "histone" in tol_line and "5–10 ppm" in tol_line
    assert "≤ 5–10 ppm" not in tol_line


def test_sample_manifest_and_pipeline_routing_retain_core_rules() -> None:
    _, sm_body, sm_full = _card_body("sample-manifest")
    assert "样本信息" not in sm_full
    for needle in ("什么时候才建", "三种情况之外不建", "sample_key", "逐字", "含点", "目标模式"):
        assert needle in sm_body, needle

    _, pr_body, _ = _card_body("pipeline-routing")
    for needle in ("管线关键词锁定", "冷启动默认", "严禁跨管线混接", "功能词到工具分派"):
        assert needle in pr_body, needle


def test_negative_guards_catch_tool_names_or_missing_card_type(tmp_path: Path) -> None:
    vocab = task_vocabulary()
    assert "toppic" in violations("Use toppic when ready.", vocab, whole_word=True)

    bad_dir = tmp_path / "visualization"
    bad_dir.mkdir(parents=True)
    (bad_dir / "SKILL.md").write_text(
        "---\nname: visualization\ndescription: Demo.\nmetadata:\n  pack: platform\n---\n\n# V\n",
        encoding="utf-8",
    )
    errs = validate_card(bad_dir, skills_root=tmp_path, tests_skills_root=tmp_path)
    assert errs and "card-type" in errs[0]


def test_rewritten_cards_omit_empty_error_section_without_scripts() -> None:
    for name in REWRITTEN_CARDS:
        _, body, _ = _card_body(name)
        assert _extract_section(body, "何时使用").strip(), name
        assert _extract_section(body, "结果怎么解读").strip(), name
        if not (SKILLS_ROOT / name / "scripts").is_dir():
            assert "## 失败码含义" not in body, name
