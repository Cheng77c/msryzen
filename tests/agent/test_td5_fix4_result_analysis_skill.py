"""Fix 4: Generic decoy-filtering triplet & wait-then-regenerate discipline in result-analysis skill."""
from __future__ import annotations

import re
from pathlib import Path

from topdown_agent.agent.tool_registry import TOOL_POLICY
from topdown_agent.runtime import skills
from scripts.validate_skills import validate

_SKILLS_DIR = Path(__file__).resolve().parents[2] / "topdown_agent" / "skills"
_SKILL_PATH = _SKILLS_DIR / "result-analysis" / "SKILL.md"


def _card_dir_text(skill_name: str) -> str:
    skill_dir = _SKILLS_DIR / skill_name
    parts = [(skill_dir / "SKILL.md").read_text(encoding="utf-8")]
    parts += [p.read_text(encoding="utf-8") for p in sorted(skill_dir.glob("references/**/*.md"))]
    return "\n".join(parts)


# Whole SKILL.md file: frontmatter (including the required metadata.pack line) and body.
_BASELINE_CHARS = 7823
_BASELINE_UTF8_BYTES = 17817


def test_result_analysis_skill_enforces_decoy_triplet_and_wait_regenerate_discipline() -> None:
    text = _SKILL_PATH.read_text(encoding="utf-8")
    assert len(text) <= _BASELINE_CHARS, f"chars {len(text)} > {_BASELINE_CHARS}"
    assert len(text.encode("utf-8")) <= _BASELINE_UTF8_BYTES, (
        f"bytes {len(text.encode('utf-8'))} > {_BASELINE_UTF8_BYTES}"
    )
    assert "deliverables" in text

    # 1. Single entry-point target/decoy split + reconciliation triplet in result-analysis card dir.
    ra_text = _card_dir_text("result-analysis")
    assert "total_passing" in ra_text
    assert "decoy_excluded" in ra_text
    assert "target_kept" in ra_text
    assert "total_passing = decoy_excluded + target_kept" in ra_text
    assert "同一过滤函数" in ra_text

    # 1b. Pre- vs post-threshold distribution/dispersion comparison & single reproducible script discipline.
    assert "过滤前后" in ra_text and "分布" in ra_text and "离散度" in ra_text
    assert "变异系数" in ra_text or "四分位距" in ra_text
    assert "单一可复现脚本" in ra_text or ("单一" in ra_text and "可复现" in ra_text)
    assert "清理" in ra_text and "旧中间表" in ra_text

    # 2. Avoid premature waiting-state registration; regenerate from fresh outputs and clean stale notices.
    deliv_text = _card_dir_text("deliverables")
    assert "关键后台任务仍在运行" in deliv_text
    assert "占位版本" in deliv_text
    assert "create_artifact" in deliv_text
    assert "重跑" in deliv_text or "重新生成" in deliv_text
    assert "残留占位提示" in deliv_text

    # 3. Added guidance stays strictly generic and uses zero second-person pronouns or specific datasets.
    for line in (ra_text + "\n" + deliv_text).splitlines():
        if any(k in line for k in ("total_passing", "占位版本", "过滤前后", "可复现")):
            assert not re.search(r"你|您|\byou(r|rs)?\b", line, re.I)
            assert not re.search(r"PXD|MS-GF|TopPIC|mzML|td-report", line, re.I)


def test_result_analysis_skill_passes_repo_validator() -> None:
    issues = validate(skills._DEFAULT_DIR, set(TOOL_POLICY))
    assert not any("result-analysis" in str(i) for i in issues), f"Validation issues: {issues}"
