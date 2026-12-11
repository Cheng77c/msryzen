"""g6fixTC: the Available Skills index is one short line per skill ("name — purpose").

Every shipped skill stays listed; the line comes from the skill's ``metadata.index-line`` (a skills
without one falls back to the description's first sentence); the loading rules are untouched.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.agent import prompts
from topdown_agent.runtime import skills

ROOT = Path(__file__).resolve().parents[2]
SEED = ROOT / "topdown_agent" / "skills"

# before this change the block was 13,925 characters (descriptions of up to ~1,000 each)
SHIPPED_SKILLS = (
    "autosearch",
    "bio-proteomics-data-import",
    "bio-proteomics-dia-analysis",
    "bio-proteomics-differential-abundance",
    "bio-proteomics-peptide-identification",
    "bio-proteomics-protein-inference",
    "bio-proteomics-proteomics-qc",
    "bio-proteomics-ptm-analysis",
    "bio-proteomics-quantification",
    "bio-proteomics-spectral-libraries",
    "flashdeconv",
    "interactive-exploration",
    "mspathfindert",
    "pipeline-routing",
    "ptm",
    "result-analysis",
    "sample-manifest",
    "scientific-visualization",
    "statistical-analysis",
    "statistical-power",
    "statsmodels",
    "tool-integration",
    "tool:topfd",
    "tool:toppic",
    "topdown-intact-mass-isoforms",
    "visualization",
    "web-research",
)

BLOCK_CHAR_CEILING = 3_500
LINE_PURPOSE_CEILING = 110


def _lines() -> list[str]:
    skills.reset_cache_for_tests()
    block = prompts._build_cards_index_block()
    return [ln for ln in block.splitlines() if ln.startswith("- **")]


def test_each_index_entry_is_one_short_line() -> None:
    for ln in _lines():
        purpose = ln.split(" — ", 1)[1]
        assert "\n" not in purpose and 0 < len(purpose) <= LINE_PURPOSE_CEILING, ln


def test_the_whole_block_stays_under_its_length_ceiling() -> None:
    skills.reset_cache_for_tests()
    assert len(prompts._build_cards_index_block()) <= BLOCK_CHAR_CEILING


def test_every_shipped_skill_declares_its_own_index_line() -> None:
    for m in skills.discover().values():
        line = m.metadata.get(skills.INDEX_LINE_KEY, "")
        assert line.strip() and "\n" not in line, m.name
        assert line != m.description, m.name


@pytest.mark.parametrize("name,keywords", [
    ("bio-proteomics-dia-analysis", ["tool:diann", "DIA"]),
    ("bio-proteomics-peptide-identification", ["FDR", "MSFragger"]),
    ("bio-proteomics-quantification", ["TMT", "LFQ"]),
    ("bio-proteomics-spectral-libraries", ["谱库"]),
    ("topdown-intact-mass-isoforms", ["targeted_eic", "同工型"]),
    ("tool:toppic", ["TopPIC"]),
    ("tool:topfd", ["TopFD"]),
    ("autosearch", ["AutoSearch"]),
    ("sample-manifest", ["样本清单"]),
    ("web-research", ["web_search", "web_fetch"]),
])
def test_the_line_keeps_the_words_that_tell_skills_apart(name: str, keywords: list[str]) -> None:
    line = next(ln for ln in _lines() if ln.startswith(f"- **{name}** — "))
    for kw in keywords:
        assert kw in line, (name, kw)


def test_a_skill_without_an_index_line_falls_back_to_the_first_sentence(tmp_path: Path) -> None:
    d = tmp_path / "x"
    d.mkdir()
    (d / "SKILL.md").write_text(
        "---\nname: x\ndescription: First sentence here. Second sentence that must not show.\n---\n\nbody\n",
        encoding="utf-8")
    m = skills.discover(base_dir=tmp_path)["x"]
    assert m.index_line == "First sentence here."


def test_the_loading_rules_are_unchanged() -> None:
    from topdown_agent.agent.prompt_budget import MAX_SKILL_LOADS_PER_SEGMENT

    skills.reset_cache_for_tests()
    block = prompts._build_cards_index_block()
    assert "load_skill" in block and "使用规则" not in block
    assert "使用规则" in prompts.SYSTEM_PROMPT
    assert f"每段最多装 {MAX_SKILL_LOADS_PER_SEGMENT} 张" in prompts.SYSTEM_PROMPT


def test_the_fallback_also_cuts_at_a_chinese_full_stop(tmp_path: Path) -> None:
    d = tmp_path / "y"
    d.mkdir()
    (d / "SKILL.md").write_text(
        "---\nname: y\ndescription: 第一句用途。第二句不该出现。\n---\n\nbody\n", encoding="utf-8")
    assert skills.discover(base_dir=tmp_path)["y"].index_line == "第一句用途。"
