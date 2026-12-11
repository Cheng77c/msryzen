"""Knowledge routed per stage (FR-10 ②)."""
from __future__ import annotations

import re

from topdown_agent.runtime.experimentalist.knowledge_router import (
    _ROUTES,
    KnowledgeRouter,
    _extract_section,
)
from topdown_agent.runtime.knowledge_loader import load_card

_HEADING_RE = re.compile(r"^#{2,3}\s+(.+?)\s*$")


def test_reflect_gets_metric_interpretation():
    out = KnowledgeRouter().for_stage("reflect")
    assert "### 指标" in out
    assert "### 诊断与协议" in out
    assert "单凭单样本 `prsm_pass_count` 偏低，不判失败" in out
    assert "deconv_coverage" in out
    assert out.strip()


def test_hypothesize_gets_mechanism_not_actions():
    out = KnowledgeRouter().for_stage("hypothesize")
    assert "### 指标" in out
    assert "prsm_pass_count" in out
    assert "deconv_coverage" in out
    assert "诊断与协议" not in out
    assert "优先在反卷积侧验证" not in out


def test_gap_gets_action_guidance():
    out = KnowledgeRouter().for_stage("gap")
    assert "### 诊断与协议" in out
    assert "[tool:toppic]" in out
    assert "[tool:topfd]" in out
    assert "优先在反卷积侧验证" in out
    assert "优先配对核查反卷积" in out


def test_design_gets_ptm_card():
    out = KnowledgeRouter().for_stage("design")
    # ptm card content (scenario decision tree) + toppic protocol pitfalls routed to design
    assert "ptm_strategy" in out or "scenario" in out
    assert "[tool:toppic] ### 诊断与协议" in out
    assert "### 指标" not in out


def test_acquire_and_execute_get_nothing():
    assert KnowledgeRouter().for_stage("acquire") == ""
    assert KnowledgeRouter().for_stage("execute") == ""


def test_every_routed_section_exists_in_its_card():
    for stage, routes in _ROUTES.items():
        for tool, title in routes:
            card = load_card(tool)
            assert card, f"{stage}: missing card for {tool!r}"
            if title is None:
                assert card.strip(), f"{stage}: empty card for {tool!r}"
                continue
            headings = [m.group(1) for line in card.splitlines() if (m := _HEADING_RE.match(line))]
            assert title in headings, f"{stage}: section {title!r} missing from {tool!r} card"
            extracted = _extract_section(card, title)
            assert len(extracted.splitlines()) > 1, f"{stage}: section {title!r} in {tool!r} is empty"


def test_all_reasoning_stages_receive_non_empty_knowledge():
    router = KnowledgeRouter()
    for stage in ("gap", "hypothesize", "design", "reflect"):
        assert router.for_stage(stage).strip(), f"stage {stage!r} received empty knowledge"
    for stage in ("acquire", "execute"):
        assert router.for_stage(stage) == ""


def test_extract_section_supports_h3_and_stops_at_same_or_higher_heading():
    sample = (
        "# Card Title\n\n"
        "## Parent\n\n"
        "### First Sub\n\n"
        "- first bullet\n"
        "#### Nested Detail\n\n"
        "- nested detail\n\n"
        "```python\n"
        "### comment inside fence\n"
        "```\n\n"
        "### Second Sub\n\n"
        "- second bullet\n\n"
        "## Next Section\n\n"
        "- next bullet\n"
    )
    first = _extract_section(sample, "First Sub")
    assert "### First Sub" in first
    assert "#### Nested Detail" in first
    assert "### comment inside fence" in first
    assert "### Second Sub" not in first

    second = _extract_section(sample, "Second Sub")
    assert "### Second Sub" in second
    assert "- second bullet" in second
    assert "## Next Section" not in second

    parent = _extract_section(sample, "Parent")
    assert "### First Sub" in parent
    assert "### Second Sub" in parent
    assert "## Next Section" not in parent
