"""Tests for the ``load_skill`` agent tool.

- registered in build_agent_tools, not a submit tool
- returns card content verbatim when present
- missing cards → friendly string (not error envelope)
- invalid tool names → clear error message
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from topdown_agent.agent.tools import build_agent_tools
from topdown_agent.agent.tool_registry import TOOL_POLICY
from topdown_agent.runtime import knowledge_loader as kl
from topdown_agent.runtime import skills


def _write_skill(base: Path, name: str, body: str) -> None:
    d = base / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {name} skill.\n---\n{body}",
        encoding="utf-8",
    )


def _make_minimal_adapter() -> Mock:
    adapter = Mock()
    # D30：不给它的话 Mock 的 repr 会被当成工作区路径——`file_ops._resolve_workspace`
    # 回落到 `Workspace(str(adapter._workspace_root))`，而 `Workspace.__init__` 会 mkdir，
    # 于是仓库根下长出一个叫 `<Mock name='mock._workspace_root' id=...>` 的空目录。
    # 空目录 git 看不见，所以 `git status` 是干净的——这正是它躺了一个周期的原因。
    adapter._workspace_root = ""
    adapter.submit_single = AsyncMock()
    adapter.submit_pipeline_start = AsyncMock()
    adapter.cancel = AsyncMock()
    adapter.query_job = AsyncMock()
    adapter.get_lineage = AsyncMock()
    adapter.export_context = AsyncMock()
    return adapter


def _get_tool(adapter, name: str):
    return next(t for t in build_agent_tools(adapter) if t.name == name)


@pytest.fixture(autouse=True)
def _reset_knowledge_cache() -> None:
    kl.reset_cache_for_tests()
    yield
    kl.reset_cache_for_tests()


def test_load_skill_is_registered() -> None:
    names = {t.name for t in build_agent_tools(_make_minimal_adapter())}
    assert "load_skill" in names


def test_load_skill_is_not_a_submit_tool() -> None:
    assert TOOL_POLICY["load_skill"].risk == "low"   # reading a card needs no approval


def test_load_skill_has_args_schema() -> None:
    tool = _get_tool(_make_minimal_adapter(), "load_skill")
    assert tool.args_schema is not None


def test_load_skill_schema_advertises_workflow_skills() -> None:
    tool = _get_tool(_make_minimal_adapter(), "load_skill")
    description = tool.args_schema.model_fields["name"].description or ""

    assert "result-analysis" in description
    assert "Available Skills" in description


def test_load_skill_description_signals_when_to_call() -> None:
    tool = _get_tool(_make_minimal_adapter(), "load_skill")
    desc = tool.description
    assert "参数" in desc
    assert "metric" in desc.lower()
    assert "submit" in desc.lower()


@pytest.mark.asyncio
async def test_returns_card_content_when_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_skill(tmp_path, "toppic", "# toppic prior knowledge\nbody")
    monkeypatch.setattr(skills, "_DEFAULT_DIR", tmp_path)

    tool = _get_tool(_make_minimal_adapter(), "load_skill")
    out = await tool.coroutine(name="toppic")
    assert "toppic prior knowledge" in out
    assert "body" in out
    assert "---" not in out  # frontmatter stripped from the returned body


@pytest.mark.asyncio
async def test_returns_friendly_message_when_card_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(skills, "_DEFAULT_DIR", tmp_path)
    tool = _get_tool(_make_minimal_adapter(), "load_skill")
    out = json.loads(await tool.coroutine(name="msconvert"))
    assert out["ok"] is False and out["error_code"] == "SKILL_NOT_FOUND"
    assert "msconvert" in out["message"] and "Available Skills" in out["next_step"]


@pytest.mark.asyncio
async def test_malformed_tool_name_returns_no_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # No path is ever built from the tool name now (discovery keys by validated
    # directory name), so a traversal-shaped name simply isn't a skill.
    monkeypatch.setattr(skills, "_DEFAULT_DIR", tmp_path)
    tool = _get_tool(_make_minimal_adapter(), "load_skill")
    out = json.loads(await tool.coroutine(name="../etc/passwd"))
    assert out["error_code"] == "SKILL_NOT_FOUND"


@pytest.mark.asyncio
async def test_real_cards_are_reachable() -> None:
    """Smoke test: the four cards we ship are loadable in production."""
    tool = _get_tool(_make_minimal_adapter(), "load_skill")
    for tool_name in ("tool:toppic", "tool:topfd", "flashdeconv", "mspathfindert"):
        out = await tool.coroutine(name=tool_name)
        assert "SKILL_NOT_FOUND" not in out, (
            f"card for {tool_name} not reachable in default base_dir"
        )
        assert "知识卡" in out  # body H1 present (frontmatter is stripped)


@pytest.mark.asyncio
async def test_default_result_analysis_workflow_is_reachable() -> None:
    tool = _get_tool(_make_minimal_adapter(), "load_skill")

    out = await tool.coroutine(name="result-analysis")
    for needle in (
        "# 实验结果解读",
        "## 何时使用",
        "## 调用哪个脚本",
        "## 结果怎么解读",
        "## 失败码含义",
        "analysis_report.html",
        "自包含 HTML",
        "create_artifact",
        "对话里回答",
        "deliverables",
        "references/evidence-and-reporting.md",
        "scripts/fdr_count.py",
    ):
        assert needle in out, needle

    deliv = await tool.coroutine(name="deliverables")
    for needle in (
        "# 交付物",
        "## 调用哪个脚本",
        "### 报告与组合",
        "analysis_report.html",
        "摘要",
        "QC",
        "限制",
        "不设每轮数量上限",
        "报告、主要可视化、精炼表格",
        "本轮生成",
        "静态",
        "复合",
        "用一份复合 HTML",
        "把全部报告内容放进这一份",
        "内联 SVG",
        "scripts/render_report.py",
    ):
        assert needle in deliv, needle
    assert "最多 3 个" not in out and "最多 3 个" not in deliv
    assert "达到 3 个后" not in out and "达到 3 个后" not in deliv
