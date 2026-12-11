"""The tool-family overview in the system prompt is generated at runtime from the registry."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from topdown_agent.agent import prompts
from topdown_agent.service import registry


def _lines(text: str) -> dict[str, list[str]]:
    """Family line -> the tool names listed on it."""
    out: dict[str, list[str]] = {}
    for line in text.splitlines():
        if line.startswith("- ") and "：" in line:
            head, names = line[2:].split("：", 1)
            out[head] = names.split("、")
    return out


def test_the_runtime_overview_is_what_the_registry_generates() -> None:
    assert prompts._TOOL_OVERVIEW == prompts.render_tool_catalog(registry.view(None).tools)
    assert prompts._TOOL_OVERVIEW in prompts.SYSTEM_PROMPT


def test_the_overview_lists_every_registered_tool_within_budget() -> None:
    text = prompts.render_tool_catalog(registry.view(None).tools)
    assert len(text) <= prompts.TOOL_CATALOG_MAX_CHARS
    listed = {n for names in _lines(text).values() for n in names}
    assert set(registry.view(None).tools) == listed


def test_an_overview_over_budget_is_refused() -> None:
    tools = {
        f"tool-{i:04d}-with-a-long-name": SimpleNamespace(family=("bottom-up", "quant"))
        for i in range(100)
    }
    with pytest.raises(ValueError, match=str(prompts.TOOL_CATALOG_MAX_CHARS)):
        prompts.render_tool_catalog(tools)


def test_a_workspace_tool_lands_on_its_family_line() -> None:
    base = registry.view(None).tools
    tools = {**base, "ws-demo": SimpleNamespace(family=("bottom-up", "search-engine"))}
    lines = _lines(prompts.render_tool_catalog(tools))
    sage_line = next(head for head, names in lines.items() if "sage" in names)
    assert "ws-demo" in lines[sage_line]


def test_an_ungrouped_tool_lands_on_the_other_family_line() -> None:
    base = registry.view(None).tools
    tools = {**base, "custom-ungrouped": SimpleNamespace(family=())}
    lines = _lines(prompts.render_tool_catalog(tools))
    assert lines["其他"] == ["custom-ungrouped"]
