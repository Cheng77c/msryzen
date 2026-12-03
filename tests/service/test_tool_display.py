"""Every registered tool carries the catalogue fields the registry serves."""
from __future__ import annotations


import pytest

from topdown_agent.service.connection_rules import BU_TOOLS
from topdown_agent.service.specs import TOOL_SPECS


@pytest.mark.parametrize("name", sorted(TOOL_SPECS))
def test_every_tool_has_label_summary_and_family(name: str) -> None:
    spec = TOOL_SPECS[name]
    assert spec.label, f"{name}: empty label"
    assert spec.summary, f"{name}: empty summary"
    assert spec.family and isinstance(spec.family, tuple), f"{name}: family"


def test_bottom_up_family_reproduces_the_legacy_bu_list() -> None:
    """The family tag replaces BU_TOOLS. For every tool that list knew about the
    answer must not change; the only tools it gains are the two it misfiled."""
    tagged = {n for n, s in TOOL_SPECS.items() if "bottom-up" in s.family}
    assert BU_TOOLS <= tagged
    assert tagged - BU_TOOLS == {"sage", "decoy-database"}
