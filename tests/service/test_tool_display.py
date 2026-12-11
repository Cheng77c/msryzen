"""Every registered tool carries the catalogue fields the registry serves."""
from __future__ import annotations


import pytest

from topdown_agent.service.specs import TOOL_SPECS


@pytest.mark.parametrize("name", sorted(TOOL_SPECS))
def test_every_tool_has_label_summary_and_family(name: str) -> None:
    spec = TOOL_SPECS[name]
    assert spec.label, f"{name}: empty label"
    assert spec.summary, f"{name}: empty summary"
    assert spec.family and isinstance(spec.family, tuple), f"{name}: family"


def test_bottom_up_family_covers_all_bottom_up_tools() -> None:
    """Every tool declaring suggests_next is tagged in the bottom-up family."""
    tagged = {n for n, s in TOOL_SPECS.items() if "bottom-up" in s.family}
    with_suggestions = {n for n, s in TOOL_SPECS.items() if s.suggests_next}
    assert with_suggestions <= tagged
    assert {"msconvert", "msfragger-closed", "sage", "decoy-database"} <= tagged
