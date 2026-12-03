"""tool_catalog: the one place a spec becomes the dict every consumer reads.

There was no test file here at all, and that mattered once `verified` went in
(D116): `describe()` is the single node between `pack_check` and everything
downstream — find_tools' visibility rule, the settings table, the registration
approval card. Drop the key here and the whole three-state chain silently
collapses back to a boolean, with nothing going red.
"""
from __future__ import annotations

import topdown_agent.runtime  # noqa: F401  prime the service<->runtime import cycle

import sys
from pathlib import Path

from topdown_agent.service import tool_catalog
from topdown_agent.service.specs import TOOL_SPECS

# A program that exists here. Windows has no /bin/true; the tests only need *a*
# real binary, and the interpreter running them is one.
_TRUE = sys.executable if sys.platform == "win32" else "/bin/true"

# Any spec will do: the locator, not the spec, decides what the check sees.
SPEC = next(iter(TOOL_SPECS.values()))


def _at(binary: str):
    return lambda spec: (binary, None)


def test_a_program_that_is_there_is_available_and_checked() -> None:
    d = tool_catalog.describe(SPEC, _at(_TRUE))
    assert d["available"] is True
    assert d["verified"] is True
    assert d["unavailable_reason"] is None


def test_a_missing_program_is_unavailable_but_still_a_checked_answer(tmp_path: Path) -> None:
    d = tool_catalog.describe(SPEC, _at(str(tmp_path / "nope")))
    assert d["available"] is False
    assert d["verified"] is True, "程序确实不在——这是查过的否定，不是「查不了」"
    assert "找不到程序" in d["unavailable_reason"]


def test_a_shell_declaration_is_reported_as_unconfirmed() -> None:
    """The third state has to survive this hop or no consumer can see it."""
    d = tool_catalog.describe(SPEC, _at("/bin/bash"))
    assert d["available"] is False
    assert d["verified"] is False
    assert "无法确认依赖" in d["unavailable_reason"]


def test_detail_carries_the_same_three_states() -> None:
    """`detail` is `describe` plus two keys; find_tools' describe path uses it."""
    d = tool_catalog.detail(SPEC, _at("/bin/bash"))
    assert d["verified"] is False
    assert "params_schema" in d and "core_params" in d
