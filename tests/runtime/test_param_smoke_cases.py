"""Parameter smoke, the part that needs no tool binary (core plan E2; runs in CI).

The cases of ``scripts/e2e/parse_smoke.py`` and the per-platform tool lists are consistent, every
case builds a command, and the verdict the smoke fails on is reached for a tool's own rejection.
The run against the real binaries is ``tests/e2e/test_param_smoke.py`` (``pytest -m smoke``).
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pytest

from scripts.e2e import parse_smoke as ps
from scripts.e2e.smoke_toolsets import ABSENT, toolset
from topdown_agent.service.specs import TOOL_SPECS

CASES = {c.tool: c for c in ps.CASES}


def test_every_case_is_a_tool_of_the_product() -> None:
    assert sorted(set(CASES) - set(TOOL_SPECS)) == []
    assert len(CASES) == len(ps.CASES), "a tool has two cases"
    assert not set(ps.SKIP) & set(CASES), "a tool is both smoked and skipped"


def test_the_tool_lists_name_real_cases() -> None:
    for platform, absent in ABSENT.items():
        assert set(absent) <= set(CASES), (platform, sorted(set(absent) - set(CASES)))
        assert all(absent.values()), "an absent tool needs its reason"
    tools, left_out = toolset("linux")
    assert tools == [c.tool for c in ps.CASES] and left_out == {}


@pytest.mark.skipif(sys.platform.startswith("win"), reason="stub inputs are POSIX paths; the Windows gate runs -m smoke on the real bundle")
@pytest.mark.parametrize("tool", sorted(CASES))
def test_every_case_builds_a_command_without_the_binary(tool: str) -> None:
    from topdown_agent.service import stepplan

    case = CASES[tool]
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        inputs = ps._seed(case, root)
        params = ps._resolve_params(case, root / "in", "/nonexistent/" + tool, None)
        out = root / "out"
        out.mkdir()
        plan = stepplan.as_plan(TOOL_SPECS[tool].build_command(params, inputs, out))
        assert plan.display()


def test_the_smoke_goes_red_on_a_rejected_argument() -> None:
    """Rule 17: the verdict the smoke fails on is reached for a tool's own rejection text."""
    verdict, _ = ps._classify("fatal: unrecognised option '--bogus'", CASES["diann"])
    assert verdict == "PARAM_REJECTED"
    assert ps._classify("cannot find ms file x.raw", CASES["diann"])[0] == "PARSED_OK"
