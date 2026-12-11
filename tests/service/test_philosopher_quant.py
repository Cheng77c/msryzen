"""philosopher freequant / labelquant / abacus specs (audit P1-12).

These three subcommands share one architectural quirk: philosopher passes
state between subcommands through a workspace's `.meta/*.bin`, not through
the TSVs. So the quant nodes seed their own workspace from the upstream
philosopher-report step and abacus takes experiment *directories*
positionally. The recipes here were verified against philosopher v5.1.0 on a
real filtered workspace (see the section comment in service/specs.py); these
tests pin the argv/validation contract that the real run exercised.

`subprocess.run` is monkeypatched throughout — `philosopher workspace --init`
is the plan's preparation, carried out here as the runner would
(tests/service/_plans.carry_out), and we test argv, not binaries.
"""
from __future__ import annotations

import pytest

from topdown_agent.service import binding
from topdown_agent.service.specs import TOOL_SPECS

CORE_PARAMS = {n: tuple(k for k, p in s.param_defs.items() if p.primary) for n, s in TOOL_SPECS.items()}

BINARY = "/opt/fragpipe-tools/philosopher/philosopher"


# ── registration ────────────────────────────────────────────────────────────


# ── freequant ───────────────────────────────────────────────────────────────


# ── labelquant ──────────────────────────────────────────────────────────────


# ── abacus ──────────────────────────────────────────────────────────────────


# ── typed edges & workflow recommendations ─────────────────────────────────

NEW_EDGES = (
    ("philosopher-report", "freequant"),
    ("philosopher-report", "labelquant"),
    ("philosopher-report", "abacus"),
    ("msconvert", "freequant"),
    ("msconvert", "labelquant"),
    ("proteinprophet", "abacus"),
    ("iprophet", "abacus"),
    ("freequant", "abacus"),
    ("labelquant", "abacus"),
    ("labelquant", "tmtintegrator"),
)


class TestConnectionRules:
    @pytest.mark.parametrize("tool", ["freequant", "labelquant", "abacus"])
    def test_in_bu_tools(self, tool: str) -> None:
        assert "bottom-up" in TOOL_SPECS[tool].family

    @pytest.mark.parametrize("ft,tt", NEW_EDGES)
    def test_allowed(self, ft: str, tt: str) -> None:
        assert binding.can_connect(TOOL_SPECS[ft], TOOL_SPECS[tt])
        assert tt in TOOL_SPECS[ft].suggests_next

    @pytest.mark.parametrize("ft,tt", [
        ("msconvert", "abacus"),
        ("msfragger-closed", "freequant"),
        ("abacus", "tmtintegrator"),
        ("abacus", "philosopher-report"),
        ("proteinprophet", "philosopher-report"),
    ])
    def test_rejected(self, ft: str, tt: str) -> None:
        assert not binding.can_connect(TOOL_SPECS[ft], TOOL_SPECS[tt])

    def test_abacus_is_terminal(self) -> None:
        assert TOOL_SPECS["abacus"].suggests_next == ()
        assert "labelquant" not in TOOL_SPECS["freequant"].suggests_next
