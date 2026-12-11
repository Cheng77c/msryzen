"""Per-suite tests split from tests/service/test_r1_agent5_route_hints.py."""
from __future__ import annotations

from tests.packs.conftest import REPO_ROOT as ROOT
from topdown_agent.service import specs


def test_maxquant_summary_names_the_tested_lfq_template_and_the_failure():
    s = specs.TOOL_SPECS["maxquant"].summary
    assert "bottomup-lfq" in s and "index-out-of-bounds" in s and "MS/MS preparation" in s
    assert "slice" not in s and "truncated" not in s, "a summary is advice, not the account of an experiment"
    assert (ROOT / "templates/official/bottomup-lfq.yaml").is_file(), "the hint points at a template that exists"
