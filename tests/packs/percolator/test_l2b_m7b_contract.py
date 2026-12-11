"""Per-suite tests split from tests/service/test_l2b_m7b_contract.py."""
from __future__ import annotations

from topdown_agent.agent.tools import edit_workflow
from topdown_agent.runtime import extra_keys
from topdown_agent.service.specs import TOOL_SPECS


def test_unified_escape_hatch_preflight_covers_argv_and_key_value_hatches() -> None:
    """extra_keys.preflight_hatches checks both key_value and argv hatches; edit_workflow delegates."""
    assert not hasattr(edit_workflow, "_extra_param_warnings")

    perc = TOOL_SPECS["percolator"]
    errs, warns = extra_keys.preflight_hatches(perc, {"extra_cmdline": "--testFDR 0.05"}, step_id="s1")
    assert errs and errs[0]["code"] == "PARAM_EXTRA_CONFLICT" and "--testFDR" in errs[0]["message"]
    assert not warns

    errs2, warns2 = extra_keys.preflight_hatches(perc, {"extra_cmdline": "--no-such-flag-xyz 1"}, step_id="s1")
    assert not errs2
    assert warns2 and warns2[0]["code"] == "EXTRA_PARAM_UNKNOWN" and warns2[0]["key"] == "--no-such-flag-xyz"

    errs3, warns3 = extra_keys.preflight_hatches(perc, {"extra_cmdline": "--Cpos 1.0"}, step_id="s1")
    assert not errs3 and not warns3
