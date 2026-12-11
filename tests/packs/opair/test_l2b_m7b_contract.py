"""Per-suite tests split from tests/service/test_l2b_m7b_contract.py."""
from __future__ import annotations

from topdown_agent.runtime import extra_keys
from topdown_agent.service import tool_catalog
from topdown_agent.service.specs import TOOL_SPECS


def test_opair_comment_does_not_mark_dash_p_mapped_or_conflict() -> None:
    """AST-based literal scanning ignores comments like `# No -p:` in opair/hooks.py."""
    opair = TOOL_SPECS["opair"]
    assert "-p" in tool_catalog.unmapped_native_options(opair)
    assert "-p" not in tool_catalog.mapped_native_options(opair)

    errs, warns = extra_keys.preflight_hatches(opair, {"extra_cmdline": "-p /tmp/pairs"}, step_id="o1")
    assert not errs and not warns, (errs, warns)

    errs_t, _ = extra_keys.preflight_hatches(opair, {"extra_cmdline": "-t 4"}, step_id="o1")
    assert errs_t and errs_t[0]["code"] == "PARAM_EXTRA_CONFLICT" and "-t" in errs_t[0]["message"]
