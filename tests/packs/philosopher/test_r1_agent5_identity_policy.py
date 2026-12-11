"""Per-suite tests split from tests/runtime/test_r1_agent5_identity_policy.py."""
from __future__ import annotations

from dataclasses import replace

from tests.packs.conftest import identity_doc as _doc
from topdown_agent.runtime import identity as ident
from topdown_agent.service.specs import TOOL_SPECS


def test_labelquant_result_made_before_the_corrected_copy_is_not_reused(tmp_path):
    """Before, a renumbered mzML gave all-zero channels with exit 0; that result must not match now."""
    spec = TOOL_SPECS["labelquant"]
    assert spec.identity_policy == "index-corrected-copy:1"
    before = _doc(replace(spec, identity_policy=""), tmp_path)
    now = _doc(spec, tmp_path)
    assert "policy" not in before and now["policy"] == spec.identity_policy
    assert not ident.same_identity(before, now) and before["run_key"] != now["run_key"]
