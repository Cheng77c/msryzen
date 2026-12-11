"""Per-suite tests split from tests/runtime/test_r1_agent5_identity_policy.py."""
from __future__ import annotations

from tests.packs.conftest import identity_doc as _doc
from topdown_agent.service.specs import TOOL_SPECS


def test_a_tool_without_a_policy_keeps_its_identity(tmp_path):
    spec = TOOL_SPECS["topfd"]
    assert spec.identity_policy == ""
    assert "policy" not in _doc(spec, tmp_path)
