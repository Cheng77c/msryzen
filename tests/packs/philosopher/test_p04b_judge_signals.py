"""Per-suite tests split from tests/service/test_p04b_judge_signals.py."""
from __future__ import annotations

from tests.invariants import _support_i347 as S
from topdown_agent.service import claiming
from topdown_agent.service.specs import TOOL_SPECS


def test_abacus_declares_its_required_product() -> None:
    spec = TOOL_SPECS["abacus"]
    assert S.has_required(spec)
    assert claiming.missing_required(spec, (), "/out") != []
