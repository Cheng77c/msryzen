"""Per-suite tests split from tests/service/test_identification_rate.py."""
from __future__ import annotations

from topdown_agent.service.specs import TOOL_SPECS


def test_sage_manifest_declares_the_denominator() -> None:
    assert TOOL_SPECS["sage"].facts["input_spectra"] == {"kind": "input_spectra"}
