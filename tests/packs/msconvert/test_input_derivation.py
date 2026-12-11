"""Per-suite tests split from tests/runtime/test_input_derivation.py."""
from __future__ import annotations

from tests.runtime.test_input_derivation import _names
from topdown_agent.runtime.input_derivation import (
    derive_inputs,
)


def test_msconvert_picks_raw():
    specs, missing = derive_inputs("p", ["/o/sample.raw"], "msconvert")
    assert missing == []
    assert _names(specs) == [("input_0", "/o/sample.raw", "primary", "p")]

def test_msconvert_falls_back_to_mzml():
    specs, missing = derive_inputs("p", ["/o/sample.mzML"], "msconvert")
    assert specs[0].path == "/o/sample.mzML"

def test_msconvert_missing_when_no_input():
    specs, missing = derive_inputs("p", ["/o/notes.txt"], "msconvert")
    assert specs == []
    assert missing == ["feature"]
