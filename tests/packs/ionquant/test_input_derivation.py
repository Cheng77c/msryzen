"""Per-suite tests split from tests/runtime/test_input_derivation.py."""
from __future__ import annotations

from tests.runtime.test_input_derivation import _names
from topdown_agent.runtime.input_derivation import (
    derive_inputs,
)


def test_ionquant_picks_spectra_and_psm():
    specs, missing = derive_inputs(
        "p", ["/o/run.mzML", "/o/report/psm.tsv", "/o/notes.txt"], "ionquant"
    )
    assert missing == []
    assert _names(specs) == [
        ("spectrum", "/o/run.mzML", "primary", "p"),
        ("psm", "/o/report/psm.tsv", "primary", "p"),
    ]
