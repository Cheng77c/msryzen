"""Per-suite tests split from tests/runtime/test_input_derivation.py."""
from __future__ import annotations

from topdown_agent.runtime.input_derivation import (
    derive_inputs,
)
from topdown_agent.runtime.models import InputType


def test_toppic_picks_ms2_msalign_over_ms1_and_stages_feature():
    outs = ["/o/x_ms1.msalign", "/o/x_ms2.msalign", "/o/x_ms2.feature"]
    specs, missing = derive_inputs("p", outs, "toppic", {"fasta": "/db/up.fasta"})
    assert missing == []
    # PRIMARY is the _ms2 msalign (not the alphabetically-first _ms1).
    primary = next(s for s in specs if s.input_type == InputType.PRIMARY)
    assert primary.path == "/o/x_ms2.msalign"
    # FASTA external supplied via extras.
    fasta = next(s for s in specs if s.name == "fasta")
    assert fasta.path == "/db/up.fasta" and fasta.input_type == InputType.EXTERNAL
    # _ms2.feature staged under <msalign-stem>.feature.
    feature = next(s for s in specs if s.name == "feature")
    assert feature.staged_as == "x_ms2.feature"
    assert feature.input_type == InputType.EXTERNAL

def test_toppic_missing_fasta_when_not_supplied():
    specs, missing = derive_inputs("p", ["/o/x_ms2.msalign"], "toppic")
    assert "fasta" in missing
