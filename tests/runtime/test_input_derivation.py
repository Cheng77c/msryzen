"""Backend port of frontend deriveInputs — parity tests for the pick rules."""
from __future__ import annotations

from topdown_agent.runtime.input_derivation import (
    derive_inputs,
    extras_from_inputs,
    has_primary,
)
from topdown_agent.runtime.models import InputSpec, InputType


def _names(specs):
    return [(s.name, s.path, s.input_type.value, s.source_node_id) for s in specs]


def test_topfd_and_flashdeconv_pick_mzml():
    for tool in ("topfd", "flashdeconv"):
        specs, missing = derive_inputs("p", ["/o/x.mzML"], tool)
        assert missing == []
        assert specs[0].input_type == InputType.PRIMARY
        assert specs[0].path == "/o/x.mzML"


def test_has_primary_and_extras_helpers():
    inputs = [
        InputSpec(path="/o/a.msalign", input_type=InputType.PRIMARY, name="msalign"),
        InputSpec(path="/db/up.fasta", input_type=InputType.EXTERNAL, name="fasta"),
    ]
    assert has_primary(inputs) is True
    assert extras_from_inputs(inputs) == {"fasta": "/db/up.fasta"}

    only_external = [InputSpec(path="/db/up.fasta", input_type=InputType.EXTERNAL, name="fasta")]
    assert has_primary(only_external) is False


# ── review P1-6: the canvas pick rules are part of inputs[] (one input declaration) ─────────


def test_missing_inputs_are_reported_in_slot_order():
    specs, missing = derive_inputs("p", [], "mspathfindert")
    assert specs == [] and missing == ["feature", "fasta", "ms1ft"]
    specs, missing = derive_inputs("p", ["/o/notes.txt"], "ionquant")
    assert specs == [] and missing == ["psm", "spectra"]
