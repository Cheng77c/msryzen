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


def test_ionquant_picks_spectra_and_psm():
    specs, missing = derive_inputs(
        "p", ["/o/run.mzML", "/o/report/psm.tsv", "/o/notes.txt"], "ionquant"
    )
    assert missing == []
    assert _names(specs) == [
        ("spectrum", "/o/run.mzML", "primary", "p"),
        ("psm", "/o/report/psm.tsv", "primary", "p"),
    ]


def test_topfd_and_flashdeconv_pick_mzml():
    for tool in ("topfd", "flashdeconv"):
        specs, missing = derive_inputs("p", ["/o/x.mzML"], tool)
        assert missing == []
        assert specs[0].input_type == InputType.PRIMARY
        assert specs[0].path == "/o/x.mzML"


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


def test_mspathfindert_walks_ancestors_for_pbf():
    # Immediate parent (promex) has ms1ft; pbf lives two steps up (pbfgen).
    parent_outs = ["/o/promex/x.ms1ft"]
    ancestors = [("promex_id", ["/o/promex/x.ms1ft"]), ("pbfgen_id", ["/o/pbfgen/x.pbf"])]
    specs, missing = derive_inputs(
        "promex_id", parent_outs, "mspathfindert",
        {"fasta": "/db/up.fasta"}, ancestors,
    )
    assert "fasta" not in missing  # supplied
    primary = next(s for s in specs if s.input_type == InputType.PRIMARY)
    assert primary.path == "/o/pbfgen/x.pbf"
    assert primary.source_node_id == "pbfgen_id"
    feature = next(s for s in specs if s.name == "feature")
    assert feature.path == "/o/promex/x.ms1ft"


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

def test_each_derived_input_is_declared_on_an_input_slot():
    from topdown_agent.service.specs import TOOL_SPECS

    spec = TOOL_SPECS["mspathfindert"]
    assert not hasattr(spec, "parent_inputs")
    assert [(s.role, s.derive.name) for s in spec.inputs if s.derive] == [
        ("spectra", "spectrum"), ("database", "fasta"), ("feature", "feature")]


def test_missing_inputs_are_reported_in_slot_order():
    specs, missing = derive_inputs("p", [], "mspathfindert")
    assert specs == [] and missing == ["feature", "fasta", "ms1ft"]
    specs, missing = derive_inputs("p", ["/o/notes.txt"], "ionquant")
    assert specs == [] and missing == ["psm", "spectra"]
