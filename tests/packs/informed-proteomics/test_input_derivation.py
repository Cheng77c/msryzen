"""Per-suite tests split from tests/runtime/test_input_derivation.py."""
from __future__ import annotations

from topdown_agent.runtime.input_derivation import (
    derive_inputs,
)
from topdown_agent.runtime.models import InputType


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

def test_each_derived_input_is_declared_on_an_input_slot():
    from topdown_agent.service.specs import TOOL_SPECS

    spec = TOOL_SPECS["mspathfindert"]
    assert not hasattr(spec, "parent_inputs")
    assert [(s.role, s.derive.name) for s in spec.inputs if s.derive] == [
        ("spectra", "spectrum"), ("database", "fasta"), ("feature", "feature")]
