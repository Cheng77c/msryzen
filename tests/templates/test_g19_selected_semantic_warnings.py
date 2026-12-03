"""Graph hints use the same confirmed sample selection as the run plan."""
from __future__ import annotations

import pytest

from topdown_agent.runtime.samples import SampleSet
from topdown_agent.templates.loader import validate
from topdown_agent.templates.semantic_preflight import preflight_template


def _graph(right_key):
    return validate({
        "id": "selected-hints", "label": "selected hints", "description": "",
        "steps": [
            {"step_id": sid, "tool": "msfragger-closed", "inputs": {
                "spectra": {"from": "workflow.raw", "sample_keys": [key]}}}
            for sid, key in (("left", "a"), ("right", right_key))
        ] + [{"step_id": "merged", "tool": "peptideprophet"}],
        "edges": [{"from": sid, "to": "merged"} for sid in ("left", "right")],
    }, origin="user")


@pytest.mark.parametrize("right_key,overlaps", [("a", True), ("b", False)])
def test_selected_search_hints_match_the_resolved_spectra(right_key, overlaps):
    samples = SampleSet.build(["a", "b"], ["/data/a.mzML", "/data/b.mzML"],
                              manifest_id="confirmed", version=1)
    report = preflight_template(_graph(right_key), raw_paths=list(samples.files.values()),
                                fasta_path="/data/target.fasta", samples=samples)
    assert report.valid, report.errors
    found = [w for w in report.warnings if w.code == "OVERLAPPING_SEARCH_RESULTS"]
    assert len(found) == int(overlaps)
    assert all(w.severity == "warning" for w in found)
    selections = {b["step_id"]: b["sample_keys"] for b in
                  report.execution_plan["sample_bindings"] if b["role"] == "spectra"}
    assert selections == {"left": ["a"], "right": [right_key]}


@pytest.mark.parametrize("missing_manifest", [False, True])
def test_invalid_selection_keeps_its_structured_preflight_error(missing_manifest):
    samples = None if missing_manifest else SampleSet.build(
        ["a", "b"], ["/data/a.mzML", "/data/b.mzML"],
        manifest_id="confirmed", version=1)
    report = preflight_template(_graph("missing"),
                                raw_paths=["/data/a.mzML", "/data/b.mzML"],
                                fasta_path="/data/target.fasta", samples=samples)
    assert not report.valid
    assert any(e.code == "INVALID_SAMPLE_SELECTION" for e in report.errors)
