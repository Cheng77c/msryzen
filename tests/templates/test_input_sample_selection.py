"""Decoy-library validation uses the same selected inputs as the execution plan."""
from __future__ import annotations

import pytest

from topdown_agent.runtime.samples import SampleSet
from topdown_agent.templates.loader import validate
from topdown_agent.templates.semantic_preflight import preflight_template


@pytest.mark.parametrize("key", ["a", "missing"])
def test_selected_search_with_a_decoy_library_returns_a_consistent_preflight(key):
    samples = SampleSet.build(["a", "b"], ["/data/a.mzML", "/data/b.mzML"],
                              manifest_id="confirmed", version=3)
    graph = validate({"id": "selected-search", "label": "selected", "description": "selected",
        "steps": [{"step_id": "dd", "tool": "decoy-database"},
                  {"step_id": "search", "tool": "msfragger-closed", "inputs": {
                      "spectra": {"from": "workflow.raw", "sample_keys": [key]}}}],
        "edges": [{"from": "dd", "to": "search"}]}, origin="user")
    report = preflight_template(graph, raw_paths=list(samples.files.values()),
                                fasta_path="/data/target.fasta", samples=samples)
    if key == "missing":
        assert any(i.code == "INVALID_SAMPLE_SELECTION" for i in report.errors), report.errors
    else:
        assert report.valid, report.errors
        binding = next(b for b in report.execution_plan["sample_bindings"] if b["role"] == "spectra")
        assert (binding["sample_keys"], binding["file_count"], binding["manifest_version"]) == (["a"], 1, 3)
