"""Typed input bindings — say which artifact a step gets, not just what runs first.

`edges` fix the order; they cannot say *what* flows. Two real defects came out
of that gap:

  * DIA-NN quantifies the original DIA runs, but a non-root step only ever
    receives its predecessors' outputs, so it silently got diaTracer's
    pseudo-DDA mzML and identified nothing.
  * TMT-Integrator needs IonQuant's psm.tsv (the one with reporter-ion
    columns), which was only fixable by rerouting an edge.

A binding names the role and the source:

    inputs:
      spectra: {from: workflow.raw}
      library: {from: build_library.library}
"""
from __future__ import annotations


import pytest

from topdown_agent.templates.loader import validate
from topdown_agent.templates.models import TemplateValidationError


def _doc(**over):
    doc = {
        "id": "t", "label": "t", "description": "d",
        "steps": [
            {"step_id": "convert", "tool": "msconvert", "params": {}},
            {"step_id": "search", "tool": "msfragger-closed", "params": {}},
        ],
        "edges": [{"from": "convert", "to": "search"}],
    }
    doc.update(over)
    return doc


class TestParsing:
    def test_absent_bindings_stay_empty(self):
        t = validate(_doc())
        assert all(s.inputs == () for s in t.steps)

    def test_binding_is_parsed_with_role_and_source(self):
        t = validate(_doc(steps=[
            {"step_id": "convert", "tool": "msconvert"},
            {"step_id": "search", "tool": "msfragger-closed",
             "inputs": {"spectra": {"from": "convert"}}},
        ]))
        search = next(s for s in t.steps if s.step_id == "search")
        assert [(b.name, b.source) for b in search.inputs] == [("spectra", "convert")]

    def test_workflow_raw_needs_no_edge(self):
        """The point of the feature: a mid-DAG step can take the original runs."""
        t = validate(_doc(steps=[
            {"step_id": "convert", "tool": "msconvert"},
            {"step_id": "search", "tool": "msfragger-closed",
             "inputs": {"spectra": {"from": "workflow.raw"}}},
        ]))
        search = next(s for s in t.steps if s.step_id == "search")
        assert search.inputs[0].source == "workflow.raw"

    def test_artifact_suffix_is_kept(self):
        t = validate(_doc(steps=[
            {"step_id": "convert", "tool": "msconvert"},
            {"step_id": "search", "tool": "msfragger-closed",
             "inputs": {"spectra": {"from": "convert.mzml"}}},
        ]))
        search = next(s for s in t.steps if s.step_id == "search")
        assert search.inputs[0].source == "convert.mzml"


class TestValidation:
    def test_rejects_unknown_step_source(self):
        with pytest.raises(TemplateValidationError, match="nosuch"):
            validate(_doc(steps=[
                {"step_id": "convert", "tool": "msconvert"},
                {"step_id": "search", "tool": "msfragger-closed",
                 "inputs": {"spectra": {"from": "nosuch"}}},
            ]))

    def test_rejects_step_source_without_a_matching_edge(self):
        """Bindings refine the DAG; they must not contradict it."""
        with pytest.raises(TemplateValidationError, match="edge"):
            validate(_doc(steps=[
                {"step_id": "convert", "tool": "msconvert"},
                {"step_id": "search", "tool": "msfragger-closed"},
                {"step_id": "report", "tool": "philosopher-report",
                 "inputs": {"psm": {"from": "convert"}}},
            ], edges=[{"from": "convert", "to": "search"},
                      {"from": "search", "to": "report"}]))

    def test_rejects_unknown_workflow_source(self):
        with pytest.raises(TemplateValidationError, match="workflow"):
            validate(_doc(steps=[
                {"step_id": "convert", "tool": "msconvert"},
                {"step_id": "search", "tool": "msfragger-closed",
                 "inputs": {"spectra": {"from": "workflow.bogus"}}},
            ]))

    def test_rejects_malformed_binding(self):
        with pytest.raises(TemplateValidationError, match="from"):
            validate(_doc(steps=[
                {"step_id": "convert", "tool": "msconvert"},
                {"step_id": "search", "tool": "msfragger-closed",
                 "inputs": {"spectra": {"source": "convert"}}},
            ]))
