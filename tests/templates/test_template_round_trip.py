"""Saving a template must not quietly strip its execution semantics.

The canvas hands back whatever it loaded, so a writer that only knows
step_id/tool/params turns a DIA template into one whose DIA-NN reads its
predecessor's pseudo spectra again — green, and wrong.
"""
from __future__ import annotations

import pytest

from topdown_agent.agent.adapter import template_to_yaml_dict
from topdown_agent.templates.loader import TemplateValidationError, validate


DOC = {
    "id": "rt", "label": "rt", "description": "d",
    "steps": [
        {"step_id": "convert", "tool": "msconvert"},
        {"step_id": "search", "tool": "msfragger-closed", "map_over": "convert"},
        {"step_id": "report", "tool": "philosopher-report",
         "inputs": {"psm": {"from": "search"}, "spectra": {"from": "workflow.raw"}}},
    ],
    "edges": [{"from": "convert", "to": "search"},
              {"from": "search", "to": "report"}],
}


def test_bindings_and_map_over_survive_a_round_trip():
    out = template_to_yaml_dict(validate(DOC, origin="user"))
    by_id = {s["step_id"]: s for s in out["steps"]}
    assert by_id["search"]["map_over"] == "convert"
    assert by_id["report"]["inputs"] == {
        "psm": {"from": "search"}, "spectra": {"from": "workflow.raw"}
    }


def test_round_trip_output_reloads_identically():
    once = template_to_yaml_dict(validate(DOC, origin="user"))
    twice = template_to_yaml_dict(validate(once, origin="user"))
    assert once == twice


def test_steps_without_the_new_fields_stay_clean():
    """No empty `inputs: {}` / `map_over: null` noise in ordinary templates."""
    out = template_to_yaml_dict(validate({
        "id": "plain", "label": "p", "description": "d",
        "steps": [{"step_id": "convert", "tool": "msconvert"}],
        "edges": [],
    }, origin="user"))
    assert set(out["steps"][0]) == {"step_id", "tool"}


def test_sample_selection_survives_template_save_export_and_reload():
    from topdown_agent.runtime.templates_user import build_template

    binding = {"from": "workflow.raw", "sample_keys": ["HeLa.rep1", "第二组"]}
    step = {"step_id": "convert", "tool": "msconvert", "inputs": {"spectra": binding}}
    saved = build_template(tab={"steps": [step], "edges": []}, template_id="chosen")
    exported = template_to_yaml_dict(validate(saved, origin="user"))
    assert exported["steps"][0]["inputs"]["spectra"] == binding
    assert template_to_yaml_dict(validate(exported, origin="user")) == exported


@pytest.mark.parametrize("keys", [None, 7, "sample"])
def test_template_save_preserves_invalid_selection_for_validation(keys):
    from topdown_agent.runtime.templates_user import build_template

    step = {"step_id": "convert", "tool": "msconvert", "inputs": {
        "spectra": {"from": "workflow.raw", "sample_keys": keys}}}
    with pytest.raises(TemplateValidationError, match="sample_keys"):
        validate(build_template(tab={"steps": [step], "edges": []}, template_id="invalid"), origin="user")
