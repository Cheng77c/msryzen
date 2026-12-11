"""Slot declarations must be visible to editing and input planning."""
from dataclasses import replace

import pytest

from tests.agent.test_edit_workflow import _edit, adapter  # noqa: F401
from tests.agent.test_edit_workflow_map_over_samples import _manifest
from topdown_agent.runtime.dag_plan import compile_execution_plan, shadowed_edge_warnings
from topdown_agent.runtime.samples import SampleSet
from topdown_agent.service.specs import InputRole, OutputDecl, TOOL_SPECS
from topdown_agent.templates.loader import validate
from topdown_agent.templates.semantic_preflight import preflight_template


@pytest.fixture
def role_spec(monkeypatch):
    spec = replace(
        TOOL_SPECS["sage"], inputs=(),
        input_roles=(InputRole("spectra", (".mzml", ".mgf"), multiple=True),
                     InputRole("database", (".fasta", ".fa"))),
        supported_input_extensions=(".mzml", ".mgf", ".fasta", ".fa"),
    )
    monkeypatch.setitem(TOOL_SPECS, "sage", spec)
    return spec


def _graph(inputs=None):
    return validate({"id": "slots", "label": "slots", "description": "test",
                     "steps": [{"step_id": "search", "tool": "sage", "inputs": inputs or {}}],
                     "edges": []}, origin="user", specs=TOOL_SPECS)


@pytest.mark.asyncio
async def test_editor_accepts_declared_roles_and_previews_them(adapter, role_spec):
    env = await _edit(adapter, [
        {"op": "add_step", "step_id": "search", "tool": "sage"},
        {"op": "bind_input", "step_id": "search", "role": "spectra", "source": "workflow.raw"},
        {"op": "bind_input", "step_id": "search", "role": "database", "source": "workflow.fasta"},
    ])
    assert env["ok"], env
    assert {b["role"] for b in env["data"]["preflight"]["bindings"]} >= {"spectra", "database"}


@pytest.mark.asyncio
@pytest.mark.parametrize("wrong", ["spectra_mzml", "database_fasta"])
async def test_editor_rejects_unknown_roles_and_lists_declared(adapter, role_spec, wrong):
    env = await _edit(adapter, [
        {"op": "add_step", "step_id": "search", "tool": "sage"},
        {"op": "bind_input", "step_id": "search", "role": wrong, "source": "workflow.raw"},
    ])
    assert not env["ok"], env
    assert "spectra" in env["message"] and "database" in env["message"], env


def test_plan_reports_missing_database_when_no_fasta_was_supplied(role_spec):
    graph = _graph({"spectra": {"from": "workflow.raw"}, "database": {"from": "workflow.fasta"}})
    missing = compile_execution_plan(graph, specs=TOOL_SPECS, raw_paths=["/data/a.mzML"],
                                     fasta_given=False).missing_inputs
    assert any(m["role"] == "database" and "FASTA" in m["reason"].upper() for m in missing), missing
    present = compile_execution_plan(graph, specs=TOOL_SPECS, raw_paths=["/data/a.mzML"],
                                     fasta_given=True).missing_inputs
    assert not present, present


def test_preflight_preserves_the_supplied_database_extension(role_spec, monkeypatch):
    spec = replace(role_spec, input_roles=(role_spec.input_roles[0], InputRole("database", (".fa",))))
    monkeypatch.setitem(TOOL_SPECS, "sage", spec)
    samples = SampleSet.build(["a"], ["/data/a.mzML"], manifest_id="confirmed", version=1)
    graph = _graph({"spectra": {"from": "workflow.raw", "sample_keys": ["a"]},
                    "database": {"from": "workflow.fasta"}})
    report = preflight_template(graph, specs=TOOL_SPECS, samples=samples, submitting=True,
                                raw_paths=["/data/a.mzML"], fasta_path="/data/library.fa")
    assert not any(e.code == "MISSING_INPUT" and e.field.endswith(".database") for e in report.errors)
    assert any(b["role"] == "database" for b in report.execution_plan.get("sample_bindings", []))


def test_missing_fasta_is_named_when_the_slot_only_accepts_fa(role_spec, monkeypatch):
    spec = replace(role_spec, input_roles=(role_spec.input_roles[0], InputRole("database", (".fa",))))
    monkeypatch.setitem(TOOL_SPECS, "sage", spec)
    graph = _graph({"spectra": {"from": "workflow.raw"}, "database": {"from": "workflow.fasta"}})
    missing = compile_execution_plan(graph, specs=TOOL_SPECS, raw_paths=["/data/a.mzML"],
                                     fasta_given=False).missing_inputs
    assert any(m["role"] == "database" and "FASTA" in m["reason"].upper() for m in missing), missing


@pytest.mark.asyncio
async def test_confirmed_manifest_allows_matching_sample_keys(adapter, role_spec, tmp_path):
    sample = tmp_path / "a.mzML"
    sample.write_text("spectrum")
    rec = await _manifest(adapter, {"a": str(sample)}, confirm=True)
    env = await _edit(adapter, [
        {"op": "add_step", "step_id": "search", "tool": "sage"},
        {"op": "set_samples", "manifest_id": rec["manifest_id"], "version": rec["version"]},
        {"op": "set_map_over", "step_id": "search", "map_over": "samples"},
        {"op": "bind_input", "step_id": "search", "role": "spectra", "source": "workflow.raw",
         "sample_keys": ["a"]},
        {"op": "bind_input", "step_id": "search", "role": "database", "source": "workflow.fasta"},
    ])
    assert env["ok"], env
    bindings = env["data"]["preflight"]["bindings"]
    assert any(b["role"] == "spectra" and b.get("sample_keys") == ["a"] for b in bindings), bindings


@pytest.mark.asyncio
async def test_receipt_says_when_input_slots_could_not_be_checked(adapter, monkeypatch):
    monkeypatch.setitem(TOOL_SPECS, "sage", replace(TOOL_SPECS["sage"], inputs=(), input_roles=()))
    env = await _edit(adapter, [{"op": "add_step", "step_id": "search", "tool": "sage"}])
    assert env["ok"], env
    assert "未检查" in env["message"] and "0 missing inputs" not in env["message"], env


def test_shadow_warning_uses_the_target_role_extensions(role_spec):
    src = {"step_id": "up", "tool": "source"}
    dst = {"step_id": "search", "tool": "sage", "inputs": {
        "spectra": {"from": "workflow.raw"}, "database": {"from": "workflow.fasta"}}}
    mgf = replace(TOOL_SPECS["msconvert"], outputs=(OutputDecl("*.mgf", "file"),))
    fasta = replace(mgf, outputs=(OutputDecl("*.fasta", "file"),))
    warnings = shadowed_edge_warnings(src, dst, {"source": mgf, "sage": role_spec})
    assert {w["field"] for w in warnings} == {"steps.search.inputs.spectra"}, warnings
    warnings = shadowed_edge_warnings(src, dst, {"source": fasta, "sage": role_spec})
    assert {w["field"] for w in warnings} == {"steps.search.inputs.database"}, warnings


def test_shadow_warning_for_combined_output_formats():
    src = {"step_id": "frag", "tool": "msfragger-closed", "params": {}}
    dst = {"step_id": "perc", "tool": "percolator", "inputs": {"pin": {"from": "other.pin"}}}
    warnings = shadowed_edge_warnings(src, dst, TOOL_SPECS)
    assert [(warning["code"], warning["field"]) for warning in warnings] == [
        ("EDGE_SHADOWED_BY_BINDING", "steps.perc.inputs.pin")
    ]


@pytest.mark.parametrize("pattern", ["database.fasta", "database-*.fasta"])
def test_known_fasta_output_name_still_warns_for_the_database_slot(role_spec, pattern):
    src = {"step_id": "up", "tool": "source"}
    dst = {"step_id": "search", "tool": "sage", "inputs": {"database": {"from": "workflow.fasta"}}}
    fasta = replace(TOOL_SPECS["msconvert"], outputs=(OutputDecl(pattern, "file"),), param_defs={})
    warnings = shadowed_edge_warnings(src, dst, {"source": fasta, "sage": role_spec})
    assert {w["field"] for w in warnings} == {"steps.search.inputs.database"}, warnings


def test_shadow_warning_is_silent_for_an_unknown_role(role_spec):
    src = {"step_id": "up", "tool": "source"}
    dst = {"step_id": "search", "tool": "sage", "inputs": {"unknown": {"from": "workflow.raw"}}}
    mgf = replace(TOOL_SPECS["msconvert"], outputs=(OutputDecl("*.mgf", "file"),))
    assert not shadowed_edge_warnings(src, dst, {"source": mgf, "sage": role_spec})


def test_shadow_warning_respects_the_source_selected_output_format(role_spec):
    dst_spec = replace(role_spec, input_roles=(InputRole("spectra", (".mzml",)),))
    src = {"step_id": "up", "tool": "msconvert", "params": {"output_format": "mgf"}}
    dst = {"step_id": "search", "tool": "sage", "inputs": {"spectra": {"from": "workflow.raw"}}}
    assert not shadowed_edge_warnings(src, dst, {"msconvert": TOOL_SPECS["msconvert"], "sage": dst_spec})


def test_shadow_warning_is_silent_when_source_output_format_is_unknown(role_spec):
    src = {"step_id": "up", "tool": "msconvert", "params": {"output_format": "unknown"}}
    dst = {"step_id": "search", "tool": "sage", "inputs": {"spectra": {"from": "workflow.raw"}}}
    assert not shadowed_edge_warnings(src, dst, {"msconvert": TOOL_SPECS["msconvert"], "sage": role_spec})


def test_shadow_warning_dispatches_output_format_by_capability_not_tool_name(role_spec):
    dst_spec = replace(role_spec, input_roles=(InputRole("spectra", (".mzml",)),))
    dst = {"step_id": "search", "tool": "sage", "inputs": {"spectra": {"from": "workflow.raw"}}}
    converter_spec = replace(TOOL_SPECS["msconvert"], name="custom-converter")
    src = {"step_id": "up", "tool": "custom-converter", "params": {"output_format": "mgf"}}
    assert not shadowed_edge_warnings(src, dst, {"custom-converter": converter_spec, "sage": dst_spec})
    non_converter = replace(TOOL_SPECS["msconvert"], capabilities=("spectra_producer",))
    src_no_cap = {"step_id": "up", "tool": "msconvert", "params": {"output_format": "mgf"}}
    assert shadowed_edge_warnings(src_no_cap, dst, {"msconvert": non_converter, "sage": dst_spec})
