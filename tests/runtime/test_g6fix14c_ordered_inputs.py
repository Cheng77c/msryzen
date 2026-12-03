"""Persisted role bindings must reach positional adapters in declared order."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from topdown_agent.runtime.dag_runner import step_input_paths
from topdown_agent.runtime.graph_doc import empty_doc
from topdown_agent.runtime.samples import SampleSet
from topdown_agent.service.specs import InputRole, OutputDecl, TOOL_SPECS
from topdown_agent.templates.loader import validate
from topdown_agent.templates.semantic_preflight import preflight_template
from tests.helpers.state import make_job_store
from topdown_agent.service import checks


async def _case(tmp_path: Path, reverse_bindings: bool, reverse_datasets: bool,
                feature: bool, *, invalid_role: str | None = None,
                missing_fasta: bool = False, fasta_suffix: str = ".fasta"):
    spectrum = tmp_path / "sample.mzML"
    fasta = tmp_path / ("database" + fasta_suffix)
    feature_file = tmp_path / "sample.ms1ft"
    spectrum.write_text("<mzML/>\n")
    fasta.write_text(">protein\nPEPTIDE\n")
    feature_file.write_text("feature\n")
    bindings = {"spectra_mzml": {"from": "workflow.raw"},
                "database": {"from": "workflow.fasta"}}
    if feature:
        bindings["feature"] = {"from": "workflow.raw"}
    if invalid_role == "swapped":
        bindings["spectra_mzml"] = {"from": "workflow.fasta"}
        bindings["database"] = {"from": "workflow.raw"}
    elif invalid_role == "unknown":
        bindings["other"] = {"from": "workflow.raw"}
    step = {"step_id": "search", "tool": "mspathfindert", "params": {},
            "inputs": bindings}
    tab = {"tab_id": "tab", "panel": "bottom-up", "title": "tab", "origin": "user",
           "steps": [step], "edges": [], "positions": {}, "runs": [], "selection": []}
    doc = {**empty_doc(), "active_tab_id": "tab",
           "panel_active": {"top-down": None, "bottom-up": "tab"}, "tabs": [tab]}
    store = await make_job_store(tmp_path)
    try:
        await store.save_graph_doc("ordered-inputs", doc)
        saved = await store.get_graph_doc("ordered-inputs")
    finally:
        await store.close()
    loaded_step = saved["tabs"][0]["steps"][0]
    loaded_bindings = loaded_step["inputs"]
    assert list(loaded_bindings) == sorted(loaded_bindings)
    if reverse_bindings:
        loaded_step["inputs"] = dict(reversed(list(loaded_bindings.items())))
    template = validate({"id": "ordered", "label": "ordered", "description": "test",
                         "steps": [loaded_step], "edges": []}, origin="user")
    datasets = [str(spectrum)] + ([] if missing_fasta else [str(fasta)])
    if feature:
        datasets.append(str(feature_file))
    if reverse_datasets:
        datasets.reverse()
    raw = [p for p in datasets if not p.lower().endswith((".fasta", ".fa", ".fas"))]
    db = next((p for p in datasets if p.lower().endswith((".fasta", ".fa", ".fas"))), None)
    return template, raw, db, str(spectrum), str(feature_file)


def _execute(template, raw, db):
    step = template.steps[0]
    return step_input_paths(template, step, TOOL_SPECS[step.tool], {}, raw, db, None, TOOL_SPECS)


def _preview(report):
    return next(item["files"] for item in report.execution_plan["ordered_inputs"]
                if item["step_id"] == "search")


@pytest.mark.asyncio
@pytest.mark.parametrize("reverse_bindings", [False, True])
@pytest.mark.parametrize("reverse_datasets", [False, True])
@pytest.mark.parametrize("feature", [False, True])
async def test_preflight_shows_persisted_positional_order(
        tmp_path, reverse_bindings, reverse_datasets, feature):
    template, raw, db, spectrum, feature_file = await _case(
        tmp_path, reverse_bindings, reverse_datasets, feature)
    report = preflight_template(template, raw_paths=raw, fasta_path=db, submitting=True)
    assert report.valid, report.errors
    assert _preview(report) == [spectrum, db] + ([feature_file] if feature else [])


@pytest.mark.asyncio
@pytest.mark.parametrize("reverse_bindings", [False, True])
@pytest.mark.parametrize("reverse_datasets", [False, True])
@pytest.mark.parametrize("feature", [False, True])
async def test_execution_uses_persisted_positional_order(
        tmp_path, reverse_bindings, reverse_datasets, feature):
    template, raw, db, spectrum, feature_file = await _case(
        tmp_path, reverse_bindings, reverse_datasets, feature)
    resolution, files = _execute(template, raw, db)
    assert not resolution.missing
    assert files == [spectrum, db] + ([feature_file] if feature else [])
    checks.validate_inputs(TOOL_SPECS["mspathfindert"], tuple(map(Path, files)), {})


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid_role", ["swapped", "unknown"])
async def test_wrong_roles_are_reported_by_preflight_and_execution(tmp_path, invalid_role):
    template, raw, db, _, _ = await _case(tmp_path, False, False, False,
                                          invalid_role=invalid_role)
    report = preflight_template(template, raw_paths=raw, fasta_path=db, submitting=True)
    resolution, files = _execute(template, raw, db)
    assert not report.valid
    assert resolution.missing
    assert _preview(report) == files == []
    with pytest.raises(ValueError):
        checks.validate_inputs(TOOL_SPECS["mspathfindert"], tuple(map(Path, files)), {})


@pytest.mark.asyncio
async def test_missing_fasta_does_not_shift_feature_into_second_slot(tmp_path):
    template, raw, db, spectrum, _ = await _case(tmp_path, False, True, True,
                                                  missing_fasta=True)
    report = preflight_template(template, raw_paths=raw, fasta_path=db, submitting=True)
    resolution, files = _execute(template, raw, db)
    assert not report.valid
    assert any(gap["role"] == "database" for gap in resolution.missing)
    assert _preview(report) == files == [spectrum]
    with pytest.raises(ValueError):
        checks.validate_inputs(TOOL_SPECS["mspathfindert"], tuple(map(Path, files)), {})


@pytest.mark.asyncio
async def test_no_role_information_is_not_reported_as_validated(tmp_path):
    template, raw, db, _, _ = await _case(tmp_path, False, False, False)
    spec = replace(TOOL_SPECS["mspathfindert"], inputs=(), input_roles=())
    report = preflight_template(template, raw_paths=raw, fasta_path=db, submitting=True,
                                specs={**TOOL_SPECS, "mspathfindert": spec})
    assert not report.valid
    assert any(item["step_id"] == "search" for item in report.execution_plan["unchecked_inputs"])


@pytest.mark.asyncio
@pytest.mark.parametrize("suffix", [".fa", ".fas"])
async def test_declared_database_suffixes_follow_the_adapter(tmp_path, suffix):
    template, raw, db, spectrum, _ = await _case(tmp_path, False, False, False,
                                                  fasta_suffix=suffix)
    report = preflight_template(template, raw_paths=raw, fasta_path=db, submitting=True)
    resolution, files = _execute(template, raw, db)
    assert report.valid, report.errors
    assert not resolution.missing
    assert _preview(report) == files == [spectrum, db]
    checks.validate_inputs(TOOL_SPECS["mspathfindert"], tuple(map(Path, files)), {})


@pytest.mark.parametrize("tool,roles", [
    ("topfd", ("spectra",)), ("flashdeconv", ("spectra",)),
    ("pbfgen", ("spectra",)), ("promex", ("spectra",)),
    ("mspathfindert", ("spectra", "database", "feature")),
    ("percolator", ("pin",)), ("philosopher-database", ("database",)),
    ("diaumpire", ("spectra",)), ("diatracer", ("spectra",)),
])
def test_in_tree_positional_adapters_declare_their_order_and_suffixes(tool, roles):
    spec = TOOL_SPECS[tool]
    assert getattr(spec, "positional_roles", ()) == roles
    for role in roles:
        members = [slot for slot in spec.inputs
                   if slot.role == role or slot.role == f"{role}_{slot.type}"]
        assert members and all(slot.extensions for slot in members)


def test_upstream_type_does_not_override_the_positional_suffix(tmp_path):
    spectrum = tmp_path / "sample.mzML"
    fasta = tmp_path / "database.fasta"
    spectrum.write_text("<mzML/>\n")
    fasta.write_text(">protein\nPEPTIDE\n")
    specs = {**TOOL_SPECS, "promex": replace(
        TOOL_SPECS["promex"], outputs=(OutputDecl("*.csv", "ms1ft"),))}
    template = validate({"id": "typed-output", "label": "typed-output", "description": "test",
                         "steps": [{"step_id": "source", "tool": "promex"},
                                   {"step_id": "search", "tool": "mspathfindert", "inputs": {
                                       "spectra_mzml": {"from": "workflow.raw"},
                                       "database": {"from": "workflow.fasta"}}}],
                         "edges": [{"from": "source", "to": "search"}]},
                        origin="user", specs=specs)
    report = preflight_template(template, raw_paths=[str(spectrum)], fasta_path=str(fasta),
                                submitting=True, specs=specs)
    _, files = step_input_paths(template, template.steps[1], specs["mspathfindert"],
                                {"source": [str(tmp_path / "source.csv")]},
                                [str(spectrum)], str(fasta), None, specs)
    assert _preview(report) == [str(spectrum), str(fasta)]
    assert files == [str(spectrum), str(fasta)]


def test_preflight_shows_the_actual_positional_order_for_each_sample(tmp_path):
    spectra = [tmp_path / "first.mzML", tmp_path / "second.mzML"]
    fasta = tmp_path / "database.fasta"
    for path in spectra:
        path.write_text("<mzML/>\n")
    fasta.write_text(">protein\nPEPTIDE\n")
    raw = list(map(str, spectra))
    samples = SampleSet.build(["first", "second"], raw, manifest_id="manifest", version=1)
    template = validate({"id": "samples", "label": "samples", "description": "test",
                         "steps": [{"step_id": "search", "tool": "mspathfindert",
                                    "map_over": "samples", "inputs": {
                                        "spectra_mzml": {"from": "workflow.raw"},
                                        "database": {"from": "workflow.fasta"}}}],
                         "edges": []}, origin="user")
    report = preflight_template(template, raw_paths=raw, fasta_path=str(fasta),
                                samples=samples, has_samples=True, submitting=True)
    entries = report.execution_plan["ordered_inputs"]
    assert [(item["sample_key"], item["files"]) for item in entries] == [
        (key, [samples.files[key], str(fasta)]) for key in samples.keys]
    for item in entries:
        _, files = step_input_paths(template, template.steps[0], TOOL_SPECS["mspathfindert"],
                                    {}, raw, str(fasta), None, TOOL_SPECS,
                                    strict_single=True, samples=samples,
                                    sample_key=item["sample_key"])
        assert item["files"] == files


def test_parameter_injection_is_not_a_positional_input(tmp_path):
    spectrum = tmp_path / "sample.mzML"
    fasta = tmp_path / "database.fasta"
    spectrum.write_text("<mzML/>\n")
    fasta.write_text(">protein\nPEPTIDE\n")
    base = TOOL_SPECS["mspathfindert"]
    spec = replace(base, inputs=(*base.inputs, InputRole(
        "reference", (), type="fasta", as_="param:reference")))
    specs = {**TOOL_SPECS, "mspathfindert": spec}
    template = validate({"id": "params", "label": "params", "description": "test",
                         "steps": [{"step_id": "search", "tool": "mspathfindert", "inputs": {
                             "database": {"from": "workflow.fasta"},
                             "reference": {"from": "workflow.fasta"},
                             "spectra_mzml": {"from": "workflow.raw"}}}],
                         "edges": []}, origin="user", specs=specs)
    resolution, files = step_input_paths(template, template.steps[0], spec, {},
                                          [str(spectrum)], str(fasta), None, specs)
    assert not resolution.missing
    assert resolution.param_values["reference"] == str(fasta)
    report = preflight_template(template, raw_paths=[str(spectrum)], fasta_path=str(fasta),
                                submitting=True, specs=specs)
    assert report.valid, report.errors
    assert _preview(report) == files == [str(spectrum), str(fasta)]
