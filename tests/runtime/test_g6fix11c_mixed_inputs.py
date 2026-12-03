"""Run-level files must reach declared slots without crossing sample boundaries."""
from dataclasses import replace
from pathlib import Path

import pytest

from tests.runtime.test_dag_runner import TH, _isolated_out, _result, fake_svc, manager, store  # noqa: F401 -- fixtures by name
from topdown_agent.runtime.dag_plan import compile_execution_plan
from topdown_agent.runtime.dag_runner import submit_workflow
from topdown_agent.runtime.samples import SampleSet
from topdown_agent.service import binding
from topdown_agent.service.specs import TOOL_SPECS, InputRole
from topdown_agent.templates.loader import validate
from topdown_agent.templates.semantic_preflight import preflight_template


@pytest.fixture
def mixed_spec(monkeypatch):
    roles = (InputRole("spectra", (".mzml",)),
             InputRole("psms", (".pep.xml",)),
             InputRole("database", (".fasta",)))
    spec = replace(TOOL_SPECS["sage"], inputs=(), input_roles=roles,
                   supported_input_extensions=(".mzml", ".pep.xml", ".fasta"),
                   param_defs={}, outputs=(), expected_output_patterns=(),
                   auto_fanout_inputs=True, fanout_blocked_by_params=(),
                   reuse_completed_runs=False)
    monkeypatch.setitem(TOOL_SPECS, "sage", spec)
    return spec


def graph(*, explicit=False, samples=False):
    step = {"step_id": "read", "tool": "sage"}
    if explicit:
        step["inputs"] = {"spectra": {"from": "workflow.raw"},
                          "psms": {"from": "workflow.raw"},
                          "database": {"from": "workflow.fasta"}}
    if samples:
        step["map_over"] = "samples"
    return validate({"id": "mixed", "label": "mixed", "description": "test",
                     "steps": [step], "edges": []}, origin="user", specs=TOOL_SPECS)


def paths(tmp_path, *names):
    result = []
    for name in names:
        path = tmp_path / name
        path.write_text(name)
        result.append(str(path))
    return result


def capture_preflight(monkeypatch):
    seen = []
    original = binding.resolve_role_inputs

    def capture(*args, **kwargs):
        resolution = original(*args, **kwargs)
        seen.append({row["role"]: row["files"] for row in resolution.bindings})
        return resolution

    monkeypatch.setattr(binding, "resolve_role_inputs", capture)
    return seen


@pytest.mark.parametrize("explicit", [False, True], ids=["automatic", "explicit"])
async def test_single_sample_preflight_and_execution_receive_all_roles(
        mixed_spec, explicit, monkeypatch, manager, fake_svc, tmp_path):
    mzml, psms, fasta = paths(tmp_path, "run.mzML", "result.pep.xml", "shared.fasta")
    template = graph(explicit=explicit)
    seen = capture_preflight(monkeypatch)
    report = preflight_template(template, specs=TOOL_SPECS, raw_paths=[mzml, psms],
                                fasta_path=fasta, submitting=True)
    assert not report.errors, report.errors
    expected = {"spectra": [mzml], "psms": [psms], "database": [fasta]}
    assert expected in seen, seen
    fake_svc.set("sage", _result("sage"))
    ref = await submit_workflow(manager, template=template, raw_files=[mzml, psms],
                                fasta_path=fasta, output_root=tmp_path, thread_id=TH)
    assert ref.ok, [(s.step_id, s.status, s.error) for s in ref.steps]
    assert len(fake_svc.calls) == 1
    assert set(fake_svc.calls[0]["inputs"]) == {mzml, psms, fasta}


@pytest.mark.parametrize("mode", ["auto", "manifest", "samples"])
@pytest.mark.parametrize("explicit", [False, True], ids=["automatic", "explicit"])
async def test_multiple_samples_pair_their_own_files_and_share_fasta(
        mixed_spec, mode, explicit, monkeypatch, manager, fake_svc, tmp_path):
    a, b, ap, bp, fasta = paths(tmp_path, "A.mzML", "B.mzML", "A.pep.xml",
                                "B.pep.xml", "shared.fasta")
    samples = (None if mode == "auto" else
               SampleSet.build(["A", "B"], [a, b], manifest_id="m", version=1))
    template = graph(explicit=explicit, samples=mode == "samples")
    seen = capture_preflight(monkeypatch)
    report = preflight_template(template, specs=TOOL_SPECS, raw_paths=[a, b, ap, bp],
                                fasta_path=fasta, samples=samples, has_samples=samples is not None,
                                submitting=True)
    assert not report.errors, report.errors
    expected = [{"spectra": [a], "psms": [ap], "database": [fasta]},
                {"spectra": [b], "psms": [bp], "database": [fasta]}]
    assert all(item in seen for item in expected), seen
    fake_svc.set("sage", _result("sage"))
    ref = await submit_workflow(manager, template=template, raw_files=[a, b, ap, bp],
                                fasta_path=fasta, samples=samples, output_root=tmp_path, thread_id=TH)
    assert ref.ok, [(s.step_id, s.status, s.error) for s in ref.steps]
    nodes = {s.step_id: await manager.job_store.get_node(s.node_id) for s in ref.steps}
    assert {key: {item.path for item in node.inputs} for key, node in nodes.items()} == {
        "read[A]": {a, ap, fasta}, "read[B]": {b, bp, fasta},
    }


@pytest.mark.parametrize("mode", ["auto", "samples"])
async def test_companions_follow_the_longest_sample_name(
        mixed_spec, mode, monkeypatch, manager, fake_svc, tmp_path):
    first, second, first_psms, second_psms, fasta = paths(
        tmp_path, "run.mzML", "run-2.mzML", "run.pep.xml", "run-2.pep.xml", "shared.fasta")
    samples = (None if mode == "auto" else
               SampleSet.build(["one", "two"], [first, second], manifest_id="m", version=1))
    template = graph(samples=mode == "samples")
    seen = capture_preflight(monkeypatch)
    raw = [first, second, first_psms, second_psms]
    report = preflight_template(template, specs=TOOL_SPECS, raw_paths=raw,
                                fasta_path=fasta, samples=samples, has_samples=samples is not None,
                                submitting=True)
    assert not report.errors, report.errors
    assert {"spectra": [first], "psms": [first_psms], "database": [fasta]} in seen
    assert {"spectra": [second], "psms": [second_psms], "database": [fasta]} in seen
    fake_svc.set("sage", _result("sage"))
    ref = await submit_workflow(manager, template=template, raw_files=raw,
                                fasta_path=fasta, samples=samples, output_root=tmp_path, thread_id=TH)
    assert ref.ok, [(s.step_id, s.status, s.error) for s in ref.steps]
    nodes = {s.step_id: await manager.job_store.get_node(s.node_id) for s in ref.steps}
    labels = ("run", "run-2") if samples is None else ("one", "two")
    assert {key: {item.path for item in node.inputs} for key, node in nodes.items()} == {
        f"read[{labels[0]}]": {first, first_psms, fasta},
        f"read[{labels[1]}]": {second, second_psms, fasta},
    }


@pytest.mark.parametrize("mode", ["auto", "samples"])
@pytest.mark.parametrize("bad_name", ["A.pep.xml", "B.xml"], ids=["cross-sample", "wrong-suffix"])
def test_missing_or_cross_sample_companion_is_rejected(mixed_spec, mode, bad_name, tmp_path):
    a, b, bad, fasta = paths(tmp_path, "A.mzML", "B.mzML", bad_name, "shared.fasta")
    samples = (None if mode == "auto" else
               SampleSet.build(["A", "B"], [a, b], manifest_id="m", version=1))
    template = graph(samples=mode == "samples")
    report = preflight_template(template, specs=TOOL_SPECS, raw_paths=[a, b, bad],
                                fasta_path=fasta, samples=samples, has_samples=samples is not None,
                                submitting=True)
    assert any(issue.code == "MISSING_INPUT" and issue.field.endswith(".psms")
               and "B" in issue.message for issue in report.errors), report.errors


@pytest.mark.parametrize("missing", ["psms", "fasta"])
def test_single_sample_missing_required_role_is_rejected(mixed_spec, missing, tmp_path):
    mzml, psms, fasta = paths(tmp_path, "A.mzML", "A.pep.xml", "shared.fasta")
    raw = [mzml] if missing == "psms" else [mzml, psms]
    report = preflight_template(graph(), specs=TOOL_SPECS, raw_paths=raw,
                                fasta_path=None if missing == "fasta" else fasta,
                                submitting=True)
    role = "database" if missing == "fasta" else missing
    assert any(issue.code == "MISSING_INPUT" and issue.field.endswith("." + role)
               for issue in report.errors), report.errors


def test_unrecognized_submitted_file_is_reported_unchecked(mixed_spec, tmp_path):
    mzml, psms, extra, fasta = paths(tmp_path, "A.mzML", "A.pep.xml", "extra.bin", "shared.fasta")
    plan = compile_execution_plan(graph(), specs=TOOL_SPECS, raw_paths=[mzml, psms, extra],
                                  fasta_given=True, fasta_path=fasta)
    assert any(Path(extra).name in item["reason"] for item in plan.unchecked_inputs), plan


@pytest.mark.parametrize("mode", ["auto", "samples"])
def test_unpaired_companion_is_reported_unchecked(mixed_spec, mode, tmp_path):
    a, b, ap, bp, extra, fasta = paths(tmp_path, "A.mzML", "B.mzML", "A.pep.xml",
                                       "B.pep.xml", "unassigned.pep.xml", "shared.fasta")
    samples = (None if mode == "auto" else
               SampleSet.build(["A", "B"], [a, b], manifest_id="m", version=1))
    plan = compile_execution_plan(graph(samples=mode == "samples"), specs=TOOL_SPECS,
                                  raw_paths=[a, b, ap, bp, extra], samples=samples,
                                  fasta_given=True, fasta_path=fasta)
    assert any(Path(extra).name in item["reason"] for item in plan.unchecked_inputs), plan


@pytest.mark.parametrize("explicit", [False, True], ids=["automatic", "explicit"])
async def test_typed_slots_resolve_submitted_files_by_declared_extensions(
        mixed_spec, explicit, monkeypatch, manager, fake_svc, tmp_path):
    roles = (InputRole("spectra", (".mzml",), type="mzml"),
             InputRole("psms", (".pep.xml",), type="pepxml"),
             InputRole("database", (".fasta",), type="fasta"))
    monkeypatch.setitem(TOOL_SPECS, "sage", replace(mixed_spec, inputs=roles, input_roles=()))
    mzml, psms, fasta = paths(tmp_path, "run.mzML", "result.pep.xml", "shared.fasta")
    template = graph(explicit=explicit)
    seen = []
    original = binding.resolve

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        seen.append({row["role"]: row["files"] for row in result.bindings})
        return result

    monkeypatch.setattr(binding, "resolve", capture)
    report = preflight_template(template, specs=TOOL_SPECS, raw_paths=[mzml, psms],
                                fasta_path=fasta, submitting=True)
    assert not report.errors, report.errors
    assert {"spectra": [mzml], "psms": [psms], "database": [fasta]} in seen, seen
    fake_svc.set("sage", _result("sage"))
    ref = await submit_workflow(manager, template=template, raw_files=[mzml, psms],
                                fasta_path=fasta, output_root=tmp_path, thread_id=TH)
    assert ref.ok, [(s.step_id, s.status, s.error) for s in ref.steps]
    assert len(fake_svc.calls) == 1
    assert set(fake_svc.calls[0]["inputs"]) == {mzml, psms, fasta}


def test_typed_file_slot_rejects_a_nonmatching_suffix(mixed_spec, monkeypatch, tmp_path):
    roles = (InputRole("spectra", (".mzml",), type="mzml"),
             InputRole("psms", (".pep.xml",), type="file"),
             InputRole("database", (".fasta",), type="fasta"))
    monkeypatch.setitem(TOOL_SPECS, "sage", replace(mixed_spec, inputs=roles, input_roles=()))
    mzml, wrong, fasta = paths(tmp_path, "A.mzML", "A.xml", "shared.fasta")
    report = preflight_template(graph(), specs=TOOL_SPECS, raw_paths=[mzml, wrong],
                                fasta_path=fasta, submitting=True)
    assert any(issue.code == "MISSING_INPUT" and issue.field.endswith(".psms")
               for issue in report.errors), report.errors
