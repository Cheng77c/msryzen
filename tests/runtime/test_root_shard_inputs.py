"""Root shards keep shared inputs while restricting the sample dimension."""
from dataclasses import replace

import pytest

from tests.runtime.test_dag_runner import (
    TH,
    _isolated_out,
    _result,
    _Step,
    _Template,
    fake_svc,
    manager,
    store,
)
from topdown_agent.runtime.dag_plan import compile_execution_plan
from topdown_agent.runtime.dag_runner import submit_workflow
from topdown_agent.runtime.samples import SampleSet
from topdown_agent.service.specs import TOOL_SPECS, InputRole, OutputDecl
from topdown_agent.templates.models import InputBinding

RAWS = ["/inputs/A.mzML", "/inputs/B.mzML"]
# The shared file deliberately has the same stem as one sample.
FASTA = "/inputs/A.fasta"


def _samples():
    return SampleSet.build(["A", "B"], RAWS, manifest_id="manifest", version=1)


def _reader(monkeypatch, declaration, *, database=True, param_database=False, annotation=False):
    roles = []
    if database:
        roles.append(InputRole("database", (".fasta",), type="fasta",
                               as_="param:database_path" if param_database else None))
    roles.append(InputRole("spectra", (".mzml",), type="mzml"))
    if annotation:
        roles.append(InputRole("annotation", (".tsv",), type="annotation_tsv"))
    spec = replace(TOOL_SPECS["diaumpire"], name="sample-reader",
                   inputs=tuple(roles) if declaration == "typed" else (),
                   input_roles=tuple(roles) if declaration == "adapter" else (),
                   supported_input_extensions=(".mzml", ".fasta", ".tsv"),
                   outputs=(), expected_output_patterns=(),
                   auto_fanout_inputs=True, fanout_blocked_by_params=(),
                   reuse_completed_runs=False)
    monkeypatch.setitem(TOOL_SPECS, "sample-reader", spec)
    return spec


def _axis(mode):
    return ("samples" if mode == "samples" else None,
            None if mode == "auto-no-manifest" else _samples())


async def _run(manager, fake_svc, tmp_path, step, samples, *, annotation=None):
    fake_svc.set("sample-reader", _result("sample-reader"))
    template = _Template("root-shards", [step], [])
    ref = await submit_workflow(manager, template=template, raw_files=RAWS,
                                fasta_path=FASTA, annotation_path=annotation,
                                output_root=tmp_path, samples=samples, thread_id=TH)
    assert ref.ok, [(s.step_id, s.status, s.error) for s in ref.steps]
    return template, {s.step_id: await manager.job_store.get_node(s.node_id) for s in ref.steps}


@pytest.mark.parametrize("declaration", ["typed", "adapter"])
@pytest.mark.parametrize("binding", ["explicit", "automatic"])
@pytest.mark.parametrize("mode", ["samples", "auto-manifest", "auto-no-manifest"])
async def test_each_root_shard_keeps_its_sample_and_shared_database(
        manager, fake_svc, tmp_path, monkeypatch, declaration, binding, mode):
    _reader(monkeypatch, declaration)
    axis, samples = _axis(mode)
    bindings = (InputBinding("database", "workflow.fasta"),
                InputBinding("spectra", "workflow.raw")) if binding == "explicit" else ()
    _, nodes = await _run(manager, fake_svc, tmp_path,
                          _Step("read", "sample-reader", inputs=bindings, map_over=axis), samples)
    assert {key: [i.path for i in node.inputs] for key, node in nodes.items()} == {
        "read[A]": [FASTA, RAWS[0]], "read[B]": [FASTA, RAWS[1]],
    }
    for node in nodes.values():
        groups = node.metadata["resolved_inputs"]
        assert [p for group in groups for p in group["files"]] == [i.path for i in node.inputs]
        assert all(group["source_step_id"] is None for group in groups)


@pytest.mark.parametrize("declaration", ["typed", "adapter"])
@pytest.mark.parametrize("mode", ["samples", "auto-manifest", "auto-no-manifest"])
async def test_root_shards_without_a_database_keep_only_their_own_sample(
        manager, fake_svc, tmp_path, monkeypatch, declaration, mode):
    _reader(monkeypatch, declaration, database=False)
    axis, samples = _axis(mode)
    _, nodes = await _run(manager, fake_svc, tmp_path,
                          _Step("read", "sample-reader", map_over=axis), samples)
    assert {key: [i.path for i in node.inputs] for key, node in nodes.items()} == {
        "read[A]": [RAWS[0]], "read[B]": [RAWS[1]],
    }


@pytest.mark.parametrize("mode", ["samples", "auto-manifest"])
async def test_root_shards_respect_a_sample_selection_and_keep_the_database(
        manager, fake_svc, tmp_path, monkeypatch, mode):
    _reader(monkeypatch, "typed")
    axis, samples = _axis(mode)
    bindings = (InputBinding("database", "workflow.fasta"),
                InputBinding("spectra", "workflow.raw", ("B",)))
    _, nodes = await _run(manager, fake_svc, tmp_path,
                          _Step("read", "sample-reader", inputs=bindings, map_over=axis), samples)
    assert list(nodes) == ["read[B]"]
    assert [i.path for i in nodes["read[B]"].inputs] == [FASTA, RAWS[1]]
    assert nodes["read[B]"].metadata["input_sample_selection"]["spectra"]["sample_keys"] == ["B"]


@pytest.mark.parametrize("declaration", ["typed", "adapter"])
@pytest.mark.parametrize("mode", ["samples", "auto-manifest", "auto-no-manifest"])
async def test_root_shards_keep_an_explicitly_bound_upstream_database(
        manager, fake_svc, tmp_path, monkeypatch, declaration, mode):
    _reader(monkeypatch, declaration)
    source = replace(TOOL_SPECS["diaumpire"], name="shared-source", inputs=(), input_roles=(),
                     outputs=(OutputDecl("*.fasta", "fasta"),), auto_fanout_inputs=False,
                     reuse_completed_runs=False)
    monkeypatch.setitem(TOOL_SPECS, "shared-source", source)
    upstream = "/upstream/A.fasta"
    fake_svc.set("shared-source", _result("shared-source", outs=(upstream,)))
    fake_svc.set("sample-reader", _result("sample-reader"))
    axis, samples = _axis(mode)
    bindings = (InputBinding("database", "a_source.fasta"),
                InputBinding("spectra", "workflow.raw"))
    template = _Template("upstream-root", [_Step("a_source", "shared-source"),
                         _Step("read", "sample-reader", inputs=bindings, map_over=axis)], [])
    ref = await submit_workflow(manager, template=template, raw_files=RAWS, fasta_path=FASTA,
                                output_root=tmp_path, samples=samples, thread_id=TH)
    assert ref.ok, [(s.step_id, s.status, s.error) for s in ref.steps]
    nodes = {s.step_id: await manager.job_store.get_node(s.node_id)
             for s in ref.steps if s.step_id.startswith("read[")}
    assert {key: [i.path for i in node.inputs] for key, node in nodes.items()} == {
        "read[A]": [upstream, RAWS[0]], "read[B]": [upstream, RAWS[1]],
    }
    for node in nodes.values():
        assert any(g["source_step_id"] == "a_source" and g["files"] == [upstream]
                   for g in node.metadata["resolved_inputs"])


@pytest.mark.parametrize("declaration", ["typed", "adapter"])
@pytest.mark.parametrize("mode", ["samples", "auto-manifest", "auto-no-manifest"])
async def test_explicit_upstream_sample_products_are_paired_and_keep_the_shared_database(
        manager, fake_svc, tmp_path, monkeypatch, declaration, mode):
    _reader(monkeypatch, declaration)
    source = replace(TOOL_SPECS["diaumpire"], name="shared-source", inputs=(), input_roles=(),
                     outputs=(OutputDecl("*.fasta", "fasta"), OutputDecl("*.mzML", "mzml")),
                     auto_fanout_inputs=False, reuse_completed_runs=False)
    monkeypatch.setitem(TOOL_SPECS, "shared-source", source)
    database = "/upstream/A.fasta"
    products = ["/upstream/A.mzML", "/upstream/B.mzML"]
    fake_svc.set("shared-source", _result("shared-source", outs=(database, *products)))
    fake_svc.set("sample-reader", _result("sample-reader"))
    axis, samples = _axis(mode)
    if samples is not None:
        samples = SampleSet.build(["first", "second"], RAWS, manifest_id="manifest", version=1)
    bindings = (InputBinding("database", "a_source.fasta"),
                InputBinding("spectra", "a_source.mzML"))
    template = _Template("upstream-samples", [_Step("a_source", "shared-source"),
                         _Step("read", "sample-reader", inputs=bindings, map_over=axis)], [])
    ref = await submit_workflow(manager, template=template, raw_files=RAWS, fasta_path=FASTA,
                                output_root=tmp_path, samples=samples, thread_id=TH)
    assert ref.ok, [(s.step_id, s.status, s.error) for s in ref.steps]
    nodes = {s.step_id: await manager.job_store.get_node(s.node_id)
             for s in ref.steps if s.step_id.startswith("read[")}
    labels = ("first", "second") if samples is not None else ("A", "B")
    assert {key: [i.path for i in node.inputs] for key, node in nodes.items()} == {
        f"read[{labels[0]}]": [database, products[0]],
        f"read[{labels[1]}]": [database, products[1]],
    }


@pytest.mark.parametrize("declaration", ["typed", "adapter"])
async def test_duplicate_shared_bindings_are_deduplicated_in_declaration_order(
        manager, fake_svc, tmp_path, monkeypatch, declaration):
    _reader(monkeypatch, declaration)
    bindings = (InputBinding("database", "workflow.fasta"),
                InputBinding("database", "workflow.fasta"),
                InputBinding("spectra", "workflow.raw"))
    _, nodes = await _run(manager, fake_svc, tmp_path,
                          _Step("read", "sample-reader", inputs=bindings, map_over="samples"),
                          _samples())
    assert {key: [i.path for i in node.inputs] for key, node in nodes.items()} == {
        "read[A]": [FASTA, RAWS[0]], "read[B]": [FASTA, RAWS[1]],
    }


@pytest.mark.parametrize("mode", ["samples", "auto-no-manifest"])
async def test_root_shards_keep_a_shared_upstream_annotation(
        manager, fake_svc, tmp_path, monkeypatch, mode):
    _reader(monkeypatch, "typed", annotation=True)
    source = replace(TOOL_SPECS["diaumpire"], name="shared-source", inputs=(), input_roles=(),
                     outputs=(OutputDecl("*.tsv", "annotation_tsv"),), auto_fanout_inputs=False,
                     reuse_completed_runs=False)
    monkeypatch.setitem(TOOL_SPECS, "shared-source", source)
    annotation = "/upstream/A.tsv"
    fake_svc.set("shared-source", _result("shared-source", outs=(annotation,)))
    fake_svc.set("sample-reader", _result("sample-reader"))
    axis, samples = _axis(mode)
    bindings = (InputBinding("database", "workflow.fasta"),
                InputBinding("spectra", "workflow.raw"),
                InputBinding("annotation", "a_source.tsv"))
    template = _Template("upstream-annotation", [_Step("a_source", "shared-source"),
                         _Step("read", "sample-reader", inputs=bindings, map_over=axis)], [])
    ref = await submit_workflow(manager, template=template, raw_files=RAWS, fasta_path=FASTA,
                                output_root=tmp_path, samples=samples, thread_id=TH)
    assert ref.ok, [(s.step_id, s.status, s.error) for s in ref.steps]
    nodes = {s.step_id: await manager.job_store.get_node(s.node_id)
             for s in ref.steps if s.step_id.startswith("read[")}
    assert {key: [i.path for i in node.inputs] for key, node in nodes.items()} == {
        "read[A]": [FASTA, RAWS[0], annotation],
        "read[B]": [FASTA, RAWS[1], annotation],
    }


@pytest.mark.parametrize("declaration", ["typed", "adapter"])
async def test_explicit_upstream_is_scheduled_before_its_root_shards(
        manager, fake_svc, tmp_path, monkeypatch, declaration):
    _reader(monkeypatch, declaration)
    source = replace(TOOL_SPECS["diaumpire"], name="shared-source", inputs=(), input_roles=(),
                     outputs=(OutputDecl("*.fasta", "fasta"),), auto_fanout_inputs=False,
                     reuse_completed_runs=False)
    monkeypatch.setitem(TOOL_SPECS, "shared-source", source)
    database = "/upstream/A.fasta"
    fake_svc.set("shared-source", _result("shared-source", outs=(database,)))
    fake_svc.set("sample-reader", _result("sample-reader"))
    bindings = (InputBinding("database", "z_source.fasta"),
                InputBinding("spectra", "workflow.raw"))
    template = _Template("upstream-order", [
        _Step("a_read", "sample-reader", inputs=bindings, map_over="samples"),
        _Step("z_source", "shared-source")], [])
    ref = await submit_workflow(manager, template=template, raw_files=RAWS, fasta_path=FASTA,
                                output_root=tmp_path, samples=_samples(), thread_id=TH)
    assert ref.ok, [(s.step_id, s.status, s.error) for s in ref.steps]
    assert ref.steps[0].step_id == "z_source"
    nodes = {s.step_id: await manager.job_store.get_node(s.node_id)
             for s in ref.steps if s.step_id.startswith("a_read[")}
    assert {key: [i.path for i in node.inputs] for key, node in nodes.items()} == {
        "a_read[A]": [database, RAWS[0]], "a_read[B]": [database, RAWS[1]],
    }


async def test_two_bindings_to_one_upstream_do_not_duplicate_the_ordering_edge(
        manager, fake_svc, tmp_path, monkeypatch):
    _reader(monkeypatch, "typed")
    source = replace(TOOL_SPECS["diaumpire"], name="shared-source", inputs=(), input_roles=(),
                     outputs=(OutputDecl("*.fasta", "fasta.target_decoy"),
                              OutputDecl("*.mzML", "mzml")), auto_fanout_inputs=False,
                     reuse_completed_runs=False)
    monkeypatch.setitem(TOOL_SPECS, "shared-source", source)
    database = "/upstream/shared.fasta"
    products = ["/upstream/A.mzML", "/upstream/B.mzML"]
    fake_svc.set("shared-source", _result("shared-source", outs=(database, *products)))
    fake_svc.set("sample-reader", _result("sample-reader"))
    bindings = (InputBinding("spectra", "z_source.mzML"),)
    template = _Template("two-wirings", [
        _Step("a_read", "sample-reader", inputs=bindings, map_over="samples"),
        _Step("z_source", "shared-source")], [])
    plan = compile_execution_plan(template, raw_paths=RAWS, samples=_samples())
    assert plan.synthetic_edges.count(("z_source", "a_read")) == 1
    ref = await submit_workflow(manager, template=template, raw_files=RAWS, fasta_path=FASTA,
                                output_root=tmp_path, samples=_samples(), thread_id=TH)
    assert ref.ok, [(s.step_id, s.status, s.error) for s in ref.steps]
    nodes = {s.step_id: await manager.job_store.get_node(s.node_id)
             for s in ref.steps if s.step_id.startswith("a_read[")}
    assert {key: [i.path for i in node.inputs] for key, node in nodes.items()} == {
        "a_read[A]": [products[0], database], "a_read[B]": [products[1], database],
    }


async def test_sharded_upstream_products_keep_their_recorded_sample_owner(
        store, tmp_path, monkeypatch):
    from tests.runtime.test_dag_runner import _FakeToolService
    from topdown_agent.runtime.job_manager import JobManager
    from topdown_agent.runtime.lineage import LineageStore

    class SourceService(_FakeToolService):
        async def submit(self, tool, input_specs, output_dir, params=None):
            if tool == "sample-source":
                raw = next(item.path for item in input_specs if item.path in RAWS)
                owner = "A" if raw == RAWS[0] else "B"
                other = "B" if owner == "A" else "A"
                self.set(tool, _result(tool, outs=(f"/upstream/{owner}/{other}.mzML",)))
            return await super().submit(tool, input_specs, output_dir, params)

    _reader(monkeypatch, "typed")
    source = replace(TOOL_SPECS["diaumpire"], name="sample-source",
                     outputs=(OutputDecl("*.mzML", "mzml"),),
                     expected_output_patterns=(), reuse_completed_runs=False)
    monkeypatch.setitem(TOOL_SPECS, "sample-source", source)
    svc = SourceService()
    svc.set("sample-reader", _result("sample-reader"))
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store, lineage_store=LineageStore())
    bindings = (InputBinding("database", "workflow.fasta"),
                InputBinding("spectra", "z_source.mzML"))
    template = _Template("recorded-owner", [
        _Step("a_read", "sample-reader", inputs=bindings, map_over="samples"),
        _Step("z_source", "sample-source", map_over="samples")], [])
    ref = await submit_workflow(jm, template=template, raw_files=RAWS, fasta_path=FASTA,
                                output_root=tmp_path, samples=_samples(), thread_id=TH)
    assert ref.ok, [(s.step_id, s.status, s.error) for s in ref.steps]
    nodes = {s.step_id: await store.get_node(s.node_id)
             for s in ref.steps if s.step_id.startswith("a_read[")}
    assert {key: [i.path for i in node.inputs] for key, node in nodes.items()} == {
        "a_read[A]": [FASTA, "/upstream/A/B.mzML"],
        "a_read[B]": [FASTA, "/upstream/B/A.mzML"],
    }
    for key, node in nodes.items():
        assert node.metadata["sample_key"] == key.removeprefix("a_read[").removesuffix("]")
        assert any(group["source_step_id"] == "z_source" for group in node.metadata["resolved_inputs"])


@pytest.mark.parametrize("mode", ["samples", "auto-manifest"])
async def test_preflight_and_execution_use_the_same_shard_input_constructor(
        manager, fake_svc, tmp_path, monkeypatch, mode):
    from topdown_agent.runtime import dag_runner

    _reader(monkeypatch, "typed", param_database=True, annotation=True)
    axis, samples = _axis(mode)
    step = _Step("read", "sample-reader", map_over=axis)
    template = _Template("shared-constructor", [step], [])
    seen = []
    original = dag_runner.step_input_paths

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        if kwargs.get("sample_key") is not None:
            seen.append((kwargs["sample_key"], result))
        return result

    monkeypatch.setattr(dag_runner, "step_input_paths", capture)
    plan = compile_execution_plan(template, raw_paths=RAWS, samples=samples, fasta_given=True)
    assert not plan.missing_inputs
    assert {key for key, _ in seen} == {"A", "B"}
    for key, (resolution, paths) in seen:
        assert paths == [RAWS[0 if key == "A" else 1], "/workflow/annotation.tsv"]
        assert resolution.param_values == {"database_path": "/workflow/target.fasta"}
    seen.clear()
    _, nodes = await _run(manager, fake_svc, tmp_path, step, samples, annotation="/inputs/A.tsv")
    assert {key for key, _ in seen} == {"A", "B"}
    for key, node in nodes.items():
        expected = RAWS[0 if key == "read[A]" else 1]
        assert [i.path for i in node.inputs] == [expected, "/inputs/A.tsv"]
        assert node.params["database_path"] == FASTA


def test_preflight_uses_the_same_constructor_for_fanout_without_a_manifest(monkeypatch):
    from topdown_agent.runtime import dag_runner

    _reader(monkeypatch, "typed")
    template = _Template("no-manifest", [_Step("read", "sample-reader")], [])
    seen = {}
    original = dag_runner.step_input_paths

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        if kwargs.get("shard_id") is not None:
            seen[kwargs["shard_id"]] = result[1]
        return result

    monkeypatch.setattr(dag_runner, "step_input_paths", capture)
    plan = compile_execution_plan(template, raw_paths=RAWS, fasta_given=True)
    assert not plan.missing_inputs
    assert seen == {"A": ["/workflow/target.fasta", RAWS[0]],
                    "B": ["/workflow/target.fasta", RAWS[1]]}


async def test_preflight_and_execution_choose_the_same_fanout_samples(
        manager, fake_svc, tmp_path, monkeypatch):
    from topdown_agent.runtime import dag_runner

    _reader(monkeypatch, "typed")
    raw_files = ["/inputs/A.mzML", "/inputs/B.raw"]
    samples = SampleSet.build(["A", "B"], raw_files, manifest_id="manifest", version=1)
    template = _Template("different-formats", [_Step("read", "sample-reader")], [])
    seen = []
    original = dag_runner.step_input_paths

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        if kwargs.get("sample_key") is not None:
            seen.append(kwargs["sample_key"])
        return result

    monkeypatch.setattr(dag_runner, "step_input_paths", capture)
    plan = compile_execution_plan(template, raw_paths=raw_files, samples=samples, fasta_given=True)
    assert seen == ["A", "B"]
    assert any("sample B" in gap["reason"] for gap in plan.missing_inputs)
    fake_svc.set("sample-reader", _result("sample-reader"))
    ref = await submit_workflow(manager, template=template, raw_files=raw_files, fasta_path=FASTA,
                                output_root=tmp_path, samples=samples, thread_id=TH)
    assert ref.ok, [(s.step_id, s.status, s.error) for s in ref.steps]
    assert {s.step_id for s in ref.steps} == {"read[A]", "read[B]"}
    nodes = {s.step_id: await manager.job_store.get_node(s.node_id) for s in ref.steps}
    assert [i.path for i in nodes["read[A]"].inputs] == [FASTA, raw_files[0]]
    assert [i.path for i in nodes["read[B]"].inputs] == [FASTA]


async def test_preflight_checks_each_fanout_format_without_a_manifest(
        manager, fake_svc, tmp_path, monkeypatch):
    _reader(monkeypatch, "typed")
    raw_files = ["/inputs/A.mzML", "/inputs/B.raw"]
    template = _Template("different-formats", [_Step("read", "sample-reader")], [])
    plan = compile_execution_plan(template, raw_paths=raw_files, fasta_given=True)
    assert any(gap["role"] == "spectra" and "sample B (raw)" in gap["reason"]
               for gap in plan.missing_inputs), plan.missing_inputs
    fake_svc.set("sample-reader", _result("sample-reader"))
    ref = await submit_workflow(manager, template=template, raw_files=raw_files, fasta_path=FASTA,
                                output_root=tmp_path, thread_id=TH)
    assert ref.ok, [(s.step_id, s.status, s.error) for s in ref.steps]
    nodes = {s.step_id: await manager.job_store.get_node(s.node_id) for s in ref.steps}
    assert set(nodes) == {"read[A]", "read[B]"}
    assert [i.path for i in nodes["read[A]"].inputs] == [FASTA, raw_files[0]]
    assert [i.path for i in nodes["read[B]"].inputs] == [FASTA]


async def test_preflight_and_execution_leave_a_shared_only_root_unsharded(
        manager, fake_svc, tmp_path, monkeypatch):
    from topdown_agent.runtime import dag_runner

    spec = _reader(monkeypatch, "typed")
    monkeypatch.setitem(TOOL_SPECS, "sample-reader", replace(spec, inputs=(spec.inputs[0],)))
    template = _Template("shared-only", [_Step("read", "sample-reader")], [])
    seen = []
    original = dag_runner.step_input_paths

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        if kwargs.get("sample_key") is not None:
            seen.append(kwargs["sample_key"])
        return result

    monkeypatch.setattr(dag_runner, "step_input_paths", capture)
    plan = compile_execution_plan(template, raw_paths=RAWS, samples=_samples(), fasta_given=True)
    assert not plan.missing_inputs
    assert seen == []
    fake_svc.set("sample-reader", _result("sample-reader"))
    ref = await submit_workflow(manager, template=template, raw_files=RAWS, fasta_path=FASTA,
                                output_root=tmp_path, samples=_samples(), thread_id=TH)
    assert ref.ok and [s.step_id for s in ref.steps] == ["read"]
    node = await manager.job_store.get_node(ref.steps[0].node_id)
    assert [i.path for i in node.inputs] == [FASTA]
