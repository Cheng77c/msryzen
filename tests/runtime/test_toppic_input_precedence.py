"""Input roles retain the intended source and reject unresolved choices."""
from dataclasses import replace
from pathlib import Path

import pytest

from tests.runtime.test_dag_runner import (  # noqa: F401  (fixtures)
    TH,
    _Edge,
    _isolated_out,
    _result,
    _Step,
    _Template,
    fake_svc,
    manager,
    store,
)
from topdown_agent.runtime.dag_runner import _attribute_inputs, step_input_paths, submit_workflow
from topdown_agent.service import checks
from topdown_agent.service.binding import resolve
from topdown_agent.service.specs import TOOL_SPECS, InputRole, OutputDecl
from topdown_agent.templates.models import InputBinding


@pytest.fixture
def files(tmp_path):
    raw = tmp_path / "original.fasta"
    db = tmp_path / "output-decoys-prepared.fas"
    other = tmp_path / "output-decoys-alternative.fas"
    ms = tmp_path / "sample_ms2.msalign"
    feature = tmp_path / "sample_ms2.feature"
    mzml = tmp_path / "sample.mzML"
    for path in (raw, db, other):
        path.write_text(">p\nMKAILVADE\n")
    ms.write_text("BEGIN IONS\nID=0\nSCANS=1\nPRECURSOR_MASS=1000.5\n100.0 200.0 1\nEND IONS\n")
    feature.write_text("Sample_ID\tID\n0\t0\n")
    mzml.write_text("fixture")
    return {"raw": str(raw), "db": str(db), "other": str(other),
            "ms": str(ms), "feature": str(feature), "mzml": str(mzml)}


def _bindings(with_db=True, reverse=False):
    db = [InputBinding("fasta", "workflow.fasta")]
    if with_db:
        db.append(InputBinding("database", "dbprep"))
    if reverse:
        db.reverse()
    return tuple(db + [InputBinding("spectra", "deconv._ms2.msalign"),
                       InputBinding("feature", "deconv._ms2.feature")])


def _template(bindings, include_db=True):
    steps = [_Step("deconv", "topfd")]
    edges = [_Edge("deconv", "search")]
    if include_db:
        steps.append(_Step("dbprep", "philosopher-database"))
        edges.append(_Edge("dbprep", "search"))
    steps.append(_Step("search", "toppic", inputs=bindings))
    return _Template("input-precedence", steps, edges)


def _paths(template, files):
    search = template.steps[-1]
    produced = {"deconv": [files["ms"], files["feature"]], "dbprep": [files["db"]]}
    return step_input_paths(template, search, TOOL_SPECS["toppic"], produced, [files["mzml"]],
                            files["raw"], None, TOOL_SPECS)


@pytest.mark.parametrize("reverse", [False, True])
def test_upstream_database_replaces_exposed_alias_and_passes_validation(files, reverse):
    template = _template(_bindings(reverse=reverse))
    resolution, paths = _paths(template, files)
    assert len(paths) == 3
    assert set(paths) == {files["db"], files["ms"], files["feature"]}
    checks.validate_inputs(TOOL_SPECS["toppic"], tuple(map(Path, paths)), {})
    groups = _attribute_inputs(paths, {"dbprep": [files["db"]],
                                      "deconv": [files["ms"], files["feature"]]},
                               {"dbprep": "philosopher-database", "deconv": "topfd"}, None)
    assert [g for g in groups if g["role"] == "database"] == [{
        "files": [files["db"]], "source_step_id": "dbprep",
        "source_tool": "philosopher-database", "wiring": "edge", "role": "database"}]
    assert len([b for b in resolution.bindings if b["role"] == "database"]) == 1


def test_without_upstream_database_exposure_is_unchanged(files):
    template = _template(_bindings(with_db=False), include_db=False)
    _, paths = _paths(template, files)
    assert set(paths) == {files["raw"], files["ms"], files["feature"]}
    checks.validate_inputs(TOOL_SPECS["toppic"], tuple(map(Path, paths)), {})


async def test_workflow_submission_validates_only_selected_database(files, manager, fake_svc, tmp_path):
    template = _template(_bindings())
    fake_svc.set("topfd", _result("topfd", outs=(files["ms"], files["feature"])))
    fake_svc.set("philosopher-database", _result("philosopher-database", outs=(files["db"],)))
    fake_svc.set("toppic", _result("toppic"))
    submit = fake_svc.submit
    validated = []

    async def submit_with_validation(tool, input_specs, output_dir, params=None):
        if tool == "toppic":
            paths = tuple(Path(spec.path) for spec in input_specs)
            checks.validate_inputs(TOOL_SPECS["toppic"], paths, {})
            validated.append(paths)
        return await submit(tool, input_specs, output_dir, params)

    fake_svc.submit = submit_with_validation
    ref = await submit_workflow(manager, template=template, raw_files=[files["mzml"]],
                                fasta_path=files["raw"], output_root=tmp_path, thread_id=TH)
    assert ref.ok, [(step.step_id, step.status, step.error) for step in ref.steps]
    assert len(validated) == 1
    assert set(map(str, validated[0])) == {files["db"], files["ms"], files["feature"]}
    node = await manager.job_store.get_node(next(s.node_id for s in ref.steps if s.tool == "toppic"))
    assert {f for group in node.metadata["resolved_inputs"] for f in group["files"]} == set(map(str, validated[0]))


@pytest.mark.parametrize("mode", ["explicit", "automatic", "one_source"])
def test_ambiguous_database_candidates_report_role_paths_and_remedy(files, mode):
    steps = [_Step("dbprep", "philosopher-database"),
             _Step("dbother", "philosopher-database")]
    edges = [_Edge("dbprep", "search"), _Edge("dbother", "search")]
    bindings = ((InputBinding("fasta", "dbprep"), InputBinding("database", "dbother"))
                if mode == "explicit" else ())
    search = _Step("search", "toppic", inputs=bindings)
    template = _Template("ambiguous", steps + [search], edges)
    products = {"dbprep": [files["db"]], "dbother": [files["other"]]}
    if mode == "one_source":
        products = {"dbprep": [files["db"], files["other"]], "dbother": []}
    with pytest.raises(ValueError) as exc:
        step_input_paths(template, search, TOOL_SPECS["toppic"], products, [], None, None, TOOL_SPECS)
    message = str(exc.value)
    assert "database" in message and files["db"] in message and files["other"] in message
    assert "bind_input" in message or "binding" in message


def test_generic_slot_upstream_replaces_workflow_alias(tmp_path):
    raw, processed = str(tmp_path / "raw.tsv"), str(tmp_path / "processed.tsv")
    reader = replace(TOOL_SPECS["toppic"], name="reader", inputs=(
        InputRole("table", (".tsv",), type="annotation_tsv"),), outputs=())
    source = replace(TOOL_SPECS["toppic"], name="processor", inputs=(),
                     outputs=(OutputDecl("*.tsv", "annotation_tsv"),))
    search = _Step("read", "reader", inputs=(InputBinding("old_name", "workflow.raw"),
                                             InputBinding("table", "prepare")))
    template = _Template("generic", [_Step("prepare", "processor"), search],
                         [_Edge("prepare", "read")])
    resolution = resolve(template, search, {"prepare": [processed]},
                         {"raw": [raw], "fasta": []}, {"reader": reader, "processor": source})
    assert resolution.input_files == [processed]


def test_single_source_count_error_names_every_file_and_recognized_role(files, tmp_path):
    unknown = tmp_path / "extra.dat"
    paths = tuple(Path(files[k]) for k in ("db", "raw", "ms", "feature")) + (unknown,)
    with pytest.raises(ValueError) as exc:
        checks.validate_inputs(TOOL_SPECS["toppic"], paths, {})
    message = str(exc.value)
    for path, role in zip(paths, ("database", "database", "spectra", "feature", "unknown")):
        assert f"{path} (role={role})" in message


def test_related_producers_prefer_the_downstream_product(files):
    search = _Step("search", "toppic", inputs=(InputBinding("fasta", "dbprep"),
                                               InputBinding("database", "dbother")))
    template = _Template("chain", [_Step("dbprep", "philosopher-database"),
                                   _Step("dbother", "philosopher-database"), search],
                         [_Edge("dbprep", "dbother"), _Edge("dbother", "search")])
    resolution = resolve(template, search, {"dbprep": [files["db"]], "dbother": [files["other"]]},
                         {"raw": [], "fasta": [files["raw"]]}, TOOL_SPECS)
    assert resolution.input_files == [files["other"]]


def test_unrelated_producers_at_different_distances_remain_ambiguous(files):
    search = _Step("search", "toppic")
    template = _Template("branches", [_Step("dbprep", "philosopher-database"),
                                        _Step("bridge", "topfd"),
                                        _Step("dbother", "philosopher-database"), search],
                         [_Edge("dbprep", "bridge"), _Edge("bridge", "search"),
                          _Edge("dbother", "search")])
    with pytest.raises(ValueError) as exc:
        step_input_paths(template, search, TOOL_SPECS["toppic"],
                         {"dbprep": [files["db"]], "dbother": [files["other"]]},
                         [], None, None, TOOL_SPECS)
    assert "database" in str(exc.value)
    assert files["db"] in str(exc.value) and files["other"] in str(exc.value)


def test_adapter_slot_replaces_workflow_alias_and_rejects_ambiguity(tmp_path):
    raw = str(tmp_path / "original.tsv")
    first = str(tmp_path / "processed.tsv")
    other = str(tmp_path / "alternative.tsv")
    reader = replace(TOOL_SPECS["toppic"], name="adapter", inputs=(), input_roles=(
        InputRole("table", (".tsv",), type="annotation_tsv"),), outputs=())
    source = replace(TOOL_SPECS["toppic"], name="processor", inputs=(),
                     outputs=(OutputDecl("*.tsv", "annotation_tsv"),))
    step = _Step("read", "adapter", inputs=(InputBinding("old_name", "workflow.raw"),
                                           InputBinding("table", "prepare")))
    template = _Template("adapter", [_Step("prepare", "processor"), step],
                         [_Edge("prepare", "read")])
    specs = {"adapter": reader, "processor": source}
    _, paths = step_input_paths(template, step, reader, {"prepare": [first]}, [raw], None, None, specs)
    assert paths == [first]
    with pytest.raises(ValueError) as exc:
        step_input_paths(template, step, reader, {"prepare": [first, other]}, [raw], None, None, specs)
    assert "table" in str(exc.value) and first in str(exc.value) and other in str(exc.value)


async def test_ambiguous_workflow_stops_before_search_submission(files, manager, fake_svc, tmp_path, monkeypatch):
    second = replace(TOOL_SPECS["philosopher-database"], name="second-database")
    monkeypatch.setitem(TOOL_SPECS, "second-database", second)
    search = _Step("search", "toppic", inputs=(InputBinding("fasta", "dbprep"),
                                               InputBinding("database", "dbother")))
    template = _Template("ambiguous-submit", [_Step("dbprep", "philosopher-database"),
                                               _Step("dbother", "second-database"), search],
                         [_Edge("dbprep", "search"), _Edge("dbother", "search")])
    fake_svc.set("philosopher-database", _result("philosopher-database", outs=(files["db"],)))
    fake_svc.set("second-database", _result("second-database", outs=(files["other"],)))
    fake_svc.set("toppic", _result("toppic"))
    ref = await submit_workflow(manager, template=template, raw_files=[files["mzml"]],
                                fasta_path=files["raw"], output_root=tmp_path, thread_id=TH)
    assert ref.failed_at == "search"
    failure = next(step for step in ref.steps if step.step_id == "search")
    assert failure.status == "SUBMIT_FAILED"
    assert "database" in failure.error and files["db"] in failure.error and files["other"] in failure.error
    assert not any(call["tool"] == "toppic" for call in fake_svc.calls)


def test_positional_role_does_not_silently_take_first_explicit_product(tmp_path):
    first, other = str(tmp_path / "first.tsv"), str(tmp_path / "second.tsv")
    reader = replace(TOOL_SPECS["toppic"], name="positional-reader", inputs=(
        InputRole("table", (".tsv",), type="annotation_tsv"),),
        positional_roles=("table",), outputs=())
    source = replace(TOOL_SPECS["toppic"], name="table-producer", inputs=(),
                     outputs=(OutputDecl("*.tsv", "annotation_tsv"),))
    step = _Step("read", "positional-reader", inputs=(InputBinding("table", "prepare"),))
    template = _Template("positional", [_Step("prepare", "table-producer"), step],
                         [_Edge("prepare", "read")])
    with pytest.raises(ValueError) as exc:
        step_input_paths(template, step, reader, {"prepare": [first, other]}, [], None, None,
                         {"positional-reader": reader, "table-producer": source})
    assert "table" in str(exc.value) and first in str(exc.value) and other in str(exc.value)


def test_unrelated_sources_with_distinct_type_refinements_need_a_choice(tmp_path):
    plain = str(tmp_path / "plain.fasta")
    refined = str(tmp_path / "refined.fasta")
    reader = replace(TOOL_SPECS["toppic"], name="reader", inputs=(
        InputRole("database", (".fasta",), type="fasta"),), outputs=())
    plain_source = replace(TOOL_SPECS["toppic"], name="plain-source", inputs=(),
                           outputs=(OutputDecl("*.fasta", "fasta"),))
    refined_source = replace(TOOL_SPECS["toppic"], name="refined-source", inputs=(),
                             outputs=(OutputDecl("*.fasta", "fasta.target_decoy"),))
    step = _Step("read", "reader")
    template = _Template("two-sources", [_Step("a", "plain-source"),
                                          _Step("b", "refined-source"), step],
                         [_Edge("a", "read"), _Edge("b", "read")])
    with pytest.raises(ValueError) as exc:
        step_input_paths(template, step, reader, {"a": [plain], "b": [refined]}, [], None, None,
                         {"reader": reader, "plain-source": plain_source, "refined-source": refined_source})
    assert "database" in str(exc.value) and plain in str(exc.value) and refined in str(exc.value)


def test_explicit_role_recognizes_an_untyped_upstream_output(tmp_path):
    raw, processed = str(tmp_path / "original.tsv"), str(tmp_path / "processed.tsv")
    reader = replace(TOOL_SPECS["toppic"], name="reader", inputs=(
        InputRole("table", (".tsv",), type="annotation_tsv"),), outputs=())
    source = replace(TOOL_SPECS["toppic"], name="processor", inputs=(), outputs=())
    step = _Step("read", "reader", inputs=(InputBinding("old_name", "workflow.raw"),
                                            InputBinding("table", "prepare")))
    template = _Template("untyped-output", [_Step("prepare", "processor"), step],
                         [_Edge("prepare", "read")])
    resolution = resolve(template, step, {"prepare": [processed]},
                         {"raw": [raw], "fasta": []}, {"reader": reader, "processor": source})
    assert resolution.input_files == [processed]


def test_workflow_fas_alias_yields_to_the_prepared_database(files, tmp_path):
    raw_fas = tmp_path / "original.fas"
    raw_fas.write_text(">p\nMK\n")
    inputs = dict(files, raw=str(raw_fas))
    template = _template(_bindings())
    _, paths = _paths(template, inputs)
    assert set(paths) == {inputs["db"], inputs["ms"], inputs["feature"]}
    checks.validate_inputs(TOOL_SPECS["toppic"], tuple(map(Path, paths)), {})


def test_explicit_binding_between_producers_establishes_upstream_relation(files):
    dbother = _Step("dbother", "philosopher-database", inputs=(InputBinding("database", "dbprep"),))
    search = _Step("search", "toppic", inputs=(InputBinding("fasta", "dbprep"),
                                               InputBinding("database", "dbother")))
    template = _Template("bound-chain", [_Step("dbprep", "philosopher-database"), dbother, search],
                         [_Edge("dbother", "search")])
    resolution = resolve(template, search, {"dbprep": [files["db"]], "dbother": [files["other"]]},
                         {"raw": [], "fasta": [files["raw"]]}, TOOL_SPECS)
    assert resolution.input_files == [files["other"]]


def test_whole_graph_database_ambiguity_names_real_files_before_submit(files):
    search = _Step("search", "toppic")
    template = _Template("database-scan", [_Step("dbprep", "philosopher-database"),
                                          _Step("dbother", "philosopher-database"), search], [])
    resolution = resolve(template, search, {"dbprep": [files["db"]], "dbother": [files["other"]]},
                         {"raw": [], "fasta": [files["raw"]]}, TOOL_SPECS)
    gap = next(gap for gap in resolution.missing if gap["role"] == "database")
    assert files["db"] in gap["reason"] and files["other"] in gap["reason"]
    assert "bind_input" in gap["reason"]


def test_whole_graph_scan_prefers_related_later_database(files):
    dbother = _Step("dbother", "philosopher-database", inputs=(InputBinding("database", "dbprep"),))
    search = _Step("search", "toppic")
    template = _Template("database-scan-chain", [_Step("dbprep", "philosopher-database"), dbother, search], [])
    resolution = resolve(template, search, {"dbprep": [files["db"]], "dbother": [files["other"]]},
                         {"raw": [], "fasta": [files["raw"]]}, TOOL_SPECS)
    assert resolution.input_files == [files["other"]]
    assert resolution.synthetic_edges == [("dbother", "search")]
    assert all(gap["role"] != "database" for gap in resolution.missing)


async def test_whole_graph_ambiguity_stops_search_before_submission(files, manager, fake_svc, tmp_path, monkeypatch):
    second = replace(TOOL_SPECS["philosopher-database"], name="second-database")
    monkeypatch.setitem(TOOL_SPECS, "second-database", second)
    template = _Template("unconnected-databases", [_Step("dbprep", "philosopher-database"),
                                                   _Step("dbother", "second-database"),
                                                   _Step("search", "toppic")], [])
    fake_svc.set("philosopher-database", _result("philosopher-database", outs=(files["db"],)))
    fake_svc.set("second-database", _result("second-database", outs=(files["other"],)))
    fake_svc.set("toppic", _result("toppic"))
    ref = await submit_workflow(manager, template=template, raw_files=[files["mzml"]],
                                fasta_path=files["raw"], output_root=tmp_path, thread_id=TH)
    assert ref.failed_at == "search"
    failure = next(step for step in ref.steps if step.step_id == "search")
    assert failure.status == "SUBMIT_FAILED"
    assert "database" in failure.error and files["db"] in failure.error and files["other"] in failure.error
    assert not any(call["tool"] == "toppic" for call in fake_svc.calls)


@pytest.mark.parametrize("declaration", ["typed", "adapter"])
def test_multiple_role_keeps_all_upstream_products_without_originals(tmp_path, declaration):
    raw = [str(tmp_path / "raw-a.tsv"), str(tmp_path / "raw-b.tsv")]
    outputs = [str(tmp_path / "processed-a.tsv"), str(tmp_path / "processed-b.tsv")]
    role = InputRole("tables", (".tsv",), type="annotation_tsv", multiple=True)
    reader = replace(TOOL_SPECS["toppic"], name="batch-reader", inputs=(role,) if declaration == "typed" else (),
                     input_roles=(role,) if declaration == "adapter" else (), outputs=())
    source = replace(TOOL_SPECS["toppic"], name="table-producer", inputs=(),
                     outputs=(OutputDecl("*.tsv", "annotation_tsv"),))
    step = _Step("read", "batch-reader", inputs=(InputBinding("old_name", "workflow.raw"),
                                                 InputBinding("tables", "prepare")))
    template = _Template("batch", [_Step("prepare", "table-producer"), step],
                         [_Edge("prepare", "read")])
    _, paths = step_input_paths(template, step, reader, {"prepare": outputs}, raw, None, None,
                                {"batch-reader": reader, "table-producer": source})
    assert paths == outputs


@pytest.mark.parametrize("declaration", ["typed", "adapter"])
def test_multiple_role_without_upstream_keeps_all_originals(tmp_path, declaration):
    raw = [str(tmp_path / "raw-a.tsv"), str(tmp_path / "raw-b.tsv")]
    role = InputRole("tables", (".tsv",), type="annotation_tsv", multiple=True)
    reader = replace(TOOL_SPECS["toppic"], name="batch-reader", inputs=(role,) if declaration == "typed" else (),
                     input_roles=(role,) if declaration == "adapter" else (), outputs=())
    step = _Step("read", "batch-reader", inputs=(InputBinding("tables", "workflow.raw"),))
    template = _Template("batch-original", [step], [])
    _, paths = step_input_paths(template, step, reader, {}, raw, None, None, {"batch-reader": reader})
    assert paths == raw


@pytest.mark.parametrize("declaration", ["typed", "adapter"])
async def test_disabled_fanout_rejects_multiple_single_role_inputs(
        tmp_path, manager, fake_svc, monkeypatch, declaration):
    raw = [str(tmp_path / "first.tsv"), str(tmp_path / "second.tsv")]
    for path in raw:
        Path(path).write_text("value\n")
    role = InputRole("table", (".tsv",), type="annotation_tsv")
    spec = replace(TOOL_SPECS["toppic"], name="single-reader", inputs=(role,) if declaration == "typed" else (),
                   input_roles=(role,) if declaration == "adapter" else (), outputs=(),
                   auto_fanout_inputs=True, fanout_blocked_by_params=("combine",),
                   reuse_completed_runs=False)
    monkeypatch.setitem(TOOL_SPECS, "single-reader", spec)
    step = _Step("read", "single-reader", params={"combine": True},
                 inputs=(InputBinding("table", "workflow.raw"),))
    template = _Template("not-sharded", [step], [])
    fake_svc.set("single-reader", _result("single-reader"))
    ref = await submit_workflow(manager, template=template, raw_files=raw,
                                fasta_path=None, output_root=tmp_path, thread_id=TH)
    assert ref.failed_at == "read"
    failure = next(s for s in ref.steps if s.step_id == "read")
    assert failure.status == "SUBMIT_FAILED"
    assert "table" in failure.error and all(path in failure.error for path in raw)
    assert not any(call["tool"] == "single-reader" for call in fake_svc.calls)
