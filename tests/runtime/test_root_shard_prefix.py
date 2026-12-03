from dataclasses import replace

import pytest

from tests.runtime.test_dag_runner import _Edge
from tests.runtime.test_root_shard_inputs import (
    TH,
    _isolated_out,
    _reader,
    _result,
    _Step,
    _Template,
    fake_svc,
    manager,
    store,
)
from topdown_agent.runtime.dag_plan import compile_execution_plan
from topdown_agent.runtime.dag_runner import shard_raw_files, submit_workflow
from topdown_agent.runtime.samples import SampleSet
from topdown_agent.service.specs import TOOL_SPECS, OutputDecl
from topdown_agent.templates.models import InputBinding

FASTA = "/inputs/db.fasta"
PREFIX_PAIRS = [
    ("/inputs/run1.mzML", "/inputs/run1_rep2.mzML"),
    ("/inputs/A.mzML", "/inputs/A-2.mzML"),
]


@pytest.mark.parametrize("raws", PREFIX_PAIRS, ids=["underscore", "hyphen"])
@pytest.mark.parametrize("declaration", ["typed", "adapter"])
@pytest.mark.parametrize("mode", ["no-manifest", "auto-manifest", "samples"])
async def test_prefix_named_runs_keep_only_their_own_spectrum(
        manager, fake_svc, tmp_path, monkeypatch, raws, declaration, mode):
    _reader(monkeypatch, declaration)
    fake_svc.set("sample-reader", _result("sample-reader"))
    samples = (None if mode == "no-manifest" else
               SampleSet.build(["s1", "s2"], list(raws), manifest_id="manifest", version=1))
    step = _Step("read", "sample-reader", map_over="samples" if mode == "samples" else None)
    ref = await submit_workflow(manager, template=_Template("prefix", [step], []),
                                raw_files=list(raws), fasta_path=FASTA,
                                output_root=tmp_path, samples=samples, thread_id=TH)
    assert ref.ok, [(step.step_id, step.status, step.error) for step in ref.steps]
    nodes = {step.step_id: await manager.job_store.get_node(step.node_id) for step in ref.steps}
    labels = ("s1", "s2") if samples is not None else tuple(
        path.rsplit("/", 1)[-1].rsplit(".", 1)[0] for path in raws)
    assert {key: [item.path for item in node.inputs] for key, node in nodes.items()} == {
        f"read[{labels[0]}]": [FASTA, raws[0]],
        f"read[{labels[1]}]": [FASTA, raws[1]],
    }


@pytest.mark.parametrize("raws", PREFIX_PAIRS, ids=["underscore", "hyphen"])
def test_preflight_assigns_prefix_named_runs_to_their_own_shards(monkeypatch, raws):
    from topdown_agent.runtime import dag_runner

    _reader(monkeypatch, "typed")
    template = _Template("prefix", [_Step("read", "sample-reader")], [])
    seen = {}
    original = dag_runner.step_input_paths

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        if kwargs.get("shard_id") is not None:
            seen[kwargs["shard_id"]] = result[1]
        return result

    monkeypatch.setattr(dag_runner, "step_input_paths", capture)
    plan = compile_execution_plan(template, raw_paths=raws, fasta_given=True)
    assert not plan.missing_inputs
    labels = tuple(path.rsplit("/", 1)[-1].rsplit(".", 1)[0] for path in raws)
    assert seen == {
        labels[0]: ["/workflow/target.fasta", raws[0]],
        labels[1]: ["/workflow/target.fasta", raws[1]],
    }


@pytest.mark.parametrize(("shard", "expected"), [
    ("A_Q1", ["/inputs/A.mzML"]),
    ("A_Q2", ["/inputs/A.mzML"]),
    ("B_Q1", ["/inputs/B.mzML"]),
])
def test_product_shards_keep_their_unowned_parent_spectrum(shard, expected):
    raws = ["/inputs/A.mzML", "/inputs/B.mzML", "/inputs/C.mzML"]
    assert shard_raw_files(raws, shard, ["A_Q1", "A_Q2", "B_Q1"]) == expected


@pytest.mark.parametrize("dependency", ["synthetic", "declared"])
async def test_sample_preflight_and_execution_pass_the_same_shard_ids(
        manager, fake_svc, tmp_path, monkeypatch, dependency):
    from topdown_agent.runtime import dag_runner

    _reader(monkeypatch, "typed")
    source = replace(TOOL_SPECS["diaumpire"], name="sample-source", inputs=(), input_roles=(),
                     outputs=(OutputDecl("*.mzML", "mzml"),), auto_fanout_inputs=False,
                     reuse_completed_runs=False)
    monkeypatch.setitem(TOOL_SPECS, "sample-source", source)
    raws = ["/inputs/A.mzML", "/inputs/B.mzML"]
    products = ["/upstream/A.mzML", "/upstream/B.mzML"]
    samples = SampleSet.build(["A", "B"], raws, manifest_id="manifest", version=1)
    fake_svc.set("sample-source", _result("sample-source", outs=tuple(products)))
    fake_svc.set("sample-reader", _result("sample-reader"))
    bindings = (InputBinding("database", "workflow.fasta"),
                InputBinding("spectra", "source.mzML"))
    edges = [] if dependency == "synthetic" else [_Edge("source", "read")]
    template = _Template("sample-root", [
        _Step("source", "sample-source"),
        _Step("read", "sample-reader", inputs=bindings, map_over="samples"),
    ], edges)
    seen = {"preflight": [], "execution": []}
    original = dag_runner.step_input_paths

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        if args[1].step_id == "read" and kwargs.get("sample_key") is not None:
            phase = "execution" if "paired_sources" in kwargs else "preflight"
            seen[phase].append((kwargs["sample_key"], kwargs.get("shard_id")))
        return result

    monkeypatch.setattr(dag_runner, "step_input_paths", capture)
    plan = compile_execution_plan(template, raw_paths=raws, samples=samples, fasta_given=True)
    assert (("source", "read") in plan.synthetic_edges) == (dependency == "synthetic")
    assert not plan.missing_inputs
    ref = await submit_workflow(manager, template=template, raw_files=raws, fasta_path=FASTA,
                                output_root=tmp_path, samples=samples, thread_id=TH)
    assert ref.ok, [(step.step_id, step.status, step.error) for step in ref.steps]
    nodes = {step.step_id: await manager.job_store.get_node(step.node_id)
             for step in ref.steps if step.step_id.startswith("read[")}
    assert {key: [item.path for item in node.inputs] for key, node in nodes.items()} == {
        "read[A]": [FASTA, products[0]], "read[B]": [FASTA, products[1]],
    }
    expected = ({("A", "A"), ("B", "B")} if dependency == "synthetic" else
                {("A", None), ("B", None)})
    assert set(seen["preflight"]) == expected
    assert set(seen["execution"]) == expected
