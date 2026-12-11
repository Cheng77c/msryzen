"""Explicit input selections isolate experiments without changing the tab's sample list."""
from __future__ import annotations

import pytest

from tests.runtime import test_samples_pairing as _pairing
from tests.runtime.test_samples_pairing import (
    Rig,
    _files,
    _manifest,
    _mzml,
    _run,
    store,  # noqa: F401 -- pytest fixture
)
from topdown_agent.templates.loader import validate


@pytest.mark.parametrize("axis", [None, "samples"])
async def test_two_chains_only_read_their_selected_sample(tmp_path, store, monkeypatch, axis):
    rig = Rig(tmp_path, monkeypatch)
    files = _files(tmp_path, {"HeLa.rep1.raw": "experiment-a", "第二组.raw": "experiment-b"})
    samples = _manifest({"HeLa.rep1": files["HeLa.rep1.raw"], "第二组": files["第二组.raw"]})
    template = validate({
        "id": "isolated", "label": "isolated", "description": "two independent experiments",
        "steps": [
            {"step_id": sid, "tool": "msconvert", "map_over": axis,
             "inputs": {"spectra": {"from": "workflow.raw", "sample_keys": [key]}}}
            for sid, key in zip(("left", "right"), samples.keys)
        ],
        "edges": [],
    }, origin="user")
    ref = await _run(tmp_path, store, template, samples, list(samples.files.values()))
    assert ref.ok, [(s.step_id, s.status, s.error) for s in ref.steps]
    bound = {"left": set(), "right": set()}
    for step in ref.steps:
        node = await store.get_node(step.node_id)
        bound[step.step_id.split("[", 1)[0]].update(i.path for i in node.inputs)
    assert bound == {"left": {files["HeLa.rep1.raw"]}, "right": {files["第二组.raw"]}}, bound
    reads = [c["texts"] for c in rig.of("msconvert")]
    assert sorted(reads) == [[_mzml("experiment-a")], [_mzml("experiment-b")]], reads
    assert samples.keys == ("HeLa.rep1", "第二组")


async def test_same_selection_reuses_while_another_sample_keeps_its_own_inputs(tmp_path, store, monkeypatch):
    rig = Rig(tmp_path, monkeypatch)
    files = _files(tmp_path, {"a.raw": "a", "b.raw": "b"})
    samples = _manifest({"a": files["a.raw"], "b": files["b.raw"]})
    template = validate({"id": "reuse", "label": "reuse", "description": "reuse",
        "steps": [{"step_id": sid, "tool": "msconvert",
                   "inputs": {"spectra": {"from": "workflow.raw", "sample_keys": [key]}}}
                  for sid, key in (("first", "a"), ("same", "a"), ("other", "b"))], "edges": []})
    ref = await _run(tmp_path, store, template, samples, list(samples.files.values()))
    assert ref.ok, [(s.step_id, s.status, s.error) for s in ref.steps]
    assert len(rig.of("msconvert")) == 2
    for step in ref.steps:
        node = await store.get_node(step.node_id)
        expected = "b" if step.step_id.startswith("other") else "a"
        assert [i.path for i in node.inputs] == [files[f"{expected}.raw"]]
        assert step.reused == step.step_id.startswith("same")


@pytest.mark.parametrize("with_manifest", [False, True])
async def test_omitting_selection_preserves_the_whole_input_behavior(tmp_path, store, monkeypatch, with_manifest):
    rig = Rig(tmp_path, monkeypatch)
    files = _files(tmp_path, {"a.raw": "a", "b.raw": "b"})
    template = validate({"id": "old", "label": "old", "description": "old",
        "steps": [{"step_id": "convert", "tool": "msconvert",
                   "inputs": {"spectra": {"from": "workflow.raw"}}}], "edges": []})
    samples = _manifest({"a": files["a.raw"], "b": files["b.raw"]}) if with_manifest else None
    ref = await _run(tmp_path, store, template, samples, list(files.values()))
    assert ref.ok
    assert sorted(c["texts"] for c in rig.of("msconvert")) == [[_mzml("a")], [_mzml("b")]]


@pytest.mark.parametrize("sample_keys", [None, ["a"]])
async def test_automatic_parent_fanout_respects_explicit_raw_selection(tmp_path, store, monkeypatch, sample_keys):
    from topdown_agent.templates.semantic_preflight import preflight_template

    rig = Rig(tmp_path, monkeypatch)
    files = _files(tmp_path, {"a.mzML": "a", "b.mzML": "b"})
    samples = _manifest({"a": files["a.mzML"], "b": files["b.mzML"]})
    binding = {"from": "workflow.raw"}
    if sample_keys is not None:
        binding["sample_keys"] = sample_keys
    template = validate({"id": "parent-fanout", "label": "selection", "description": "selection",
        "steps": [{"step_id": "convert", "tool": "msconvert"},
                  {"step_id": "deconv", "tool": "topfd", "inputs": {"spectra": binding}}],
        "edges": [{"from": "convert", "to": "deconv"}]}, origin="user")
    report = preflight_template(template, raw_paths=list(samples.files.values()), has_samples=True, samples=samples)
    assert report.valid
    ref = await _run(tmp_path, store, template, samples, list(samples.files.values()))
    assert ref.ok, [(s.step_id, s.status, s.error) for s in ref.steps]
    expected = samples.keys if sample_keys is None else sample_keys
    assert len(rig.of("topfd")) == len(expected)
    assert [s.step_id for s in ref.steps if s.tool == "topfd"] == [f"deconv[{k}]" for k in expected]
    # The fan-out children run concurrently, so the order of the tool calls is not part of the contract.
    assert sorted(c["texts"] for c in rig.of("topfd")) == [[_mzml(k)] for k in sorted(expected)]


async def test_explicit_samples_axis_intersects_parent_selection(tmp_path, store, monkeypatch):
    rig = Rig(tmp_path, monkeypatch)
    files = _files(tmp_path, {"a.mzML": "a", "b.mzML": "b"})
    samples = _manifest({"a": files["a.mzML"], "b": files["b.mzML"]})
    template = validate({"id": "intersection", "label": "intersection", "description": "intersection",
        "steps": [{"step_id": "convert", "tool": "msconvert", "inputs": {
                      "spectra_mzml": {"from": "workflow.raw", "sample_keys": ["a"]}}},
                  {"step_id": "deconv", "tool": "topfd", "map_over": "samples", "inputs": {
                      "spectra": {"from": "workflow.raw", "sample_keys": ["a", "b"]}}}],
        "edges": [{"from": "convert", "to": "deconv"}]}, origin="user")
    ref = await _run(tmp_path, store, template, samples, list(samples.files.values()))
    assert ref.ok, [(s.step_id, s.status, s.error) for s in ref.steps]
    assert [s.step_id for s in ref.steps if s.tool == "topfd"] == ["deconv[a]"]
    assert [c["texts"] for c in rig.of("topfd")] == [[_mzml("a")]]


@pytest.mark.parametrize("sample_keys", [None, ["S000", "S001"]])
async def test_exclude_failed_selected_sample_continues_successful_subset(tmp_path, store, monkeypatch, sample_keys):
    import json
    from pathlib import Path

    from tests.runtime.test_p3a4_second_pass import _setup, _offer, _second, GROUP

    rig = Rig(tmp_path, monkeypatch)
    _, _, samples = _setup(tmp_path, 3, {"S001"})
    binding = {"from": "workflow.raw"}
    if sample_keys is not None:
        binding["sample_keys"] = sample_keys
    template = validate({"id": "selected-resume", "label": "resume", "description": "resume",
        "steps": [{"step_id": "convert", "tool": "msconvert", "map_over": "samples",
                   "inputs": {"spectra": binding}},
                  {"step_id": "search", "tool": "msfragger-closed"}],
        "edges": [{"from": "convert", "to": "search"}]}, origin="user")
    first = await _run(tmp_path, store, template, samples, list(samples.files.values()), job_group_id=GROUP)
    offer = _offer(first)
    assert offer is not None and "exclude_and_continue" in offer["options"]
    assert [f["sample_key"] for f in offer["failed"]] == ["S001"]
    assert not rig.of("msfragger-closed")
    completed = {s.step_id: s.node_id for s in first.steps if s.status == "COMPLETED"}
    assert set(completed) == ({"convert[S000]", "convert[S002]"} if sample_keys is None else {"convert[S000]"})
    converts_before = len(rig.of("msconvert"))

    second, _ = await _second(tmp_path, store, template, samples, "exclude_and_continue", ["S001"], offer)
    assert second.ok, [(s.step_id, s.status, s.error) for s in second.steps]
    assert _offer(second) is None
    assert len(rig.of("msconvert")) == converts_before
    final = json.loads((Path(second.output_dir) / ".run" / "run.json").read_text())
    assert {s["step_id"]: s["node_id"] for s in final["steps"] if s["step_id"] in completed} == completed
    assert [s["step_id"] for s in final["steps"] if s.get("excluded")] == ["convert[S001]"]
    search, = rig.of("msfragger-closed")
    expected = ["S000", "S002"] if sample_keys is None else ["S000"]
    assert sorted(n for n in search["inputs"] if n.endswith(".mzML")) == [f"{k}.mzML" for k in expected]
    assert samples.keys == ("S000", "S001", "S002")


record_store = _pairing.store


async def test_run_record_keeps_explicit_input_bindings_and_map_over(tmp_path, record_store, monkeypatch):
    Rig(tmp_path, monkeypatch)
    files = _files(tmp_path, {"a.raw": "a", "b.raw": "b"})
    samples = _manifest({"a": files["a.raw"], "b": files["b.raw"]})
    template = validate({"id": "record", "label": "record", "description": "record",
        "steps": [{"step_id": "convert", "tool": "msconvert", "map_over": "samples",
                   "inputs": {"spectra": {"from": "workflow.raw", "sample_keys": ["a", "b"]}}},
                  {"step_id": "plain", "tool": "msconvert"}], "edges": []}, origin="user")
    ref = await _run(tmp_path, record_store, template, samples, list(samples.files.values()))
    assert ref.ok, [(s.step_id, s.status, s.error) for s in ref.steps]
    metas = {s.step_id: (await record_store.get_node(s.node_id)).metadata for s in ref.steps}
    shards = [m for sid, m in metas.items() if sid.startswith("convert[")]
    assert len(shards) == 2
    for meta in shards:
        assert meta["input_bindings"] == {"spectra": {"from": "workflow.raw", "sample_keys": ["a", "b"]}}
        assert meta["map_over"] == "samples"
    assert all(m["input_bindings"] == {} and m["map_over"] is None
               for sid, m in metas.items() if sid.startswith("plain"))
