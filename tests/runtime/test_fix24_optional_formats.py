"""Format-specific optional bindings are resolved independently for each sample."""
from pathlib import Path

import pytest

from tests.runtime.test_samples_pairing import (
    Rig,
    _files,
    _manifest,
    _mzml,
    _run,
    store,  # noqa: F401 -- pytest fixture
)
from topdown_agent.templates.loader import validate
from topdown_agent.templates.semantic_preflight import preflight_template


def _template(bindings):
    return validate({"id": "format-selection", "label": "formats", "description": "formats",
        "steps": [{"step_id": "convert", "tool": "msconvert", "map_over": "samples",
                   "inputs": bindings}], "edges": []})


async def test_optional_formats_only_bind_the_current_sample(tmp_path, store, monkeypatch):
    rig = Rig(tmp_path, monkeypatch)
    files = _files(tmp_path, {"a.mzML": "a", "b.raw": "b"})
    samples = _manifest({"a": files["a.mzML"], "b": files["b.raw"]})
    template = _template({"spectra_mzml": {"from": "workflow.raw", "sample_keys": ["a"]},
                          "spectra": {"from": "workflow.raw", "sample_keys": ["b"]}})
    report = preflight_template(template, raw_paths=list(files.values()), has_samples=True, samples=samples)
    assert report.valid, report.errors
    result = await _run(tmp_path, store, template, samples, list(files.values()))
    assert result.ok, [(s.step_id, s.error) for s in result.steps]
    assert sorted(c["texts"] for c in rig.of("msconvert")) == [[_mzml("a")], [_mzml("b")]]


@pytest.mark.parametrize("map_over", [None, "samples"])
async def test_mixed_mzml_and_directory_inputs_keep_all_three_samples(
        tmp_path, store, monkeypatch, map_over):
    class MixedRig(Rig):
        def _convert(self, inputs, out):
            return [("write", f"{Path(p).stem}.mzXML", "<mzXML></mzXML>")
                    for p in inputs]

    rig = MixedRig(tmp_path, monkeypatch)
    files = _files(tmp_path, {"first.mzML": "first", "second.mzML": "second"})
    directory = tmp_path / "data" / "third.d"
    directory.mkdir()
    (directory / "analysis.tdf").write_text("directory sample")
    samples = _manifest({"first": files["first.mzML"], "second": files["second.mzML"],
                         "third": str(directory)})
    template = validate({"id": "mixed-formats", "label": "formats", "description": "formats",
        "steps": [{"step_id": "convert", "tool": "msconvert", "map_over": map_over,
                   "params": {"output_format": "mzXML"}, "inputs": {
                       "spectra_mzml": {"from": "workflow.raw", "sample_keys": ["first", "second"]},
                       "spectra_bruker_d": {"from": "workflow.raw", "sample_keys": ["third"]}}}],
        "edges": []})
    report = preflight_template(template, raw_paths=list(samples.files.values()),
                                has_samples=True, samples=samples)
    assert report.valid, report.errors
    result = await _run(tmp_path, store, template, samples, list(samples.files.values()))
    assert result.ok, [(s.step_id, s.error) for s in result.steps]
    assert sorted(c["inputs"] for c in rig.of("msconvert")) == [
        ["first.mzML"], ["second.mzML"], ["third.d"]]
    assert {s.step_id for s in result.steps} == {f"convert[{k}]" for k in samples.keys}


def test_automatic_sample_fanout_reports_an_unmatched_format_before_submission(tmp_path):
    files = _files(tmp_path, {"a.mzML": "a", "b.raw": "b"})
    samples = _manifest({"a": files["a.mzML"], "b": files["b.raw"]})
    template = validate({"id": "unsupported-format", "label": "formats", "description": "formats",
        "steps": [{"step_id": "deconv", "tool": "topfd"}], "edges": []})
    report = preflight_template(template, raw_paths=list(files.values()),
                                has_samples=True, samples=samples)
    assert not report.valid
    error = next(e for e in report.errors if e.code == "MISSING_INPUT")
    assert error.field == "steps.deconv.inputs.spectra"
    assert "sample b" in error.message and "raw" in error.message
    assert "sample_keys" in error.message and "split" in error.message


@pytest.mark.parametrize("selection", [["unknown"], ["b"]])
def test_other_samples_do_not_hide_invalid_optional_selections(tmp_path, selection):
    from topdown_agent.service.binding import SampleSelectionError, resolve
    from topdown_agent.service.specs import TOOL_SPECS

    files = _files(tmp_path, {"a.mzML": "a", "b.raw": "b"})
    samples = _manifest({"a": files["a.mzML"], "b": files["b.raw"]})
    template = _template({"spectra_mzml": {"from": "workflow.raw", "sample_keys": selection}})
    report = preflight_template(template, raw_paths=list(files.values()),
                                has_samples=True, samples=samples)
    assert not report.valid
    assert any(e.code == "INVALID_SAMPLE_SELECTION" for e in report.errors)
    with pytest.raises(SampleSelectionError):
        resolve(template, template.steps[0], {}, {"raw": [files["a.mzML"]]},
                TOOL_SPECS, samples=samples, sample_key="a")


def test_empty_optional_binding_is_refused_before_submission_with_split_hint(tmp_path):
    from topdown_agent.service.binding import SampleSelectionError, resolve
    from topdown_agent.service.specs import TOOL_SPECS

    files = _files(tmp_path, {"a.mzML": "a"})
    samples = _manifest({"a": files["a.mzML"]})
    template = validate({"id": "empty-format", "label": "formats", "description": "formats",
        "steps": [{"step_id": "upstream", "tool": "flashdeconv"},
                  {"step_id": "convert", "tool": "msconvert", "map_over": "samples",
                   "inputs": {"spectra_bruker_d": {"from": "upstream.d"}}}],
        "edges": [{"from": "upstream", "to": "convert"}]})
    report = preflight_template(template, raw_paths=list(files.values()), has_samples=True, samples=samples)
    assert not report.valid
    error = next(e for e in report.errors if e.code == "EMPTY_INPUT_BINDING")
    assert "convert.spectra_bruker_d" in error.message
    assert "bruker_d" in error.message and "split" in error.message
    with pytest.raises(SampleSelectionError, match="EMPTY_INPUT_BINDING"):
        resolve(template, template.steps[1], {}, {"raw": [], "fasta": [], "annotation": []},
                TOOL_SPECS, samples=samples)
