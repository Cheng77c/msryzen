"""Only a proven same-format conversion without non-default processing is reported."""
import pytest

from topdown_agent.templates.loader import validate
from topdown_agent.templates.semantic_preflight import preflight_template, redundant_conversion_steps


def _graph(params):
    return validate({"id": "conversion", "label": "conversion", "description": "test",
                     "steps": [{"step_id": "convert", "tool": "msconvert", "params": params}],
                     "edges": []}, origin="user")


def _warns(params, raw="/data/a.mzML"):
    return any(w.code == "REDUNDANT_CONVERSION" for w in
               preflight_template(_graph(params), raw_paths=[raw]).warnings)


def test_different_output_format_is_not_redundant():
    assert not _warns({"output_format": "mgf", "filters": []})
    assert not _warns({"output_format": "mzML", "filters": []}, "/data/a.mzXML")


def test_same_format_without_processing_is_reported():
    assert _warns({"output_format": "mzML", "filters": [], "chromatogram_filters": []})


@pytest.mark.parametrize(("params", "raw"), [
    ({}, "/data/a.mzML"),
    ({"output_format": "mzML"}, "/data/a.mzML"),
    ({"output_format": "mzML", "filters": ["peakPicking true 1-"]}, "/data/a.mzML"),
    ({"output_format": "mgf"}, "/data/a.mgf"),
])
def test_same_format_with_default_filtering_is_reported(params, raw):
    assert _warns(params, raw)


@pytest.mark.parametrize("extra", [
    {"precision": 64}, {"zlib": True}, {"dda_processing": False},
])
def test_explicit_default_processing_is_reported(extra):
    assert _warns({"output_format": "mzML", "filters": [], **extra})


def test_non_default_filtering_prevents_redundancy_claim():
    assert not _warns({"output_format": "mzML", "filters": ["threshold count 100 most-intense"]})
    assert not _warns({"output_format": "mzML", "filters": [
        "peakPicking true 1-", "threshold count 100 most-intense"]})
    assert not _warns({"output_format": "mzML", "filters": [], "chromatogram_filters": ["threshold 2"]})
    assert not _warns({"output_format": "mzML", "filters": [], "dda_processing": True})
    assert not _warns({"output_format": "mzML", "filters": [], "precision": 32})


def test_unknown_format_or_external_configuration_is_not_called_redundant():
    assert not _warns({"output_format": "unknown", "filters": []})
    assert not _warns({"output_format": "mzML", "filters": [], "config_file": "settings.txt"})
    assert not redundant_conversion_steps(_graph({"filters": []}), [])


def test_invalid_output_format_spelling_is_not_called_redundant():
    assert not _warns({"output_format": "MZML", "filters": []})


def test_conversion_with_upstream_input_of_unknown_format_is_not_claimed():
    graph = validate({"id": "conversion-chain", "label": "conversion", "description": "test",
        "steps": [{"step_id": "upstream", "tool": "diaumpire"},
                  {"step_id": "convert", "tool": "msconvert",
                   "params": {"output_format": "mzML", "filters": []}}],
        "edges": [{"from": "upstream", "to": "convert"}]}, origin="user")
    assert not redundant_conversion_steps(graph, ["/data/a.mzML"])
