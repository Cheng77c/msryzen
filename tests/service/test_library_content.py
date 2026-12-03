"""Readable transition content keeps its contract regardless of the filename."""
import pytest

from tests import _trust_doubles
from topdown_agent.service.models import ToolBinaryConfig, ToolServiceConfig
from topdown_agent.service.service import ToolService
from topdown_agent.templates.loader import validate
from topdown_agent.templates.semantic_preflight import preflight_template


@pytest.mark.parametrize("suffix", [".tsv", ".tab", ".library", "", ".parquet"])
async def test_existing_transition_library_names_remain_usable(tmp_path, monkeypatch, suffix):
    _trust_doubles.confirm(monkeypatch, tmp_path / "trust", _trust_doubles.STAND_IN)
    raw = tmp_path / "input.mzML"
    raw.write_text("<mzML/>")
    library = tmp_path / ("transitions" + suffix)
    library.write_text(
        "ModifiedPeptide\tPrecursorCharge\tPrecursorMz\tTr_recalibrated\tProductMz\tLibraryIntensity\n"
        "PEPTIDEK\t2\t464.7347\t12.5\t276.1554\t1\n"
    )
    service = ToolService(ToolServiceConfig(binaries={"diann": ToolBinaryConfig(
        binary=_trust_doubles.STAND_IN)}), verify_binaries=False)
    result = await service.validate("diann", [str(raw)], {"library_path": str(library)})
    assert result.valid, [(error.code, error.message) for error in result.errors]
    template = validate({
        "id": "neutral-library", "label": "neutral-library", "description": "Transition input",
        "steps": [{"step_id": "search", "tool": "diann", "params": {"library_path": str(library)}}],
        "edges": [],
    }, origin="user")
    report = preflight_template(template)
    assert not [error for error in report.errors if error.code == "UNSUPPORTED_INPUT_FORMAT"]


@pytest.mark.parametrize("suffix", [".tsv", ".tab", ".library", "", ".speclib"])
async def test_uncertain_parquet_content_only_adds_a_hint(tmp_path, monkeypatch, suffix):
    _trust_doubles.confirm(monkeypatch, tmp_path / "trust", _trust_doubles.STAND_IN)
    raw = tmp_path / "input.mzML"
    raw.write_text("<mzML/>")
    library = tmp_path / ("transitions" + suffix)
    library.write_bytes(b"PAR1\x00\x00\x00\x00PAR1")
    service = ToolService(ToolServiceConfig(binaries={"diann": ToolBinaryConfig(
        binary=_trust_doubles.STAND_IN)}), verify_binaries=False)
    result = await service.validate("diann", [str(raw)], {"library_path": str(library)})
    assert result.valid, result.errors
    assert any("Parquet" in note and "not confirmed" in note for note in result.warnings)
