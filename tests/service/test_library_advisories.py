"""Format observations guide the agent without preventing an engine attempt."""
import builtins

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from tests import _trust_doubles
from topdown_agent.service.models import ToolBinaryConfig, ToolServiceConfig
from topdown_agent.service.service import ToolService
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.templates.loader import validate
from topdown_agent.templates.semantic_preflight import preflight_template


@pytest.mark.parametrize("kind", ["parquet", "markers", "report", "no_reader", "other_version"])
async def test_format_notes_require_evidence_for_conversion(tmp_path, monkeypatch, kind):
    raw = tmp_path / "input.mzML"; raw.write_text("<mzML/>")
    library = tmp_path / "transitions.speclib"
    pq.write_table(pa.table({"ModifiedPeptide": ["PEPTIDEK"], "ProductMz": [391.1823]}), library)
    if kind == "markers":
        library.write_bytes(b"PAR1not-parquetPAR1")
    if kind == "report":
        library.write_text("Protein\tPeptide\tIntensity\nP1\tPEPTIDEK\t1\n")
    if kind == "no_reader":
        original = builtins.__import__
        def without_reader(name, *args, **kwargs):
            if name == "pyarrow" or name.startswith("pyarrow."):
                raise ModuleNotFoundError("pyarrow")
            return original(name, *args, **kwargs)
        monkeypatch.setattr(builtins, "__import__", without_reader)
    version = "2.1.0" if kind == "other_version" else TOOL_SPECS["diann"].version
    _trust_doubles.confirm(monkeypatch, tmp_path / "trust", _trust_doubles.STAND_IN)
    service = ToolService(ToolServiceConfig(binaries={"diann": ToolBinaryConfig(
        binary=_trust_doubles.STAND_IN, version=version)}), verify_binaries=False)
    result = await service.validate("diann", [str(raw)], {"library_path": str(library)})
    assert result.valid, result.errors
    assert result.command_preview and result.warnings
    note = " ".join(result.warnings)
    assert version in note
    assert ("Convert" in note) is (kind == "parquet"), note
    if kind == "parquet":
        assert "metadata" in note and "convert_library" in note
    else:
        assert "not confirmed" in note or "not validated" in note
        assert "easypqp" not in note and "--gen-spec-lib" not in note, note


async def test_preflight_carries_format_notes_as_warnings(tmp_path):
    library = tmp_path / "transitions.parquet"
    pq.write_table(pa.table({"ModifiedPeptide": ["PEPTIDEK"], "ProductMz": [391.1823]}), library)
    template = validate({"id": "neutral-note", "label": "neutral-note", "description": "Transition input",
        "steps": [{"step_id": "search", "tool": "diann", "params": {"library_path": str(library)}}], "edges": []}, origin="user")
    report = preflight_template(template)
    assert not [error for error in report.errors if error.code == "UNSUPPORTED_INPUT_FORMAT"]
    notes = [warning for warning in report.warnings if warning.code == "INPUT_FORMAT_HINT"]
    assert len(notes) == 1 and "Convert" in notes[0].message


@pytest.mark.parametrize("version,advised", [
    ("1.8.2-beta8", True), ("1.8.2b8", True), ("1.8.2 beta 8", True), ("1.8.2_beta_8", True),
    ("1.8.1.8", True), ("2.1.0", False)])
def test_unsupported_engine_spellings_get_the_conversion_first_hint(tmp_path, version, advised):
    from topdown_agent.service.input_formats import validate_diann_library_format
    library = tmp_path / "transitions.parquet"
    pq.write_table(pa.table({"ModifiedPeptide": ["PEPTIDEK"], "ProductMz": [391.1823]}), library)
    note = validate_diann_library_format(library, version)
    assert ("Convert with" in note) is advised, note
