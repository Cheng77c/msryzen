"""Format support follows the adapter's version contract, with lossless export."""
import csv
import importlib
import json

import pytest

from tests import _trust_doubles
from topdown_agent.service import tool_catalog
from topdown_agent.service.models import ToolBinaryConfig, ToolServiceConfig
from topdown_agent.service.service import ToolService
from topdown_agent.service.specs import TOOL_SPECS


@pytest.fixture
def library(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    data = {
        "Modified.Sequence": ["AC(UniMod:4)DEK", "PEPTIDEK"],
        "Precursor.Charge": [2, 3], "Precursor.Mz": [412.25, 500.125],
        "RT": [12.5, 28.0], "Fragment.Mz": [201.125, 301.25],
        "Relative.Intensity": [0.25, 1.0], "Decoy": [0, 1],
        "Fragment.Type": ["y", "b"], "Fragment.Charge": [1, 2],
        "Fragment.Series.Number": [2, 3], "Fragment.Loss.Type": ["noloss", "H2O"],
        "Protein.Ids": ["SYN_A", "SYN_B"], "Annotation": ["first", "second"],
    }
    path = tmp_path / "input.parquet"
    pq.write_table(pa.table(data).replace_schema_metadata({b"rt_unit": b"minutes"}), path)
    return path, data


@pytest.mark.parametrize("version", ["1.8.2-beta8", "2.1.0"])
async def test_native_library_hint_before_launch(tmp_path, library, monkeypatch, version):
    _trust_doubles.confirm(monkeypatch, tmp_path / "trust", _trust_doubles.STAND_IN)
    raw = tmp_path / "input.mzML"
    raw.write_text("<mzML/>")
    service = ToolService(ToolServiceConfig(binaries={"diann": ToolBinaryConfig(
        binary=_trust_doubles.STAND_IN, version=version)}), verify_binaries=False)
    result = await service.validate("diann", [str(raw)], {"library_path": str(library[0])})
    reasons = " ".join(result.warnings)
    assert result.valid, result.errors
    assert "Parquet" in reasons and version in reasons
    assert ("convert_library" in reasons) is (version == TOOL_SPECS["diann"].version)


def test_catalogue_distinguishes_program_availability_and_input_support():
    row = tool_catalog.describe(TOOL_SPECS["diann"], lambda _: (_trust_doubles.STAND_IN, None))
    assert "input_compatibility" in row, "availability must carry the format/version contract"
    caps = row["input_compatibility"]
    assert caps["adapter_version"] == TOOL_SPECS["diann"].version
    assert ".parquet" not in caps["library"]["supported_extensions"]
    assert ".tsv" in caps["library"]["supported_extensions"]
    assert caps["library"]["conversion"]


async def test_additional_library_argument_obeys_the_same_format_contract(tmp_path, library, monkeypatch):
    _trust_doubles.confirm(monkeypatch, tmp_path / "trust", _trust_doubles.STAND_IN)
    raw = tmp_path / "input.mzML"
    raw.write_text("<mzML/>")
    text = tmp_path / "library.tsv"
    text.write_text("ModifiedPeptide\tPrecursorMz\tProductMz\tLibraryIntensity\n")
    service = ToolService(ToolServiceConfig(binaries={"diann": ToolBinaryConfig(
        binary=_trust_doubles.STAND_IN)}), verify_binaries=False)
    result = await service.validate("diann", [str(raw)], {
        "library_path": str(text), "extra_cmdline": f'--lib "{library[0]}"'})
    assert result.valid, result.errors
    assert any("Parquet" in note for note in result.warnings)


def _converter():
    return importlib.import_module("topdown_agent.service.library_conversion")


def test_conversion_preserves_every_transition_column_and_source_row(library, tmp_path):
    source, data = library
    output = tmp_path / "converted.tsv"
    before = source.read_bytes()
    mod = _converter()
    receipt = mod.convert_library(source, output, rt_unit="minutes")
    assert source.read_bytes() == before
    assert receipt["source_rows"] == receipt["output_rows"] == 2
    assert receipt["source_precursors"] == receipt["output_precursors"] == 2
    assert receipt["decoy_rows"] == 1
    assert receipt["row_mapping"] == "output data row N = source row N (1-based)"
    assert receipt["source_rt_unit"] == receipt["output_rt_unit"] == "minutes"
    assert len(receipt["column_mapping"]) == len(data)
    with output.open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    assert rows[0]["ModifiedPeptide"] == data["Modified.Sequence"][0]
    assert rows[1]["Decoy"] == "1" and rows[1]["FragmentCharge"] == "2"
    assert rows[0]["Tr_recalibrated"] == "12.5"
    assert rows[1]["Annotation"] == "second"
    assert mod.verify_conversion(source, output)["verified"] is True


@pytest.mark.parametrize("change", ["drop_column", "rt_unit", "value", "drop_row"])
def test_conversion_verifier_rejects_changed_output_or_units(library, tmp_path, change):
    source, _ = library
    output = tmp_path / "converted.tsv"
    mod = _converter()
    mod.convert_library(source, output, rt_unit="minutes")
    receipt_path = output.with_suffix(".tsv.source.json")
    if change == "rt_unit":
        receipt = json.loads(receipt_path.read_text())
        receipt["output_rt_unit"] = "seconds"
        receipt_path.write_text(json.dumps(receipt))
    else:
        lines = output.read_text().splitlines()
        if change == "drop_column":
            lines = ["\t".join(line.split("\t")[:-1]) for line in lines]
        elif change == "drop_row":
            lines.pop()
        else:
            lines[1] = lines[1].replace("12.5", "750.0")
        output.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError):
        mod.verify_conversion(source, output)


@pytest.mark.parametrize("problem", ["nested", "missing", "unit", "existing", "flags"])
def test_conversion_refuses_uninterpretable_tables_and_existing_outputs(library, tmp_path, problem):
    import pyarrow as pa
    import pyarrow.parquet as pq
    source, data = library
    output = tmp_path / "converted.tsv"
    if problem == "nested":
        data["Fragments"] = [[1, 2], [3, 4]]
    elif problem == "missing":
        del data["Fragment.Mz"]
    elif problem == "flags":
        data["Flags"] = [1, 0]
    elif problem == "existing":
        output.write_text("keep")
    pq.write_table(pa.table(data).replace_schema_metadata({b"rt_unit": b"minutes"}), source)
    before = source.read_bytes()
    with pytest.raises((ValueError, FileExistsError)):
        _converter().convert_library(source, output, rt_unit="seconds" if problem == "unit" else "minutes")
    assert source.read_bytes() == before
    assert not output.exists() or output.read_text() == "keep"
