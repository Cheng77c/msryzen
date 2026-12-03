"""Transition fields must retain their numeric meaning in the engine TSV."""
import csv
import hashlib
import json

import pytest

from topdown_agent.service.library_conversion import ALIASES, convert_library, verify_conversion


def _source(tmp_path, field, value):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    row = {
        "Modified.Sequence": "PEPTIDEK", "Precursor.Charge": 2,
        "Precursor.Mz": 464.7347, "RT": 12.5, "Fragment.Mz": 391.1823,
        "Relative.Intensity": 1.0, "Fragment.Type": "y", "Fragment.Charge": 1,
        "Fragment.Series.Number": 3, "Decoy": 0,
    }
    row[field] = value
    source = tmp_path / "neutral.parquet"
    table = pa.table({key: [item] for key, item in row.items()})
    pq.write_table(table.replace_schema_metadata({b"rt_unit": b"minutes"}), source)
    return source, row


@pytest.mark.parametrize("charge", [1, 1.5])
def test_fragment_charge_is_a_positive_integer(tmp_path, charge):
    source, _ = _source(tmp_path, "Fragment.Charge", charge)
    output = tmp_path / "neutral.tsv"
    if charge == 1:
        convert_library(source, output, rt_unit="minutes")
        assert verify_conversion(source, output)["verified"]
    else:
        with pytest.raises(ValueError, match="(?i)(fragment|charge)"):
            convert_library(source, output, rt_unit="minutes")
        assert not output.exists()
        assert not output.with_suffix(".tsv.source.json").exists()


@pytest.mark.parametrize("field,value", [
    ("Fragment.Charge", 0), ("Fragment.Charge", -1),
    ("Fragment.Charge", True), ("Fragment.Charge", "1.5"),
    ("Fragment.Series.Number", 1.5), ("Fragment.Series.Number", 0),
    ("Precursor.Charge", True), ("Precursor.Charge", "2e1"),
    ("Fragment.Mz", True), ("Relative.Intensity", "1e0"),
])
def test_invalid_numeric_fields_are_reported_without_publishing(tmp_path, field, value):
    source, _ = _source(tmp_path, field, value)
    output = tmp_path / "neutral.tsv"
    before = source.read_bytes()
    with pytest.raises(ValueError, match=ALIASES[field]):
        convert_library(source, output, rt_unit="minutes")
    assert source.read_bytes() == before
    assert not output.exists()
    assert not output.with_suffix(".tsv.source.json").exists()


def test_verifier_refuses_an_existing_fractional_charge_even_with_matching_receipt(tmp_path):
    source, row = _source(tmp_path, "Fragment.Charge", 1.5)
    output = tmp_path / "neutral.tsv"
    columns = {key: ALIASES.get(key, key) for key in row}
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(columns.values()), delimiter="\t")
        writer.writeheader()
        writer.writerow({columns[key]: value for key, value in row.items()})
    receipt = {
        "source": str(source), "output": str(output),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "output_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "source_rt_unit": "minutes", "output_rt_unit": "minutes",
        "column_mapping": columns, "source_rows": 1, "output_rows": 1,
        "source_precursors": 1, "output_precursors": 1, "decoy_rows": 0,
    }
    output.with_suffix(".tsv.source.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="FragmentCharge"):
        verify_conversion(source, output)
