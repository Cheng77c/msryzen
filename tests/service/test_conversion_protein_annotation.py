"""Protein annotation survives library conversion under the names the engine reads.

The engine's text-library reader ignores protein columns it does not know by name, so a
library whose protein columns pass through under the producer's spelling loads with 0
protein groups.  Conversion therefore writes them under the engine's names, says so in
the receipt, and the engine-read check reports a zero protein-group count when the
source had protein columns.
"""
import json
import os
import shutil
import subprocess

import pytest

from topdown_agent.service import library_conversion as conversion

DIANN = "/opt/fragpipe-tools/diann/diann-1.8.1.8"
LOADED = ("[0:00] Spectral library loaded: {iso} protein isoforms, {groups} protein groups and "
          "502 precursors in 160 elution groups.")


def write_source(tmp_path, protein=True, name="lib.parquet"):
    import pyarrow as pa
    import pyarrow.parquet as pq
    rows = {"Modified.Sequence": ["PEPTIDEK"] * 3 + ["AGGEGGK"] * 2,
            "Precursor.Charge": [2] * 5, "Precursor.Mz": [450.2] * 3 + [310.1] * 2,
            "RT": [-12.5, -12.5, -12.5, 30.0, 30.0], "Product.Mz": [200.1, 300.2, 400.3, 150.5, 250.6],
            "Relative.Intensity": [1.0, 0.5, 0.2, 1.0, 0.4], "Decoy": [0] * 5}
    if protein:
        rows.update({"Protein.Ids": ["P11111"] * 3 + ["Q22222"] * 2,
                     "Protein.Group": ["P11111"] * 3 + ["Q22222"] * 2,
                     "Protein.Names": ["AAA_HUMAN"] * 3 + ["BBB_HUMAN"] * 2,
                     "Genes": ["AAA"] * 3 + ["BBB"] * 2})
    source = tmp_path / name
    pq.write_table(pa.table(rows), source)
    return source


def convert(tmp_path, source, name="out.tsv"):
    output = tmp_path / name
    receipt = conversion.convert_library(source, output, rt_unit="irt", rt_basis="negative values seen")
    return output, receipt


def test_protein_columns_are_written_under_engine_names(tmp_path):
    output, receipt = convert(tmp_path, write_source(tmp_path))
    header = output.read_text().splitlines()[0].split("\t")
    assert {"UniprotID", "ProteinName", "Genes"} <= set(header)
    assert "Protein.Ids" not in header and "Protein.Names" not in header
    # The second spelling of the same field is kept, not merged or dropped.
    assert "Protein.Group" in header
    row = dict(zip(header, output.read_text().splitlines()[1].split("\t")))
    assert row["UniprotID"] == "P11111" and row["ProteinName"] == "AAA_HUMAN" and row["Genes"] == "AAA"
    assert receipt["protein_annotation"]["present"] is True
    assert conversion.verify_conversion(tmp_path / "lib.parquet", output)["verified"]


def test_alias_spellings_map_to_one_family(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    table = pq.read_table(write_source(tmp_path, protein=False))
    table = table.append_column("ProteinGroup", pa.array(["P1"] * 5)).append_column("GeneName", pa.array(["G"] * 5))
    source = tmp_path / "alias.parquet"
    pq.write_table(table, source)
    output, _ = convert(tmp_path, source)
    header = output.read_text().splitlines()[0].split("\t")
    assert "UniprotID" in header and "Genes" in header and "ProteinGroup" not in header


def test_library_without_protein_columns_says_so(tmp_path):
    _, receipt = convert(tmp_path, write_source(tmp_path, protein=False))
    note = receipt["protein_annotation"]
    assert note["present"] is False
    assert "库中无蛋白注释，蛋白层结果将为空" in note["note"]


def test_engine_log_parse():
    parsed = conversion.parse_engine_read_log("noise\n" + LOADED.format(iso=99, groups=100))
    assert parsed == {"precursors": 502, "protein_isoforms": 99, "protein_groups": 100}
    assert conversion.parse_engine_read_log("nothing here") is None


def test_zero_protein_groups_with_protein_columns_warns(tmp_path):
    output, _ = convert(tmp_path, write_source(tmp_path))
    result = conversion.check_engine_read(output, LOADED.format(iso=0, groups=0))
    assert result["protein_groups"] == 0
    assert any("0 protein groups" in w for w in result["warnings"]), result
    ok = conversion.check_engine_read(output, LOADED.format(iso=2, groups=2))
    assert ok["warnings"] == [] and ok["protein_groups"] == 2


def test_zero_protein_groups_without_protein_columns_is_expected(tmp_path):
    output, _ = convert(tmp_path, write_source(tmp_path, protein=False))
    result = conversion.check_engine_read(output, LOADED.format(iso=0, groups=0))
    assert result["warnings"] == []


@pytest.mark.skipif(not os.access(DIANN, os.X_OK), reason="DIA-NN is not installed")
def test_engine_reads_protein_groups_from_converted_library(tmp_path):
    """Real engine, ~1 s: the library is read at start-up, before the (absent) spectra file."""
    output, _ = convert(tmp_path, write_source(tmp_path))
    env = {**os.environ, "LD_LIBRARY_PATH": os.path.dirname(DIANN)}
    log = subprocess.run([DIANN, "--lib", str(output), "--f", str(tmp_path / "none.mzML"), "--threads", "1",
                          "--out", str(tmp_path / "r.tsv"), "--out-lib", str(tmp_path / "ol")],
                         capture_output=True, text=True, timeout=120, env=env, cwd=tmp_path).stdout
    parsed = conversion.parse_engine_read_log(log)
    assert parsed and parsed["protein_groups"] > 0, log[:800]
    assert conversion.check_engine_read(output, log)["warnings"] == []


def test_write_time_summary_replaces_the_source_reread(tmp_path, monkeypatch):
    """Converting parses the source once; the written file is checked by the running summary."""
    source = write_source(tmp_path)
    opened = []
    real = conversion._reader
    monkeypatch.setattr(conversion, "_reader", lambda *a, **k: opened.append(1) or real(*a, **k))
    output, receipt = convert(tmp_path, source)
    assert len(opened) == 1, "the converter parsed the source again for its own verification"
    assert conversion.verify_conversion(source, output)["verified"]   # standalone verify still re-derives everything


def test_write_time_summary_catches_a_damaged_file(tmp_path, monkeypatch):
    source = write_source(tmp_path)
    real = conversion._hash

    def damaged(path, cancel=None):
        if path.name == "transitions.part":
            with path.open("r+b") as handle:   # a write that did not reach the disk intact
                handle.seek(-3, 2)
                handle.write(b"9")
        return real(path, cancel)
    monkeypatch.setattr(conversion, "_hash", damaged)
    with pytest.raises(ValueError):
        convert(tmp_path, source)
