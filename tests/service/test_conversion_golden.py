"""Byte-for-byte golden output of the conversion for boundary-heavy synthetic libraries.

The digests were taken from the converter before its batching and float-text changes;
any change to the produced TSV, however small, changes them.
"""
import hashlib
import random

import pytest

from topdown_agent.service import library_conversion as conversion

ROWS = 6000

#: sha256 of the converted TSV, from the converter as of 5c88c876.
GOLDEN = {"float64": "872755787aa5ca46dfe2038ba2d55d848e73d81c01cd52345731030d2b9937c5", "float32": "46af273cbafdff61bb9c69066bcb2704ff96d5533ca5facbc34f53227accf623"}


def edge_values(seed=7):
    rng = random.Random(seed)
    specials = [0.0, -0.0, 1e-4, 9.999e-5, 1e-5, 5e-324, 1.0, 0.5, 123456789.5, 9999999999.0,
                9999999999.5, 1e10, 1.5e10, 1e15, 1e16, 1e22, 1.7976931348623157e308, 0.1, 1 / 3]
    peptides = ["PEPTIDEK", 'AC(UniMod:4)"Q"K', "A\\B(UniMod:35)K", "ÄÖÜPEPTIDEK", "SEQé中K", " K", "PEP TIDEK"]
    out = {k: [] for k in ("pep", "charge", "pmz", "rt", "fmz", "inten", "decoy", "ftype", "im", "name")}
    for i in range(ROWS):
        out["pep"].append(rng.choice(peptides) + str(i % 97))
        out["charge"].append(rng.choice([1, 2, 3, 4, 5]))
        out["pmz"].append(rng.choice(specials[2:]) if i % 5 == 0 else rng.uniform(300, 1500))
        out["rt"].append(rng.choice(specials) if i % 3 == 0 else rng.uniform(-80, 200))
        out["fmz"].append(rng.choice(specials[2:]) if i % 7 == 0 else rng.uniform(100, 2000))
        out["inten"].append(rng.choice([v for v in specials if v >= 0] + [-0.0]) if i % 4 == 0 else rng.random())
        out["decoy"].append(rng.choice(["0", "1", "true", "False", "TRUE", "false"]))
        out["ftype"].append(rng.choice(["b", "y"]))
        out["im"].append(rng.choice(specials) if i % 6 == 0 else rng.uniform(0, 2))
        out["name"].append(rng.choice(["", "P12345", "tab-free name", "x" * 300]))
    return out


def write_source(tmp_path, kind):
    import pyarrow as pa
    import pyarrow.parquet as pq
    v = edge_values()
    float_type = pa.float32() if kind == "float32" else pa.float64()
    def floats(name, positive=False):
        values = v[name]
        if kind == "float32":   # keep every value finite and, where required, positive in 32 bits
            values = [min(max(x, 1e-30 if positive else -1e30), 1e30) for x in values]
        return pa.array(values, type=float_type)
    charge = pa.array([float(c) for c in v["charge"]]) if kind == "float64" else pa.array(v["charge"], type=pa.int32())
    table = pa.table({
        "Modified.Sequence": v["pep"], "Precursor.Charge": charge,
        "Precursor.Mz": floats("pmz", True) if kind == "float32" else pa.array(v["pmz"]),
        "RT": floats("rt"), "Product.Mz": floats("fmz", True), "Relative.Intensity": floats("inten"),
        "Decoy": v["decoy"], "Fragment.Type": v["ftype"], "Ion.Mobility": floats("im"),
        "ProteinName": v["name"]})
    source = tmp_path / f"edges-{kind}.parquet"
    pq.write_table(table, source, row_group_size=2500)
    return source


@pytest.mark.parametrize("kind", ["float64", "float32"])
def test_converted_tsv_matches_the_golden_digest(tmp_path, kind):
    source = write_source(tmp_path, kind)
    output = tmp_path / "converted.tsv"
    receipt = conversion.convert_library(source, output, rt_unit="irt", rt_basis="producer notes")
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    assert receipt["output_rows"] == ROWS
    assert digest == GOLDEN[kind]


def test_golden_digest_covers_the_batch_split(tmp_path, monkeypatch):
    """The same bytes come out when the decode batches are forced to be tiny."""
    monkeypatch.setattr(conversion, "_DECODE_BATCH_BYTES", 40 * 1024, raising=False)
    source = write_source(tmp_path, "float64")
    output = tmp_path / "converted.tsv"
    conversion.convert_library(source, output, rt_unit="irt", rt_basis="producer notes")
    assert hashlib.sha256(output.read_bytes()).hexdigest() == GOLDEN["float64"]


def test_float_text_is_repr_for_every_boundary_value():
    import pyarrow as pa
    values = edge_values()["rt"] + edge_values()["pmz"] + [0.0, -0.0, 1e-4, 9.9e-5, 1e10, 9999999999.999, -1e-4, -1e10]
    assert conversion._float_text(pa.array(values)).to_pylist() == [repr(x) for x in values]


def test_string_width_matches_a_plain_reference():
    import struct
    from topdown_agent.service.conversion_io import BoundedReadError, _string_width
    rng = random.Random(3)
    values = [bytes(rng.randrange(256) for _ in range(rng.choice([0, 1, 5, 300]))) for _ in range(500)]
    payload = b"".join(struct.pack("<i", len(v)) + v for v in values)
    assert _string_width(payload, expected=len(values)) == max(map(len, values))
    assert _string_width(b"") == 0
    for broken in (payload[:-1], payload + b"\x01\x00", struct.pack("<i", -1) + b"abc"):
        with pytest.raises(BoundedReadError):
            _string_width(broken)
    with pytest.raises(BoundedReadError):
        _string_width(payload, expected=len(values) + 1)
