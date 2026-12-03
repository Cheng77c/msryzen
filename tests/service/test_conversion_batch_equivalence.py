"""The batch transition path must render exactly what the per-row reference rendered.

Bytes, precursor keys, decoy counts and the first reported error (type, text and row)
are compared against tests/service/conversion_reference.py for generated record batches
covering every supported column type, alias, unit and fault position.
"""
import json
import math
import random

import pyarrow as pa
import pytest

from tests.service.conversion_reference import reference_render, reference_value
from topdown_agent.service import library_conversion as conversion

ALIASES = conversion._NORMAL_ALIASES
NUMERIC = {"PrecursorCharge", "FragmentCharge", "FragmentSeriesNumber", "PrecursorMz", "ProductMz",
           "Tr_recalibrated", "LibraryIntensity", "IonMobility"}
FIELDS = ["ModifiedPeptide", "PrecursorCharge", "PrecursorMz", "Tr_recalibrated", "ProductMz",
          "LibraryIntensity", "Decoy", "FragmentType", "FragmentCharge", "FragmentSeriesNumber",
          "IonMobility", "Flags", "Annotation", "ProteinName"]
TEXTS = ["PEPTIDEK", "AC(UniMod:4)DEK", "", " ", "　\x1c", "a\tb", "a\x00b", "a\rb", "a\nb", "é",
         'a"b', "a\\b", "\x7f", "a\x01", "true", "FALSE", "falſe", "0", "1", "2", "b", "y", "a",
         "\U0001f600", "1.5", "2e1", "noloss", None]
FLOATS = [412.25, 1.0, 2.0, 0.0, -0.0, -1.5, 0.5, 1e-4, 9.9e-5, 1e-5, 1e-7, 5e-324, 1e10, 1.5e10,
          9999999999.5, 1e15, 1e16, 1e22, 123456789.125, 0.1, 1 / 3, 2.5, 3.0, 9.3e18, 2.0 ** 63,
          2.0 ** 63 - 1024, 1e300, float("nan"), float("inf"), float("-inf"), 1.7976931348623157e308, None]
INTEGERS = [0, 1, 2, 3, -1, 7, 2 ** 40, -(2 ** 40), None]
BOOLEANS = [True, False, None]


def _render(batch, columns, unit, start):
    result = conversion._transitions(batch, columns, unit, start)
    blob = bytes(result.blob())
    return blob + (b"\n" if blob else b""), result.keys.to_pylist(), result.decoys, result.error


def _compare(batch, columns, unit="minutes", start=0):
    expected = reference_render(batch, columns, unit=unit, start=start)
    actual = _render(batch, columns, unit, start)
    assert actual[0] == expected[0], (batch.to_pylist(), columns)
    assert actual[1] == expected[1]
    assert actual[2] == expected[2]
    if expected[3] is None:
        assert actual[3] is None, str(actual[3])
    else:
        assert type(actual[3]) is type(expected[3]) and str(actual[3]) == str(expected[3])
    return expected[3]


def _array(kind, values):
    if kind == "float16":
        import numpy as np
        return pa.array(np.array([float("nan") if v is None else v for v in values], dtype=np.float16),
                        mask=np.array([v is None for v in values]))
    return pa.array(values, type={"string": pa.string(), "large_string": pa.large_string(),
                                  "int64": pa.int64(), "int32": pa.int32(), "uint8": pa.uint8(),
                                  "float64": pa.float64(), "float32": pa.float32(), "bool": pa.bool_()}[kind])


VALID_TEXTS = {"Decoy": ["true", "False", "TRUE", "0", "1"], "Flags": ["0"], "FragmentType": ["b", "y"]}
VALID_INTEGERS = {"Decoy": [0, 1], "Flags": [0]}


def _values(field, kind, rng, rows, faulty):
    if kind in ("string", "large_string"):
        pool = TEXTS if faulty else VALID_TEXTS.get(field, ["PEPTIDEK", "AC(UniMod:4)DEK", "noloss", "é"])
    elif kind in ("float64", "float32", "float16"):
        pool = FLOATS if faulty else [412.25, 1.0, 2.0, 0.5, 3.0, 1e-4, 1 / 3, 0.1, 1234.5678]
        if field in conversion._INTEGERS and not faulty:
            pool = [1.0, 2.0, 3.0, 7.0]
        if kind == "float16":
            pool = [v for v in pool if v is None or not math.isfinite(v) or abs(v) < 60000]
        if kind == "float32":
            pool = [v if v is None or not (abs(v) > 1e38 or (v != 0 and abs(v) < 1e-37)) else 1.0 for v in pool]
    elif kind in ("int64", "int32", "uint8"):
        pool = INTEGERS if faulty else VALID_INTEGERS.get(field, [1, 2, 3, 7])
        if kind == "uint8":
            pool = [v for v in pool if v is None or 0 <= v < 256]
        if kind == "int32":
            pool = [v for v in pool if v is None or abs(v) < 2 ** 31]
    else:
        pool = BOOLEANS if faulty else ([False] if field == "Flags" else [True, False])
    return [rng.choice(pool) for _ in range(rows)]


def _random_batch(rng):
    rows = rng.randint(1, 40)
    names = sorted(conversion.REQUIRED) + [f for f in FIELDS if f not in conversion.REQUIRED and rng.random() < 0.5]
    rng.shuffle(names)
    spelled = {}
    for name in names:
        options = [name, *conversion.COLUMN_ALIASES.get(name, ())]
        spelled[rng.choice(options) if rng.random() < 0.7 else name] = name
    faulty_columns = set(rng.sample(names, rng.randint(1, 3))) if rng.random() < 0.5 else set()
    arrays, columns = {}, {}
    for spelling, field in spelled.items():
        faulty = field in faulty_columns
        if field in NUMERIC:
            kind = rng.choice(["float64"] * 8 + ["int64", "int64", "int32", "uint8", "float32", "float32"]
                              + (["bool", "string", "float16"] if faulty else []))
        elif field in ("Decoy", "Flags"):
            kind = rng.choice(["bool", "bool", "int64", "string", "string"] + (["float64"] if faulty else []))
        elif field == "FragmentType":
            kind = rng.choice(["string", "large_string"] + (["int64", "bool"] if faulty else []))
        else:
            kind = rng.choice(["string"] * 6 + ["large_string", "int64", "float64", "bool"]
                              + (["float16"] if faulty else []))
        arrays[spelling] = _array(kind, _values(field, kind, rng, rows, faulty))
        columns[spelling] = field
    return pa.record_batch(arrays), columns


@pytest.mark.parametrize("seed", range(40))
def test_generated_batches_render_identically(seed):
    rng = random.Random(seed)
    seen = {"ok": 0, "error": 0}
    for _ in range(60):
        batch, columns = _random_batch(rng)
        unit = rng.choice(conversion.RT_UNITS)
        error = _compare(batch, columns, unit=unit, start=rng.randrange(0, 10 ** 7))
        seen["error" if error else "ok"] += 1
    assert seen["ok"] and seen["error"], seen


@pytest.mark.parametrize("kind", ["float64", "float32"])
def test_float_text_matches_repr_across_magnitudes(kind):
    import struct
    rng = random.Random(kind)
    values = []
    for _ in range(20000):
        value = struct.unpack("<d", struct.pack("<Q", rng.getrandbits(64)))[0]
        if kind == "float32":
            value = struct.unpack("<f", struct.pack("<I", rng.getrandbits(32)))[0]
        values.append(value)
    values += [rng.uniform(0, 2000) for _ in range(20000)]
    values += [round(rng.uniform(0, 2000), rng.randint(0, 6)) for _ in range(20000)]
    values += [float(rng.randint(-10 ** 12, 10 ** 12)) for _ in range(5000)]
    values += [rng.uniform(0, 1) * 10.0 ** rng.randint(-30, 30) for _ in range(20000)]
    values += FLOATS[:-1]
    array = _array(kind, values)
    batch = pa.record_batch({"Annotation": array, **{f: pa.array([1.0] * len(values)) for f in
                             ["PrecursorMz", "Tr_recalibrated", "ProductMz", "LibraryIntensity"]},
                             "ModifiedPeptide": pa.array(["P"] * len(values)),
                             "PrecursorCharge": pa.array([2] * len(values))})
    columns = {name: name for name in batch.schema.names}
    finite = pa.record_batch({name: col.filter(pa.compute.is_finite(array).fill_null(False))
                              for name, col in zip(batch.schema.names, batch.columns)})
    _compare(finite, columns)
    texts = conversion._transitions(finite, columns, "minutes", 0)
    rendered = [line.split("\t")[0] for line in bytes(texts.blob()).decode().split("\n")]
    assert rendered == [repr(v) for v in finite.column("Annotation").to_pylist()]


@pytest.mark.parametrize("case", [
    "flags_then_column", "decoy_then_flags", "column_order", "fragment_type_last", "empty_required_variants",
    "oversized_field", "big_integral_charge", "null_in_every_type", "non_finite_extra_float",
])
def test_fault_ordering_and_edges(case):
    rows = 4
    base = {"ModifiedPeptide": ["PEPTIDEK"] * rows, "PrecursorCharge": [2] * rows, "PrecursorMz": [412.25] * rows,
            "Tr_recalibrated": [12.5] * rows, "ProductMz": [201.125] * rows, "LibraryIntensity": [1.0] * rows}
    extra = {}
    if case == "flags_then_column":
        extra["Flags"] = [0, 1, 0, 0]
        base["PrecursorMz"] = [412.25, 412.25, -1.0, 412.25]
    elif case == "decoy_then_flags":
        extra["Decoy"] = ["x", "true", "0", "1"]
        extra["Flags"] = [0, 1, 0, 0]
    elif case == "column_order":
        base["ProductMz"] = [201.125, float("nan"), 1.0, 1.0]
        base["PrecursorCharge"] = [2, 0, 2, 2]
    elif case == "fragment_type_last":
        extra["FragmentType"] = ["b", "y", "a", "b"]
        extra["Decoy"] = [0, 1, 1, 2]
    elif case == "empty_required_variants":
        base["ModifiedPeptide"] = ["\x1c\x1d", " 　 ", "\x85", "P"]
    elif case == "oversized_field":
        extra["Annotation"] = ["x", "é" * (conversion._FIELD_BYTES // 2 + 1), "y", "z"]
    elif case == "big_integral_charge":
        base["PrecursorCharge"] = [2.0, 2.0 ** 63, 1e300, 3.0]
    elif case == "null_in_every_type":
        extra.update({"Annotation": [None, "a", "b", "c"], "Flags": [None, 0, 0, 0], "IonMobility": [None, 1.0, 1.0, 1.0],
                      "Decoy": [None, True, True, False]})
    elif case == "non_finite_extra_float":
        extra["Annotation"] = [1.5, float("inf"), 2.5, float("nan")]
    batch = pa.record_batch({**base, **extra})
    columns = {name: name for name in batch.schema.names}
    error = _compare(batch, columns, start=1000)
    if case not in ("big_integral_charge",):
        assert error is not None


def test_precursor_keys_use_the_same_json_encoding():
    peptides = ["PEPTIDEK", 'A"B', "A\\B", "é", "\x7f", "a\x01", "\U0001f600", "A/B", "ñ", "(UniMod:4)"]
    rows = len(peptides)
    batch = pa.record_batch({"ModifiedPeptide": pa.array(peptides), "PrecursorCharge": pa.array([2] * rows),
                             "PrecursorMz": pa.array([412.25] * rows), "Tr_recalibrated": pa.array([12.5] * rows),
                             "ProductMz": pa.array([201.125] * rows), "LibraryIntensity": pa.array([1.0] * rows)})
    columns = {name: name for name in batch.schema.names}
    _compare(batch, columns)
    keys = conversion._transitions(batch, columns, "minutes", 0).keys.to_pylist()
    assert keys == [json.dumps([p, "2", None], separators=(",", ":")) for p in peptides]
    with_decoy = batch.append_column("IsDecoy", pa.array(["TRUE"] * rows))
    columns["IsDecoy"] = "Decoy"
    _compare(with_decoy, columns)


def test_reference_value_is_the_module_value():
    for value in [None, 1, True, 1.5, "x", float("nan"), "a\tb"]:
        try:
            expected = reference_value(value)
        except ValueError as exc:
            with pytest.raises(ValueError, match=str(exc).replace("(", "\\(")):
                conversion._value(value)
        else:
            assert conversion._value(value) == expected


def _published(tmp_path, **changes):
    """A converted library whose output may then be rewritten with another text layout."""
    from tests.service.test_transition_streaming import source_table
    source = source_table(tmp_path, changes=changes or None)
    output = tmp_path / "export.tsv"
    conversion.convert_library(source, output, rt_unit="minutes")
    return source, output


def _rewrite(output, data):
    import hashlib
    output.write_bytes(data)
    receipt_path = conversion._receipt_path(output)
    receipt = json.loads(receipt_path.read_text())
    receipt["output_sha256"] = hashlib.sha256(data).hexdigest()
    receipt_path.write_text(json.dumps(receipt))


@pytest.mark.parametrize("layout", ["crlf", "cr", "blank_lines", "no_final_newline", "mixed"])
def test_verifier_reads_every_csv_record_terminator(tmp_path, layout):
    source, output = _published(tmp_path)
    lines = output.read_bytes().split(b"\n")[:-1]
    if layout == "crlf":
        data = b"\r\n".join(lines) + b"\r\n"
    elif layout == "cr":
        data = b"\r".join(lines) + b"\r"
    elif layout == "blank_lines":
        data = lines[0] + b"\n\n" + b"\n\n".join(lines[1:]) + b"\n\n\n"
    elif layout == "no_final_newline":
        data = b"\n".join(lines)
    else:
        data = lines[0] + b"\r\n" + lines[1] + b"\r" + lines[2] + b"\n\r\n"
    _rewrite(output, data)
    assert conversion.verify_conversion(source, output)["verified"]


@pytest.mark.parametrize("problem", ["value", "missing_row", "extra_row", "header", "blank_header", "empty",
                                     "short_row", "long_row", "bad_utf8", "oversized_field"])
def test_verifier_reports_output_differences_as_before(tmp_path, problem):
    import csv
    source, output = _published(tmp_path)
    lines = output.read_bytes().split(b"\n")[:-1]
    expectation = (ValueError, "Output transition 2 differs")
    if problem == "value":
        lines[2] = lines[2].replace(b"PEPTIDEK", b"PEPTIDEr")
    elif problem == "missing_row":
        lines = lines[:2]
    elif problem == "extra_row":
        lines.append(lines[2])
        expectation = (ValueError, "Output has extra transitions")
    elif problem == "header":
        lines[0] = lines[0].replace(b"ModifiedPeptide", b"Peptide")
        expectation = (ValueError, "Output columns differ")
    elif problem == "blank_header":
        lines.insert(0, b"")
        expectation = (ValueError, "Output columns differ")
    elif problem == "empty":
        lines = []
        expectation = (ValueError, "Output columns differ")
    elif problem == "short_row":
        lines[2] = lines[2].rsplit(b"\t", 1)[0]
    elif problem == "long_row":
        lines[2] += b"\textra"
    elif problem == "bad_utf8":
        lines[2] = lines[2].replace(b"PEPTIDEK", b"PEPT\xffDEK")
        expectation = (UnicodeDecodeError, "codec can't decode")
    else:
        lines[2] = lines[2].replace(b"PEPTIDEK", b"P" * (conversion._FIELD_BYTES + 1))
        expectation = (csv.Error, "field larger than field limit")
    _rewrite(output, b"\n".join(lines) + (b"\n" if lines else b""))
    with pytest.raises(expectation[0], match=expectation[1]):
        conversion.verify_conversion(source, output)


def test_verifier_compares_rows_before_a_later_source_fault(tmp_path):
    """A source fault on row 2 is reported only after row 1 of the output was compared."""
    import hashlib
    import pyarrow.parquet as pq
    rows = {"ModifiedPeptide": ["PEPTIDEK", "PEPTIDER"], "PrecursorCharge": [2, 2], "PrecursorMz": [412.25, 412.25],
            "Tr_recalibrated": [12.5, 12.5], "ProductMz": [201.125, 201.125], "LibraryIntensity": [1.0, 1.0],
            "FragmentCharge": [1.0, 1.5]}
    source, output = tmp_path / "faulty.parquet", tmp_path / "faulty.tsv"
    pq.write_table(pa.table(rows).replace_schema_metadata({b"rt_unit": b"minutes"}), source)
    header = "\t".join(rows) + "\n"
    first = "PEPTIDEK\t2\t412.25\t12.5\t201.125\t1.0\t1\n"
    for text, expectation in ((first.replace("PEPTIDEK", "PEPTIDEr"), "Output transition 1 differs"),
                              (first, "Transition row 2, FragmentCharge: must be a positive integer")):
        data = (header + text).encode()
        output.write_bytes(data)
        receipt = {"source": str(source), "output": str(output), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                   "output_sha256": hashlib.sha256(data).hexdigest(), "source_rt_unit": "minutes", "output_rt_unit": "minutes",
                   "column_mapping": {name: name for name in rows}, "source_rows": 2, "output_rows": 2,
                   "source_precursors": 2, "output_precursors": 2, "decoy_rows": None}
        conversion._receipt_path(output).write_text(json.dumps(receipt))
        with pytest.raises(ValueError, match=expectation):
            conversion.verify_conversion(source, output)


def test_batch_path_builds_arrow_constants_without_optional_frame_libraries(tmp_path):
    """pa.array()/pa.scalar() on Python objects import pandas when installed; the batch path must not."""
    import subprocess
    import sys
    from tests.service.test_transition_streaming import source_table
    source = source_table(tmp_path)
    code = '''import pathlib, sys
from topdown_agent.service import library_conversion as c
c.convert_library(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]))
c.verify_conversion(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]))
print("pandas" in sys.modules)
'''
    result = subprocess.run([sys.executable, "-c", code, str(source), str(tmp_path / "export.tsv")],
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False"


WIDE = {"int64": [2 ** 53 + 1, 2 ** 62, 2 ** 63 - 1, 5],
        "uint64": [2 ** 53 + 1, 2 ** 63, 2 ** 64 - 1, 5],
        "int64_negative": [-(2 ** 53) - 1, -(2 ** 62), -(2 ** 63), 5]}


@pytest.mark.parametrize("field", ["PrecursorCharge", "PrecursorMz", "ProductMz", "LibraryIntensity",
                                   "Tr_recalibrated", "FragmentCharge", "FragmentSeriesNumber", "IonMobility"])
@pytest.mark.parametrize("kind", sorted(WIDE))
def test_integer_columns_beyond_2_pow_53_match_the_reference(field, kind):
    rows = 4
    base = {"ModifiedPeptide": ["PEPTIDEK"] * rows, "PrecursorCharge": [2] * rows, "PrecursorMz": [412.25] * rows,
            "Tr_recalibrated": [12.5] * rows, "ProductMz": [201.125] * rows, "LibraryIntensity": [1.0] * rows,
            "FragmentCharge": [1] * rows, "FragmentSeriesNumber": [3] * rows, "IonMobility": [1.0] * rows}
    array = pa.array(WIDE[kind], type=pa.uint64() if kind == "uint64" else pa.int64())
    batch = pa.record_batch({**{k: pa.array(v) for k, v in base.items() if k != field}, field: array})
    columns = {name: name for name in batch.schema.names}
    error = _compare(batch, columns)
    assert not isinstance(error, pa.ArrowInvalid)
    if kind == "int64_negative" and field != "IonMobility":
        assert error is not None   # the reference's own range error, row 0
