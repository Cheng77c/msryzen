"""Stream flat Parquet transitions to TSV with a recoverable disk-backed ledger.

Column and unit contracts: docs/design/transition-conversion.md.
The CLI is retained for operators; the agent uses the registered convert_library
entry. Engine input validation is performed through a workflow.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import itertools
import json
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
import stat
import struct
import sys
import contextvars
import errno
import time
import uuid
from contextlib import closing, contextmanager
from urllib.parse import quote

from .conversion_io import Directory, SQLiteFiles, parquet_batch_plan, require_directory_io
from .role_labels import dia_engine_label as _dia_engine_label

# Exact semantic families; separators/case are normalised, values never guessed.
COLUMN_ALIASES = {
    "ModifiedPeptide": ("Modified.Sequence", "ModifiedPeptideSequence", "ModifiedSequence",
                        "FullUniModPeptideName", "FullPeptideName"),
    "PrecursorCharge": ("Precursor.Charge", "Charge"),
    "PrecursorMz": ("Precursor.Mz",),
    "Tr_recalibrated": ("RT", "RetentionTime", "NormalizedRetentionTime", "iRT",
                        "RetentionTimeCalculatorScore"),
    "ProductMz": ("Product.Mz", "Fragment.Mz", "FragmentMz"),
    "LibraryIntensity": ("Relative.Intensity", "RelativeFragmentIntensity", "RelativeIntensity"),
    "Decoy": ("IsDecoy",),
    # Annotation families use the names the engine's text-library reader knows
    # (UniprotID, ProteinName, Genes). Tuple order is the priority when a source
    # carries several spellings of one family.
    "UniprotID": ("Protein.Ids", "ProteinIds", "ProteinId", "UniProtIds", "Protein.Group", "ProteinGroup"),
    "ProteinName": ("Protein.Names", "ProteinNames"),
    "Genes": ("Gene", "GeneName", "GeneNames"),
    "FragmentType": ("Fragment.Type",),
    "FragmentCharge": ("Fragment.Charge", "ProductCharge"),
    "FragmentSeriesNumber": ("Fragment.Series.Number", "FragmentNumber"),
    "FragmentLossType": ("Fragment.Loss.Type",),
    "IonMobility": ("Ion.Mobility", "PrecursorIonMobility"),
}

def _normal(name):
    return re.sub(r"[. _-]", "", name).casefold()


ALIASES = {name: canonical for canonical, names in COLUMN_ALIASES.items() for name in names}
_NORMAL_ALIASES = {_normal(name): canonical for canonical, names in COLUMN_ALIASES.items()
                   for name in (canonical, *names)}
_ANNOTATION_FAMILIES = ("UniprotID", "ProteinName", "Genes")
REQUIRED = {"ModifiedPeptide", "PrecursorCharge", "PrecursorMz", "Tr_recalibrated",
            "ProductMz", "LibraryIntensity"}
RT_UNITS = ("minutes", "seconds", "irt")
_BATCH_ROWS = 4096
_BATCH_BYTES = 2 * 1024 * 1024
# Expanded-row budget of one decoded batch. Each batch costs about a hundred Arrow
# kernel calls whatever its size, so small batches are dominated by call overhead.
_DECODE_BATCH_BYTES = 16 * 1024 * 1024
# The live page/dictionary budget; row groups may be arbitrarily larger. It covers one
# decoded page per column at once: a 27-column table with 4 MiB pages measured about
# 130 MiB of resident growth while reading, so 192 MiB keeps a margin above that.
_ROW_GROUP_BYTES = 192 * 1024 * 1024
# Retention-time sample taken before conversion: up to this many row groups, spread over
# the file, and this many leading values from each.
_RT_SAMPLE_GROUPS = 8
_RT_SAMPLE_VALUES = 25000
# Physical retention times (minutes or seconds) are not negative. A small share of
# negative values can come from apex-time offsets in a producer; an index-scale
# column (such as iRT) puts roughly a tenth to a third of its values below zero.
# One percent separates the two with room on both sides.
_RT_NEGATIVE_LIMIT = 0.01
_EXTERNAL_IRT_BASIS = re.compile(
    r"\b(?:calibrat\w*|cirt|biognosys|irt\s+(?:standard|panel|kit|scale|anchor)|anchor\s+peptides?|"
    r"(?:producer|vendor|export)\s+(?:doc\w*|spec\w*|manual|guide|reference))\b",
    re.I,
)
_SAMPLING_ONLY_IRT_BASIS = re.compile(
    r"\b(?:outlier\w*|minor\s+negative|negative\s+value\w*|negative\s+share|excluded?\s+physical)\b",
    re.I,
)
_FIELD_BYTES = 16 * 1024 * 1024
_HEADROOM = 256 * 1024 * 1024
_STATE = contextvars.ContextVar("conversion_directory", default=None)


class ConversionCancelled(Exception):
    pass


STOP_EXIT_CODES = {"memory_insufficient": 70, "disk_insufficient": 71, "reader_unbounded": 72,
                   "cancelled": 73}


def stop_reason(exc):
    if isinstance(exc, ConversionCancelled):
        return "cancelled"
    if isinstance(exc, MemoryError):
        return "memory_insufficient"
    if (isinstance(exc, OSError) and exc.errno in (errno.ENOSPC, errno.EDQUOT, errno.EFBIG)
            or isinstance(exc, sqlite3.Error) and getattr(exc, "sqlite_errorcode", 0) & 255 == sqlite3.SQLITE_FULL):
        return "disk_insufficient"
    if isinstance(exc, sqlite3.Error) and getattr(exc, "sqlite_errorcode", 0) & 255 == sqlite3.SQLITE_NOMEM:
        return "memory_insufficient"
    return getattr(exc, "stop_reason", "failed")


def stopped_report(output, reason, error):
    """Use the durable ledger even if a worker stopped before refreshing progress."""
    report = {"ok": False, "status": "cancelled" if reason == "cancelled" else "failed",
              "stop_reason": reason, "error": error, "rows": 0, "resumable": False}
    try:
        with _state_scope(output) as directory, directory.lock():
            ledger = directory / "ledger.sqlite3"
            if ledger.is_file():
                with closing(_connect(ledger)) as db:
                    saved = db.execute("SELECT value FROM state WHERE key='checkpoint'").fetchone()
                report.update(rows=json.loads(saved[0])["rows"] if saved else 0, resumable=True)
            if report["resumable"]:
                report["next_action"] = "Call start with resume=true and the same paths/units; completed batches are reused"
            progress(output, **report)
    except (OSError, ValueError, sqlite3.Error, MemoryError):
        # The returned cause remains available even when the volume cannot save it.
        pass
    return report


def _resolve_annotation_families(columns):
    """Several spellings of one annotation field: the first by priority is renamed, the rest keep their names."""
    for canonical in _ANNOTATION_FAMILIES:
        hits = [name for name, mapped in columns.items() if mapped == canonical]
        if len(hits) > 1:
            order = [_normal(n) for n in (canonical, *COLUMN_ALIASES[canonical])]
            hits.sort(key=lambda name: order.index(_normal(name)))
            for name in hits[1:]:
                columns[name] = name


def _has_protein_ids(mapping):
    return any(_NORMAL_ALIASES.get(_normal(name)) == "UniprotID" for name in mapping.values())


def _protein_annotation(columns):
    engine = [c for c in columns.values() if c in _ANNOTATION_FAMILIES]
    if _has_protein_ids(columns):
        return {"present": True, "engine_columns": engine, "note": (
            f"Protein columns are written under the engine's names. How to check: in the {_dia_engine_label()} log, "
            "the library-load lines must report a positive protein group count.")}
    return {"present": False, "engine_columns": engine,
            "note": "库中无蛋白注释，蛋白层结果将为空 (the library has no protein annotation, so protein-level results will be empty)."}


def _check(cancel):
    if cancel is not None and cancel.is_set():
        raise ConversionCancelled("Conversion cancelled; resume from the last committed batch")


def _hash(path: Path, cancel=None) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            _check(cancel)
            digest.update(chunk)
    return digest.hexdigest()


def _reader(source: Path, rt_unit: str | None, rt_basis: str = "", *, cancel=None, mapping=None):
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ValueError("Missing pyarrow Parquet reader. Prepare this product dependency locally; "
                         "no reader or engine was installed by conversion.") from exc
    from .conversion_io import _reader_stop
    with source.open("rb") as stream:
        stream.seek(-8, os.SEEK_END)
        footer = stream.read(8)
        if footer[4:] != b"PAR1" or int.from_bytes(footer[:4], "little") > 8 * 1024 * 1024:
            raise _reader_stop("footer is not an ordinary Parquet footer within 8 MiB")
    reader = pq.ParquetFile(source, pre_buffer=False, buffer_size=64 * 1024,
                            thrift_string_size_limit=8 * 1024 * 1024,
                            thrift_container_size_limit=8 * 1024 * 1024)
    schema = reader.schema_arrow
    columns = {name: _NORMAL_ALIASES.get(_normal(name), name) for name in schema.names}
    _resolve_annotation_families(columns)
    if mapping is not None and set(mapping) == set(schema.names):
        columns = dict(mapping)   # a receipt is verified with the mapping it recorded
    if len(columns) != len(schema.names) or len(set(columns.values())) != len(columns):
        raise ValueError("Duplicate or ambiguous library columns: one source column per semantic "
                         "field is required; reconcile conflicting aliases in the producer export")
    missing = REQUIRED - set(columns.values())
    if missing:
        raise ValueError(f"Missing transition semantics: {sorted(missing)}. Obtain these columns "
                         "from the producer's flat transition export, its modified peptide/fragment "
                         "annotations and retention-time metadata; a peptide summary is insufficient")
    for field in schema:
        if not (pa.types.is_string(field.type) or pa.types.is_large_string(field.type)
                or pa.types.is_integer(field.type) or pa.types.is_floating(field.type)
                or pa.types.is_boolean(field.type)):
            raise ValueError(f"Unsupported nested/encoded column {field.name}: {field.type}; "
                             "export a flat transition table from the producer")
    metadata = schema.metadata or {}
    declared = [metadata[k].decode() for k in (b"rt_unit", b"retention_time_unit") if k in metadata]
    for field in schema:
        if columns[field.name] == "Tr_recalibrated" and field.metadata:
            declared.extend(field.metadata[k].decode() for k in (b"unit", b"rt_unit") if k in field.metadata)
    unit_aliases = {"min": "minutes", "minute": "minutes", "s": "seconds", "sec": "seconds"}
    declared = [unit_aliases.get(u.casefold(), u.casefold()) for u in declared]
    unit = rt_unit or (declared[0] if declared else None)
    if unit not in RT_UNITS or any(u != unit for u in declared):
        raise ValueError(f"RT unit must be one of {RT_UNITS} and agree with source metadata; "
                         "inspect schema/field metadata or the producer's export documentation"
                         + (_missing_unit_hint(_rt_sample(reader, columns)) if unit is None else ""))
    if not declared and not rt_basis.strip():
        raise ValueError("Missing RT unit evidence: provide rt_basis citing producer documentation "
                         "or a documented acquisition/distribution check (when rt_unit='irt' and "
                         "external docs are absent, cite sampled negative RTs exceeding the physical-time "
                         "limit; sporadic outliers <=1% require external producer/calibration documentation). "
                         "Positive value ranges alone cannot distinguish seconds, minutes and normalised retention time")
    reader.conversion_batch_rows = parquet_batch_plan(
        source, reader, budget=_ROW_GROUP_BYTES, batch_bytes=_DECODE_BATCH_BYTES,
        batch_rows=_BATCH_ROWS, field_bytes=_FIELD_BYTES, cancel=lambda: _check(cancel))
    return reader, columns, unit, ("source metadata" if declared else rt_basis.strip()), bool(declared)


def _is_numeric_type(arrow_type):
    import pyarrow.types as pat
    return pat.is_integer(arrow_type) or pat.is_floating(arrow_type) or pat.is_decimal(arrow_type)


def _rt_sample(reader, columns):
    """Statistics of a bounded sample of the retention-time column (no full read)."""
    name = next(n for n, canonical in columns.items() if canonical == "Tr_recalibrated")
    if not _is_numeric_type(reader.schema_arrow.field(name).type):
        return None
    groups = reader.metadata.num_row_groups
    picks = sorted({round(i * (groups - 1) / max(1, _RT_SAMPLE_GROUPS - 1))
                    for i in range(min(groups, _RT_SAMPLE_GROUPS))})
    values = []
    for group in picks:
        for batch in reader.iter_batches(batch_size=_RT_SAMPLE_VALUES, row_groups=[group],
                                         columns=[name], use_threads=False):
            values.extend(v for v in batch.column(0).to_pylist()
                          if v is not None and math.isfinite(v))
            break
    if not values:
        return None
    values.sort()
    at = lambda q: float(values[min(len(values) - 1, int(q * (len(values) - 1) + 0.5))])
    return {"count": len(values), "min": float(values[0]), "p01": at(0.01), "p05": at(0.05),
            "median": at(0.5), "p95": at(0.95), "p99": at(0.99), "max": float(values[-1]),
            "negative_fraction": sum(v < 0 for v in values) / len(values)}


def _missing_unit_hint(sample):
    """The measured retention-time range to put beside a missing-unit refusal."""
    if sample is None:
        return ""
    measured = (f". Measured over {sample['count']} sampled retention times (the first batch of each "
                f"sampled row group, not the whole column): "
                f"min {sample['min']:.4g}, max {sample['max']:.4g}, median {sample['median']:.4g}, "
                f"{sample['negative_fraction']:.1%} negative. ")
    if sample["negative_fraction"] > _RT_NEGATIVE_LIMIT:
        return (measured + f"More than {_RT_NEGATIVE_LIMIT:.0%} negative values are not compatible with "
                "seconds or minutes (a retention time cannot be below zero); they indicate an index or "
                "normalised scale. Conversion preserves RT values without rescaling; when producer "
                "documentation or calibration metadata is absent, declare rt_unit='irt' and cite these "
                "sampled negative statistics (plus any calibration or producer notes if present) in "
                "rt_basis, and note the missing source metadata in reports.")
    if sample["negative_fraction"] > 0:
        return (measured + f"Minor negative values (up to {_RT_NEGATIVE_LIMIT:.0%}) are not compatible with "
                "physical seconds or minutes (every converted physical RT row must be nonnegative): inspect "
                "or clean outliers at the source and cite producer documentation or calibration in rt_basis; "
                "sporadic outliers alone cannot declare 'irt'.")
    return (measured + "All sampled values are nonnegative, so the unit cannot be told from the values "
            "alone: declare rt_unit explicitly and cite the producer documentation or the "
            "acquisition gradient in rt_basis.")


def _check_rt_scale(sample, unit, *, declared=False, basis=""):
    if sample is None:
        return
    if unit == "irt":
        if not declared and sample["negative_fraction"] <= _RT_NEGATIVE_LIMIT:
            if not _EXTERNAL_IRT_BASIS.search(basis) or _SAMPLING_ONLY_IRT_BASIS.search(basis):
                raise ValueError(
                    f"RT unit 'irt' cannot be claimed without source metadata when only "
                    f"{sample['negative_fraction']:.1%} of {sample['count']} sampled retention times are negative "
                    f"(at most {_RT_NEGATIVE_LIMIT:.0%}, consistent with physical times or minor export outliers). "
                    "Cite external producer specification or iRT calibration documentation in rt_basis (not sampled "
                    "negative/outlier statistics), or resolve negative outliers before declaring a physical unit.")
        return
    if sample["negative_fraction"] <= 0:
        return
    if sample["negative_fraction"] <= _RT_NEGATIVE_LIMIT:
        raise ValueError(
            f"RT unit {unit} does not fit the sampled values: {sample['negative_fraction']:.1%} of "
            f"{sample['count']} sampled retention times are negative (min {sample['min']:.4g}, max "
            f"{sample['max']:.4g}); physical {unit} conversion requires all retention times to be nonnegative, "
            "so minor negative export outliers cannot pass physical conversion without upstream correction and "
            "cannot be relabelled 'irt' from outliers alone unless external calibration documentation confirms it.")
    raise ValueError(
        f"RT unit {unit} does not fit the sampled values: {sample['negative_fraction']:.1%} of "
        f"{sample['count']} sampled retention times are negative (min {sample['min']:.4g}, 1% "
        f"{sample['p01']:.4g}, median {sample['median']:.4g}, 99% {sample['p99']:.4g}, max "
        f"{sample['max']:.4g}); minutes and seconds are never negative. A column that runs "
        "below zero is on an index or normalised scale and conversion preserves values without rescaling: "
        "declare rt_unit='irt' citing producer documentation, library calibration, or these sampled "
        "negative values in rt_basis. To judge a nonnegative scale, compare the sampled min/median/max "
        "with the acquisition gradient length (minutes, or seconds = 60x) and follow any stated producer unit")


def _rt_unit_assumption(declared: bool, unit: str, rt_sample: dict | None) -> str | None:
    if declared:
        return None
    if unit == "irt" and rt_sample is not None and rt_sample["negative_fraction"] > _RT_NEGATIVE_LIMIT:
        return (
            f"Source file had no RT unit metadata; treated as 'irt' by assumption from "
            f"{rt_sample['negative_fraction']:.1%} observed negative values (min {rt_sample['min']:.4g}, "
            f"max {rt_sample['max']:.4g}) and preserved RT values without rescaling. Disclose this missing-metadata "
            "assumption in reviews and final reports."
        )
    return (
        f"Source file had no RT unit metadata; preserved numeric RT values without rescaling under "
        f"caller-declared rt_unit='{unit}'. Disclose this missing-metadata assumption in reviews and final reports."
    )


def _value(value) -> str:
    if value is None:
        raise ValueError("Null transition values need an explicit source interpretation")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Non-finite transition value")
    text = str(int(value)) if isinstance(value, bool) else str(value)
    if len(text.encode("utf-8")) > _FIELD_BYTES:
        raise ValueError("Field exceeds the bounded 16 MiB record limit")
    if any(c in text for c in "\t\r\n\x00"):
        raise ValueError("Control characters cannot be represented as an engine TSV field")
    return text


def _batches(reader, start=0):
    skipped = 0
    for group in range(reader.metadata.num_row_groups):
        info = reader.metadata.row_group(group)
        if skipped + info.num_rows <= start:
            skipped += info.num_rows
            continue
        batch_rows = reader.conversion_batch_rows[group]
        for batch in reader.iter_batches(batch_size=batch_rows, row_groups=[group],
                                         columns=reader.schema_arrow.names, use_threads=False):
            end = skipped + batch.num_rows
            if end > start:
                yield batch.slice(max(0, start - skipped))
            skipped = end


_INTEGERS = {"PrecursorCharge", "FragmentCharge", "FragmentSeriesNumber"}
_POSITIVE = _INTEGERS | {"PrecursorMz", "ProductMz"}
_NUMERIC = _POSITIVE | {"Tr_recalibrated", "LibraryIntensity", "IonMobility"}
# str.strip() whitespace, which is wider than the Unicode White_Space property.
_BLANK = "^[" + "".join("\\x{%x}" % i for i in range(0x110000) if chr(i).isspace()) + "]*$"
# Printable ASCII other than the quote and backslash: json.dumps copies these as-is.
_JSON_PLAIN = "^[\\x20\\x21\\x23-\\x5b\\x5d-\\x7e]*$"


def _text_array(values):
    """A string array from Python strings, built from buffers.

    pa.array() inspects Python objects through an optional data-frame library, whose
    one-time import would add tens of megabytes to every conversion process.
    """
    import pyarrow as pa
    data = [value.encode("utf-8") for value in values]
    offsets, position = [0], 0
    for item in data:
        position += len(item)
        offsets.append(position)
    return pa.Array.from_buffers(pa.string(), len(data), [
        None, pa.py_buffer(struct.pack(f"<{len(offsets)}i", *offsets)), pa.py_buffer(b"".join(data))])


def _number(value, kind="d"):
    import pyarrow as pa
    types = {"d": pa.float64(), "q": pa.int64(), "?": pa.bool_(), "i": pa.int32()}
    return pa.Array.from_buffers(types[kind], 1, [None, pa.py_buffer(struct.pack("<" + kind, value))])[0]


class _Constants:
    """Arrow scalars and value sets the batch path compares against."""

    def __init__(self):
        self.true, self.false = _number(True, "?"), _number(False, "?")
        self.zero, self.low, self.high, self.wide = (_number(v) for v in (0.0, 1e-4, 1e10, 2.0 ** 63))
        self.field_bytes = _number(_FIELD_BYTES, "q")
        texts = _text_array(["", ".0", "0", "1", "\t", "\n", '["', '","', '",null]', '"]', "b", "y"])
        (self.empty, self.point, self.no, self.yes, self.tab, self.newline, self.open, self.comma,
         self.absent, self.close, _, _) = (texts[i] for i in range(12))
        self.flags = texts.slice(2, 2)
        self.ions = texts.slice(10, 2)


_CONSTANTS = None


def _constants():
    global _CONSTANTS
    if _CONSTANTS is None:
        _CONSTANTS = _Constants()
    return _CONSTANTS


def _first(checks, found=None):
    """The earliest failing row and, for that row, the earliest failing check."""
    import pyarrow.compute as pc
    for mask, failing, message in checks:
        index = pc.index(mask, failing).as_py()
        if index >= 0 and (found is None or index < found[0]):
            found = (index, message)
    return found


def _patched(text, mask, values):
    import pyarrow.compute as pc
    return pc.replace_with_mask(text, mask, _text_array(values))


def _float_text(array):
    """repr() of every double: Arrow's shortest digits, laid out the way repr lays them out."""
    import pyarrow.compute as pc
    k = _constants()
    text = pc.cast(array, "string")
    magnitude = pc.abs(array)
    # Both renderers use plain notation here; repr alone keeps ".0" on integral values.
    # Zero (either sign) is plain too: Arrow gives "0" and "-0", repr gives "0.0" and "-0.0".
    fixed = pc.and_(pc.or_(pc.greater_equal(magnitude, k.low), pc.equal(magnitude, k.zero)),
                    pc.less(magnitude, k.high))
    integral = pc.and_(fixed, pc.equal(pc.floor(array), array))
    if pc.index(integral, k.true).as_py() >= 0:
        text = pc.if_else(integral, pc.binary_join_element_wise(text, k.point, k.empty), text)
    if pc.index(fixed, k.false).as_py() >= 0:
        other = pc.invert(fixed)
        text = _patched(text, other, [repr(value) for value in array.filter(other).to_pylist()])
    return text


def _integral_text(array):
    """str(int(value)) for integral doubles."""
    import pyarrow.compute as pc
    k = _constants()
    wide = pc.greater_equal(pc.abs(array), k.wide)
    if pc.index(wide, k.true).as_py() >= 0:
        values = array.filter(wide).to_pylist()
        return _patched(pc.cast(pc.cast(pc.if_else(wide, k.zero, array), "int64"), "string"), wide,
                        [str(int(value)) for value in values])
    return pc.cast(pc.cast(array, "int64"), "string")


def _column(array, field, unit):
    """Text for a column, or the first row and message a row-by-row check would report."""
    import pyarrow as pa
    import pyarrow.compute as pc
    kind = array.type
    if not len(array):
        return _text_array([]), None
    k = _constants()
    floating = kind in (pa.float32(), pa.float64())
    if floating and kind == pa.float32():
        array = pc.cast(array, "float64")
    if field in _NUMERIC:
        if not (pa.types.is_integer(kind) or floating):
            return None, (0, "requires a numeric source value")
        error = (array.null_count and _first([(array.is_null(), k.true, "requires a numeric source value")])) or None
        # An integer column is compared with an integer zero of its own type: a double
        # scalar cannot hold every 64-bit value.
        zero = k.zero if floating else pa.Array.from_buffers(kind, 1, [None, pa.py_buffer(bytes(kind.bit_width // 8))])[0]
        checks = []
        if floating:
            checks.append((pc.is_finite(array), k.false, "must be finite"))
        if field in _POSITIVE:
            checks.append((pc.less_equal(array, zero), k.true, "must be positive"))
        if field in _INTEGERS and floating:
            checks.append((pc.equal(pc.floor(array), array), k.false, "must be a positive integer"))
        if field == "LibraryIntensity":
            checks.append((pc.less(array, zero), k.true, "must be nonnegative"))
        if field == "Tr_recalibrated" and unit != "irt":
            checks.append((pc.less(array, zero), k.true, "physical retention time must be nonnegative"))
        error = _first(checks, error)
        if error:
            return None, error
        if not floating:
            return pc.cast(array, "string"), None
        return (_integral_text if field in _INTEGERS else _float_text)(array), None
    error = (array.null_count and _first([(array.is_null(), k.true,
                                           "Null transition values need an explicit source interpretation")])) or None
    checks = []
    if pa.types.is_string(kind) or pa.types.is_large_string(kind):
        text = pc.cast(array, "string")
        checks.append((pc.greater(pc.binary_length(text), k.field_bytes), k.true,
                       "Field exceeds the bounded 16 MiB record limit"))
        checks.append((pc.match_substring_regex(text, "[\t\r\n\x00]"), k.true,
                       "Control characters cannot be represented as an engine TSV field"))
        if field in REQUIRED:
            checks.append((pc.match_substring_regex(text, _BLANK), k.true, "required semantic value is empty"))
    elif pa.types.is_boolean(kind):
        text = pc.cast(pc.cast(array, "int8"), "string")
    elif pa.types.is_integer(kind):
        text = pc.cast(array, "string")
    elif floating:
        checks.append((pc.is_finite(array), k.false, "Non-finite transition value"))
        text = None
    else:
        values = []
        for index, value in enumerate(array.to_pylist()):
            try:
                values.append(_value(value))
            except ValueError as exc:
                return None, (index, str(exc))
        text = _text_array(values)
    error = _first(checks, error)
    if error:
        return None, error
    return (_float_text(array) if text is None else text), None


class _Transitions:
    """Engine rows of one record batch, stopping at the first row a check reports."""

    def __init__(self, batch, columns, unit, start):
        import pyarrow.compute as pc
        names = batch.schema.names
        texts, errors = [], []
        for index, name in enumerate(names):
            text, error = _column(batch.column(index), columns[name], unit)
            texts.append(text)
            if error:
                errors.append((error[0], index, error[1]))
        self.rows, self.error = batch.num_rows, None
        if errors:
            self.rows, index, message = min(errors)
            self.error = ValueError(f"Transition row {start + self.rows + 1}, {columns[names[index]]}: {message}")
            batch = batch.slice(0, self.rows)
            texts = [_column(batch.column(index), columns[name], unit)[0] for index, name in enumerate(names)]
        k = _constants()
        position = {columns[name]: index for index, name in enumerate(names)}
        checks = []
        if "Flags" in position:
            checks.append((pc.equal(texts[position["Flags"]], k.no), k.false,
                           "Nonzero encoded Flags need a compatible engine export"))
        if "Decoy" in position:
            distinct = pc.unique(texts[position["Decoy"]])
            mapped = _text_array([{"true": "1", "false": "0"}.get(v.casefold(), v) for v in distinct.to_pylist()])
            texts[position["Decoy"]] = mapped.take(pc.index_in(texts[position["Decoy"]], value_set=distinct))
            checks.append((pc.is_in(texts[position["Decoy"]], value_set=k.flags), k.false,
                           "Decoy must be an explicit boolean or 0/1 value"))
        if "FragmentType" in position:
            checks.append((pc.is_in(texts[position["FragmentType"]], value_set=k.ions), k.false,
                           "FragmentType requires explicit b/y annotations"))
        error = _first(checks)
        if error:
            self.rows, self.error = error[0], ValueError(error[1])
            texts = [text.slice(0, self.rows) for text in texts]
        self.lines = pc.binary_join_element_wise(*texts, k.tab)
        decoy = texts[position["Decoy"]] if "Decoy" in position else None
        self.decoys = (pc.sum(pc.equal(decoy, k.yes)).as_py() or 0) if decoy is not None else 0
        peptide, charge = texts[position["ModifiedPeptide"]], texts[position["PrecursorCharge"]]
        if decoy is None:
            self.keys = pc.binary_join_element_wise(k.open, peptide, k.comma, charge, k.absent, k.empty)
        else:
            self.keys = pc.binary_join_element_wise(k.open, peptide, k.comma, charge, k.comma, decoy, k.close, k.empty)
        plain = pc.match_substring_regex(peptide, _JSON_PLAIN)
        if pc.index(plain, k.false).as_py() >= 0:
            escaped = pc.invert(plain)
            decoys = decoy.filter(escaped).to_pylist() if decoy is not None else itertools.repeat(None)
            rows = zip(peptide.filter(escaped).to_pylist(), charge.filter(escaped).to_pylist(), decoys)
            self.keys = _patched(self.keys, escaped, [_precursor({"ModifiedPeptide": p, "PrecursorCharge": c, "Decoy": d})
                                                      for p, c, d in rows])

    def blob(self):
        """The rows as TSV bytes without the final line terminator (a buffer, not a copy)."""
        import pyarrow as pa
        import pyarrow.compute as pc
        if not self.rows:
            return b""
        offsets = pa.Array.from_buffers(pa.int32(), 2, [None, pa.py_buffer(struct.pack("<2i", 0, self.rows))])
        return pc.binary_join(pa.ListArray.from_arrays(offsets, self.lines), _constants().newline)[0].as_buffer()

    def distinct_keys(self):
        import pyarrow.compute as pc
        return [(key,) for key in pc.unique(self.keys).to_pylist()]


def _transitions(batch, columns, unit, start):
    return _Transitions(batch, columns, unit, start)


def _header(columns):
    """The engine header line, written with the same writer the data rows used to share."""
    stream = io.StringIO()
    csv.writer(stream, delimiter="\t", lineterminator="\n", quoting=csv.QUOTE_NONE,
               quotechar=None).writerow(list(columns.values()))
    return stream.getvalue().encode("utf-8")


class _Records:
    """TSV records split like the csv reader did: \\r\\n, \\r and \\n all end a record."""

    def __init__(self, stream, chunk=1024 * 1024):
        self.stream, self.chunk, self.pending, self.position = stream, chunk, [], 0
        self.carry, self.exhausted = b"", False

    def _fill(self):
        while self.position >= len(self.pending) and not self.exhausted:
            data = self.stream.read(max(self.chunk, len(self.carry)))
            if not data:
                self.exhausted = True
                self.pending, self.position = [self.carry[:-1] if self.carry.endswith(b"\r") else self.carry] if self.carry else [], 0
                self.carry = b""
                return
            if self.carry:
                data = self.carry + data
            if data.endswith(b"\r"):
                data, self.carry = data[:-1], b"\r"
            else:
                self.carry = b""
            parts = re.split(rb"\r\n|\r|\n", data) if b"\r" in data else data.split(b"\n")
            self.carry = parts.pop() + self.carry
            self.pending, self.position = parts, 0

    def record(self):
        self._fill()
        if self.position >= len(self.pending):
            return None
        self.position += 1
        return self.pending[self.position - 1]

    def rows(self, count):
        """Up to ``count`` records, skipping blank lines as the dictionary reader did."""
        found = []
        while len(found) < count:
            self._fill()
            if self.position >= len(self.pending):
                break
            taken = self.pending[self.position:self.position + count - len(found)]
            self.position += len(taken)
            found.extend(taken if b"" not in taken else [record for record in taken if record])
        return found


def _differing(actual, transitions, count):
    """Report the first output row that differs, as the row-by-row reader reported it."""
    expected = transitions.lines.to_pylist()
    index = next((i for i, record in enumerate(actual) if record != expected[i].encode("utf-8")), len(actual))
    if index < len(actual):
        fields = actual[index].decode("utf-8").split("\t")
        if max(map(len, fields)) > _FIELD_BYTES:
            raise csv.Error(f"field larger than field limit ({_FIELD_BYTES})")
    raise ValueError(f"Output transition {count + index + 1} differs from source")


def _output_path(output):
    path = Path(output).absolute()
    return path.parent.resolve() / path.name


def _receipt_path(output: Path) -> Path:
    return output.with_suffix(output.suffix + ".source.json")


def state_dir(output):
    """Find recoverable state by its owner; retain the legacy path for recovery."""
    output = _output_path(output)
    active = _STATE.get()
    if active is not None and active[0] == output:
        return active[1].path
    legacy = Path(str(output) + ".conversion")
    if legacy.exists() or legacy.is_symlink() or not output.parent.exists():
        return legacy
    from .bounded_walk import TraversalIncomplete, WalkLimits
    limits, started, found = WalkLimits(), time.monotonic(), None
    prefix = output.name + ".conversion-"
    with Directory(output.parent) as parent, os.scandir(parent.fd) as entries:
        for visited, entry in enumerate(entries, 1):
            if visited > limits.max_entries or time.monotonic() - started >= limits.max_seconds:
                raise TraversalIncomplete("Conversion owner inventory incomplete")
            if not entry.name.startswith(prefix):
                continue
            with Directory(output.parent / entry.name, parent=parent) as candidate:
                try:
                    owner = json.loads((candidate / "owner.json").read_text(encoding="utf-8"))
                except FileNotFoundError:
                    continue  # A worker may still be preparing its owner record.
            if owner.get("output") == str(output):
                if found is not None:
                    raise ValueError("Multiple conversion states claim this output; preserve them and choose a new output")
                found = output.parent / entry.name
    return found if found is not None else legacy


def _engine_read_not_run(output):
    return {
        "engine_read_verified": False,
        "engine_read_reason": "Conversion verifies rows, units, counts and digests only; engine input must be verified by a workflow (DEC-337).",
        "engine_read_next_action": (
            f"Set the existing {_dia_engine_label()} workflow step to the converted TSV with "
            "edit_workflow(tab_id=TAB_ID, ops=[{'op':'set_params','step_id':DIANN_STEP_ID,"
            "'params':{'library_path':" + repr(str(output)) + "}}]). "
            "Then call run_workflow(action='start', tab_id=TAB_ID, scope='single', "
            "step_id=DIANN_STEP_ID, datasets=AUTHORIZED_SPECTRA, wait=true). "
            "Use actual authorized spectra and the existing workflow parameters. Confirm a positive "
            "loaded precursor count in the node log (and, when protein_annotation.present is true, a "
            "positive protein group count in the same line) and successful terminal execution; record that "
            "workflow run separately. convert_library(action='verify') checks conversion data only."
        ),
    }


_LOADED = re.compile(r"Spectral library loaded:\s*(?:(\d+) protein isoforms?,\s*)?(?:(\d+) protein groups? and\s*)?(\d+) precursors")


def parse_engine_read_log(text):
    """Counts from the engine's library-load line, or None when the log has no such line."""
    found = None
    for found in _LOADED.finditer(text or ""):
        pass
    if found is None:
        return None
    isoforms, groups, precursors = found.groups()
    return {"precursors": int(precursors),
            "protein_isoforms": None if isoforms is None else int(isoforms),
            "protein_groups": None if groups is None else int(groups)}


def check_engine_read(output, log_text):
    """Compare the engine's library-load line with the conversion receipt: warn when the source
    had protein columns but the engine loaded no protein groups."""
    receipt = json.loads(_receipt_path(_output_path(output)).read_text(encoding="utf-8"))
    counts = parse_engine_read_log(log_text) or {"precursors": None, "protein_isoforms": None, "protein_groups": None}
    warnings = []
    if counts["precursors"] is None:
        warnings.append("The engine log has no library-load line; the engine read of this library is unconfirmed.")
    present = receipt.get("protein_annotation", {}).get("present", _has_protein_ids(receipt["column_mapping"]))
    if present and counts["protein_groups"] == 0:
        warnings.append("The library has protein columns but the engine loaded 0 protein groups: protein-level "
                        "results will be empty. Check the converted header's protein column names against the engine's.")
    return {**counts, "warnings": warnings}


def _plain_file(path):
    """Existing conversion files must have one ordinary, non-linked name."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError(f"Conversion path must be an ordinary unlinked file: {path}")


@contextmanager
def _state_scope(output, *, source=None, create=False):
    """Pin the checked directory for every write, including nested progress calls."""
    output = _output_path(output)
    active = _STATE.get()
    if active is not None and active[0] == output:
        checked_state(output, source=source)
        yield active[1]
        return
    with Directory(output.parent) as parent:
        path = state_dir(output)
        if create:
            if path.exists() or path.is_symlink():
                raise FileExistsError("A conversion state exists; resume it or choose a new output")
            path = Path(str(output) + ".conversion-" + uuid.uuid4().hex)
        opened = Directory.create(path, parent=parent) if create else Directory(path, parent=parent)
        with opened as directory:
            directory.output_parent = parent
            token = _STATE.set((output, directory))
            try:
                if create:
                    _durable_json(directory / "owner.json", {"version": 1, "output": str(output),
                                  "source": str(source), "directory": str(path)})
                    os.fsync(directory.fd)
                    os.fsync(parent.fd)
                checked_state(output, source=source)
                yield directory
            finally:
                _STATE.reset(token)


def checked_state(output, *, source=None, create=False):
    """Keep the public Path result; active conversions validate through their pin."""
    output = _output_path(output)
    active = _STATE.get()
    if create or active is None or active[0] != output:
        with _state_scope(output, source=source, create=create) as directory:
            return directory.path
    directory = active[1]
    owner = json.loads((directory / "owner.json").read_text(encoding="utf-8"))
    if (owner.get("version") != 1 or owner.get("output") != str(output)
            or owner.get("directory") != str(directory.path)
            or (source is not None and owner.get("source") != str(source))):
        raise ValueError("Conversion state belongs to different source/output paths")
    directory.validate()
    _plain_file(directory.output_parent / output.name)
    _plain_file(directory.output_parent / _receipt_path(output).name)
    return directory.path


def _connect(path):
    _plain_file(path)
    files = SQLiteFiles(path)
    db = sqlite3.connect("file:" + quote(str(path), safe="/") + "?vfs=" + files.name.decode(), uri=True)
    try:
        db.execute("PRAGMA cache_size=-4096")
        db.execute("PRAGMA temp_store=FILE")
        db.execute("PRAGMA mmap_size=0")
        db.execute("CREATE TABLE IF NOT EXISTS precursors (key TEXT PRIMARY KEY) WITHOUT ROWID")
        db.execute("CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT)")
    except BaseException:
        db.close()
        raise
    return db


def _precursor(row):
    return json.dumps([row["ModifiedPeptide"], row["PrecursorCharge"], row.get("Decoy")], separators=(",", ":"))


def progress(output, **values):
    with _state_scope(output) as directory:
        with (directory / "progress.tmp").open("w", encoding="utf-8") as stream:
            json.dump(values, stream, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        directory.replace("progress.tmp", "progress.json")


def _space(reader, output, *, completed=0):
    # Uncompressed Arrow row-group bytes are the useful lower bound for TSV;
    # allow text expansion, an on-disk distinct-key index, and fixed headroom.
    raw = sum(reader.metadata.row_group(i).total_byte_size for i in range(reader.metadata.num_row_groups))
    fraction = max(0, reader.metadata.num_rows - completed) / max(1, reader.metadata.num_rows)
    need = int((raw * 2 + reader.metadata.num_rows * 256) * fraction) + _HEADROOM
    free = shutil.disk_usage(output.parent).free
    if free < need:
        raise OSError(errno.ENOSPC, f"Conversion output space insufficient: need approximately {need} bytes "
                      f"including the disk-backed index; available {free}. Choose a larger output volume")
    return need


def _durable_json(path, value):
    _plain_file(path)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.flush()
        os.fsync(stream.fileno())


def _publish_receipt(output, receipt):
    with _state_scope(output) as directory:
        _durable_json(directory / "receipt.pending", receipt)
        directory.publish("receipt.pending", directory.output_parent / _receipt_path(output).name)


def convert_library(source: Path, output: Path, *, rt_unit: str | None = None,
                    rt_basis: str = "", resume=False, on_progress=None, cancel=None) -> dict:
    source, output = Path(source).resolve(), _output_path(output)
    if output.suffix.lower() != ".tsv" or source == output.resolve():
        raise ValueError("The output must be a new .tsv path")
    if (output.exists() or _receipt_path(output).exists()) and not resume:
        raise FileExistsError("The output or source receipt already exists; verify it or choose a new output")
    require_directory_io()
    reader, columns, unit, basis, declared = _reader(source, rt_unit, rt_basis, cancel=cancel)
    rt_sample = _rt_sample(reader, columns)
    _check_rt_scale(rt_sample, unit, declared=declared, basis=basis)
    assumption = _rt_unit_assumption(declared, unit, rt_sample)
    if not resume:
        _space(reader, output)
    with _state_scope(output, source=source, create=not resume) as directory, directory.lock(), closing(_connect(directory / "ledger.sqlite3")) as db:
        progress(output, status="preparing", rows=0, total_rows=reader.metadata.num_rows)
        source_sha = _hash(source, cancel)
        identity = {"source": str(source), "output": str(output), "source_sha256": source_sha,
                    "column_mapping": columns, "source_rt_unit": unit,
                    "source_rt_unit_declared": declared, "rt_basis": basis}
        saved = db.execute("SELECT value FROM state WHERE key='checkpoint'").fetchone()
        checkpoint = json.loads(saved[0]) if saved else {**identity, "rows": 0, "decoys": 0, "offset": 0}
        if any(checkpoint.get(k) != v for k, v in identity.items()):
            raise ValueError("Checkpoint source, contents, units or column mapping differs; choose a new output")
        intent = directory / "publication.json"
        if output.exists() or _receipt_path(output).exists():
            if not saved or not output.is_file() or not intent.is_file():
                raise FileExistsError("Existing output has no matching publication checkpoint; preserve it and choose a new output")
            receipt = json.loads(intent.read_text(encoding="utf-8"))
            if (any(receipt.get(k) != v for k, v in identity.items())
                    or receipt["output_sha256"] != _hash(output, cancel)):
                raise ValueError("Existing output differs from its publication checkpoint; preserve it and choose a new output")
            if not _receipt_path(output).exists():
                _publish_receipt(output, receipt)
            verified = verify_conversion(source, output, cancel=cancel)
            progress(output, status="converted", rows=verified["output_rows"],
                     total_rows=verified["output_rows"], engine_read_verified=verified["engine_read_verified"])
            return verified
        part = directory / "transitions.part"
        if saved and not part.is_file():
            raise ValueError("Checkpoint data file is missing; choose a new output")
        count, decoys = checkpoint["rows"], checkpoint["decoys"]
        _space(reader, output, completed=count)
        try:
            with part.open("r+b" if saved else "w+b") as stream:
                summary = hashlib.sha256()   # digest of every byte written, so the file need not be re-derived
                if saved:
                    _digest_prefix(stream, checkpoint["offset"], summary)
                stream.seek(checkpoint["offset"])
                part.check_fd(stream.fileno())
                stream.truncate()
                if not saved:
                    header = _header(columns)
                    stream.write(header)
                    summary.update(header)
                group_rows = group_bytes = 0
                for batch in _batches(reader, count):
                    _check(cancel)
                    _space(reader, output, completed=count)
                    transitions = _transitions(batch, columns, unit, count)
                    if transitions.error is not None:
                        raise transitions.error
                    blob = transitions.blob()
                    stream.write(blob)
                    stream.write(b"\n")
                    summary.update(blob)
                    summary.update(b"\n")
                    count += transitions.rows
                    decoys += transitions.decoys
                    group_rows += transitions.rows
                    group_bytes += len(blob) + 1
                    db.executemany("INSERT OR IGNORE INTO precursors VALUES (?)", transitions.distinct_keys())
                    # A checkpoint covers one batch of rows or one batch of output bytes.
                    if group_rows < _BATCH_ROWS and group_bytes < _BATCH_BYTES and count < reader.metadata.num_rows:
                        continue
                    group_rows = group_bytes = 0
                    stream.flush()
                    os.fsync(stream.fileno())
                    pending = {**checkpoint, "rows": count, "decoys": decoys, "offset": stream.tell()}
                    with db:   # commits the group's ledger rows together with the checkpoint
                        db.execute("INSERT OR REPLACE INTO state VALUES ('checkpoint', ?)", (json.dumps(pending),))
                    # Publish the in-memory checkpoint only after its transaction
                    # succeeds; failed writes must advertise the durable offset.
                    checkpoint = pending
                    report = {"status": "converting", "rows": count, "total_rows": reader.metadata.num_rows,
                              "resumable": True}
                    progress(output, **report)
                    if on_progress:
                        on_progress(report)
                written = (summary.hexdigest(), stream.tell())
            if count == 0 or count != reader.metadata.num_rows or _hash(source, cancel) != source_sha:
                raise ValueError("The source changed or its transition count is empty/inconsistent")
            precursors = db.execute("SELECT count(*) FROM precursors").fetchone()[0]
            receipt = {**identity, "output_sha256": _hash(part, cancel),
                       "source_rows": count, "output_rows": count,
                       "source_precursors": precursors, "output_precursors": precursors,
                       "precursor_count_basis": "modified peptide, charge, decoy flag (if present)",
                       "decoy_rows": decoys if "Decoy" in columns.values() else None,
                       "protein_annotation": _protein_annotation(columns),
                       "output_rt_unit": unit, "rt_sample": rt_sample,
                       **({"rt_unit_assumption": assumption} if assumption else {}),
                       "row_mapping": "output data row N = source row N (1-based)",
                       **_engine_read_not_run(output)}
            progress(output, status="verifying", rows=count, total_rows=count, resumable=True)
            _verify_data(source, output, receipt, cancel=cancel, data=part, written=written)
            # The durable intent lets resume finish either side of publication.
            # Moving a verified file avoids exposing a partly copied final TSV.
            _durable_json(intent, receipt)
            _plain_file(part)
            directory.publish(part.name, directory.output_parent / output.name)
            _publish_receipt(output, receipt)
            progress(output, status="converted", rows=count, total_rows=count, engine_read_verified=False)
            return receipt
        except BaseException as exc:
            # Published files are complete and retained. Resume verifies the
            # durable intent instead of discarding or replacing a destination.
            try:
                progress(output, status="cancelled" if isinstance(exc, ConversionCancelled) else "failed",
                         stop_reason=stop_reason(exc), rows=checkpoint["rows"], error=str(exc), resumable=True)
            except (OSError, ValueError, sqlite3.Error, MemoryError):
                pass
            raise


def verify_conversion(source: Path, output: Path, *, cancel=None) -> dict:
    source, output = Path(source).resolve(), _output_path(output)
    receipt = json.loads(_receipt_path(output).read_text(encoding="utf-8"))
    receipt.update(_engine_read_not_run(output))
    receipt.pop("engine_read", None)
    return _verify_data(source, output, receipt, cancel=cancel)


def _digest_prefix(stream, size, digest):
    """Feed the first ``size`` bytes of an existing partial output into ``digest``."""
    stream.seek(0)
    remaining = size
    while remaining:
        chunk = stream.read(min(remaining, 1024 * 1024))
        if not chunk:
            raise ValueError("Checkpoint data file is shorter than its checkpoint; choose a new output")
        digest.update(chunk)
        remaining -= len(chunk)


def _verify_data(source, output, receipt, *, cancel=None, data=None, written=None):
    """Full re-derivation from the source, or, with ``written=(sha256, size)`` taken while the
    file was being written, a check that the stored bytes are the bytes that were produced.
    The source was hashed before and after the write, and rows, decoys and distinct precursors
    were counted from the same transitions that were written."""
    data = data or output
    if written is not None:
        if receipt["output_sha256"] != written[0] or data.lstat().st_size != written[1]:
            raise ValueError("Conversion output differs from what was written")
        return {"verified": True, **receipt}
    if (receipt["source"] != str(source) or receipt["output"] != str(output)
            or receipt["source_rt_unit"] != receipt["output_rt_unit"]
            or receipt["source_sha256"] != _hash(source, cancel) or receipt["output_sha256"] != _hash(data, cancel)):
        raise ValueError("Conversion source, output, units or content digest differs")
    reader, columns, unit, _, _ = _reader(source, receipt["source_rt_unit"], receipt.get("rt_basis", ""), cancel=cancel,
                                          mapping=receipt["column_mapping"])
    if columns != receipt["column_mapping"]:
        raise ValueError("Source column mapping differs")
    count = decoys = 0
    # Readers of the verified TSV in this process keep the same bounded field limit.
    csv.field_size_limit(_FIELD_BYTES)
    with Directory(output.parent) as parent, parent.temporary(".transition-verify-") as distinct:
        with closing(_connect(distinct / "distinct.sqlite3")) as db, db, data.open("rb") as stream:
            records = _Records(stream)
            header = records.record()
            if header is None or header.decode("utf-8").split("\t") != list(columns.values()):
                raise ValueError("Output columns differ")
            for batch in _batches(reader):
                _check(cancel)
                transitions = _transitions(batch, columns, unit, count)
                actual = records.rows(transitions.rows)
                if len(actual) < transitions.rows or (actual and transitions.blob() != b"\n".join(actual)):
                    _differing(actual, transitions, count)
                if transitions.error is not None:
                    raise transitions.error
                count += transitions.rows
                decoys += transitions.decoys
                db.executemany("INSERT OR IGNORE INTO precursors VALUES (?)", transitions.distinct_keys())
            if records.rows(1):
                raise ValueError("Output has extra transitions")
            precursors = db.execute("SELECT count(*) FROM precursors").fetchone()[0]
    if (count != receipt["source_rows"] or count != receipt["output_rows"]
            or precursors != receipt["source_precursors"] or precursors != receipt["output_precursors"]
            or (decoys if "Decoy" in columns.values() else None) != receipt["decoy_rows"]):
        raise ValueError("Transition, precursor or decoy counts differ")
    return {"verified": True, **receipt}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rt-unit", choices=RT_UNITS)
    parser.add_argument("--rt-basis", default="")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--engine-log", type=Path, help="engine log to check against the receipt of an existing output")
    args = parser.parse_args()
    try:
        if args.engine_log:
            print(json.dumps(check_engine_read(args.output, args.engine_log.read_text(encoding="utf-8", errors="replace")),
                             ensure_ascii=False))
            return
        result = (verify_conversion(args.source, args.output) if args.verify else
                  convert_library(args.source, args.output, rt_unit=args.rt_unit,
                                  rt_basis=args.rt_basis, resume=args.resume))
    except Exception as exc:
        # convert_library reports failures only after it owns the state.
        # A declined CLI attempt must preserve an existing conversion's state.
        print(str(exc), file=sys.stderr)
        raise SystemExit(STOP_EXIT_CODES.get(stop_reason(exc), 1))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
