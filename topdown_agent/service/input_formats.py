"""Input support belongs to an adapter/version, separately from program availability."""
import codecs
import csv
import errno
import io
import os
from pathlib import Path
import re
import shlex
from typing import Any

from . import beneath_read
from .hookkit import DIANN_LIB_FRAGMENT_MZ_COLS

DIANN_LIBRARY_EXTENSIONS = (".tsv", ".csv", ".txt", ".xls", ".speclib")
CONVERSION_COMMAND = "python -m topdown_agent.service.library_conversion"
CONVERSION_CALL = ("convert_library(action='start', source_path=SOURCE, output_path=NEW_TSV, "
                   "rt_unit=UNIT, rt_basis=EVIDENCE)")
CONVERSION_FIRST = "Recommended first step: "
_TEXT_SAMPLE_BYTES = 8192
_METADATA_BYTES = 8 * 1024 * 1024
_PEPTIDE_COLS = frozenset({
    "modifiedpeptide", "modifiedpeptidesequence", "modifiedsequence",
    "labeledsequence", "fullunimodpeptidename", "modificationsequence",
})


def declares_no_parquet(version: str) -> bool:
    """Engine builds declared not to read Parquet libraries, however the build spells itself."""
    compact = re.sub(r"[^a-z0-9]", "", str(version).casefold()).replace("beta", "b")
    return compact in {"182b8", "1818"}


def diann_library_paths(params: dict) -> list[Path]:
    paths = [Path(str(params["library_path"]))] if params.get("library_path") else []
    args = shlex.split(str(params.get("extra_cmdline") or ""))
    for i, arg in enumerate(args):
        if arg == "--lib" and i + 1 < len(args):
            paths.append(Path(args[i + 1]))
        elif arg.startswith("--lib="):
            paths.append(Path(arg.split("=", 1)[1]))
    return list(dict.fromkeys(paths))


def _dia_engine_label() -> str:
    from topdown_agent.service.role_labels import dia_engine_label

    return dia_engine_label()


def reads_diann_library(spec: Any) -> bool:
    """Whether one of the tool's params names a DIA spectral library (``file_format``)."""
    return any(fp.format == "diann_library" for fp in getattr(spec, "file_params", ()))


def input_compatibility(spec: Any, version: str | None = None) -> dict:
    out = {"adapter_version": spec.version, "program_version": version or spec.version,
           "spectra_extensions": list(spec.supported_input_extensions),
           "availability_scope": "Program availability; each input still requires validation."}
    if reads_diann_library(spec):
        out["library"] = {
            "supported_extensions": list(DIANN_LIBRARY_EXTENSIONS),
            "validated_adapter_versions": ["1.8.2-beta8"],
            "native_parquet": False,
            "reason": "Native Parquet reading is not validated by this adapter; the installed engine determines compatibility.",
            "format_policy": "advisory",
            "content_check": "Bounded text sampling and readable Parquet metadata provide hints only; no format observation blocks execution. Native .speclib and text with any filename extension remain eligible. Conversion is suggested only for confirmed Parquet with a declared unsupported engine version.",
            "conversion": CONVERSION_CALL,
            "conversion_tool": "convert_library",
            "conversion_units": ["minutes", "seconds", "irt"],
            "conversion_unit_evidence": "Use schema/field metadata or cite producer documentation/acquisition checks in rt_basis; omit rt_unit when metadata declares it. Conversion preserves RT values without rescaling: physical minutes/seconds require all RT rows to be nonnegative; when no unit is declared, the refusal reports measured minimum, maximum and negative share of a sample; more than 1% sampled negative values physically exclude seconds or minutes and allow declaring rt_unit='irt' citing those sampled negative statistics (and any available calibration/producer notes) in rt_basis while noting missing metadata, whereas sporadic (<=1%) negative outliers or nonnegative values alone require upstream cleaning or external producer/calibration documentation.",
            "conversion_validation": f"Wait for the conversion with convert_library(action='status', output_path=NEW_TSV, wait_s=600), which returns as soon as the task finishes, or do other work meanwhile and check later. Continue once status is converted. engine_read_verified=false: conversion verifies data only. Set the {_dia_engine_label()} workflow step library_path=NEW_TSV with edit_workflow, then run_workflow(action='start', scope='single', step_id=DIANN_STEP_ID, datasets=AUTHORIZED_SPECTRA, wait=true). Confirm a positive loaded precursor count in the node log and successful terminal execution.",
        }
    return out


def _parquet_metadata(stream, head: bytes, size: int) -> str | None:
    """Return None only after parsing metadata; never read column data."""
    if not head.startswith(b"PAR1"):
        return "file header is absent"
    if size < 12:
        return "file is incomplete"
    stream.seek(-8, 2)
    footer = stream.read(8)
    length = int.from_bytes(footer[:4], "little")
    if footer[4:] != b"PAR1" or not 0 < length <= size - 12:
        return "footer is missing or its metadata length is inconsistent"
    if length > _METADATA_BYTES:
        return "metadata exceeds the 8 MiB inspection limit"
    stream.seek(-8 - length, 2)
    metadata = stream.read(length)
    try:
        import pyarrow.parquet as pq
        # Metadata offsets need not be followed to parse the footer. Give the
        # reader only this bounded envelope, so it cannot read data pages.
        pq.ParquetFile(
            io.BytesIO(b"PAR1" + metadata + footer),
            thrift_string_size_limit=_METADATA_BYTES,
            thrift_container_size_limit=_METADATA_BYTES,
        ).metadata
    except (ImportError, OSError, ValueError, NotImplementedError) as exc:
        return str(exc)
    return None


def _text_library(head: bytes, complete: bool) -> None:
    text = codecs.getincrementaldecoder("utf-8-sig")().decode(head, final=complete)
    first_line = text.splitlines()[0] if text else ""
    reader = csv.reader(io.StringIO(text), delimiter="\t" if "\t" in first_line else ",", strict=True)
    header = next(reader, [])
    row = next(reader, None)
    for cells in (header, row or []):
        if any(ord(char) < 32 and char not in "\t\r\n" for cell in cells for char in cell):
            raise ValueError("text contains binary control bytes")
    cols = {re.sub(r"[^a-z0-9]", "", c.lower()) for c in header}
    if not cols & DIANN_LIB_FRAGMENT_MZ_COLS:
        hint = "" if cols & _PEPTIDE_COLS else " and a modified-peptide column"
        raise ValueError(
            f"header is missing a fragment m/z column (e.g. ProductMz){hint}")
    if row is not None and len(row) != len(header):
        raise ValueError("first data row has a different column count from the header")


def _unconfirmed_note(version: str, name: str, detail: object) -> str:
    return (
        f"{_dia_engine_label()} {version}: library format is not confirmed for '{name}': "
        f"{detail}. The engine determines compatibility."
    )


def validate_diann_library_format(
    path: Path,
    version: str = "1.8.2-beta8",
    *,
    workspace_root: str | os.PathLike[str] | None = None,
) -> str | None:
    """Observe a bounded sample and return an advisory, never a format refusal."""
    fd, err, kind, eno = beneath_read.open_regular_fd_ex(path, workspace_root=workspace_root)
    if fd is None:
        if kind == "io_error" and eno == errno.ENOENT:
            return None  # A template may refer to an output not made yet.
        return _unconfirmed_note(version, path.name, err or "unreadable file")
    try:
        with os.fdopen(fd, "rb") as stream:
            head = stream.read(_TEXT_SAMPLE_BYTES)
            size = stream.seek(0, 2)
            parquet_error = _parquet_metadata(stream, head, size)
    except OSError as exc:
        return _unconfirmed_note(version, path.name, exc)
    if parquet_error is None:
        observed = f"{_dia_engine_label()} {version}: Parquet metadata was read from '{path.name}'. "
        if declares_no_parquet(version):
            return (
                CONVERSION_FIRST + "Convert with " + CONVERSION_CALL + "; then verify conversion data and set the workflow library_path to the TSV. "
                + observed + "This engine version does not support native Parquet spectral libraries. "
                "Check the source receipt and counts; engine_read_verified remains false; verify engine input separately through run_workflow. "
                "This hint does not block execution.")
        return observed + "Native Parquet reading is not validated for this engine version; the engine determines compatibility."
    try:
        _text_library(head, size <= len(head))
    except (UnicodeError, csv.Error, ValueError) as exc:
        return (
            f"{_dia_engine_label()} {version}: library format is not confirmed for '{path.name}' by the bounded sample "
            f"(Parquet metadata: {parquet_error}; text table: {exc}). "
            "This does not establish that the input is unreadable; the engine determines compatibility.")
    return None


def diann_library_warnings(inputs: tuple[Path, ...], params: dict, version: str) -> tuple[str, ...]:
    ws_root = params.get("_workspace_root") if isinstance(params, dict) else None
    try:
        paths = diann_library_paths(params)
    except ValueError:
        paths = [Path(str(params["library_path"]))] if params.get("library_path") else []
    paths.extend(p for p in inputs if p.suffix.lower() == ".tsv" and "library" in p.name.lower())
    return tuple(note for path in dict.fromkeys(paths)
                 if (note := validate_diann_library_format(path, version, workspace_root=ws_root)))
