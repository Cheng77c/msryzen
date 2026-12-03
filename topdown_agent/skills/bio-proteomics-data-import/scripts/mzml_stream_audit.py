#!/usr/bin/env python3
"""Stream-audit mzML files with bounded memory and binary array verification.

    python mzml_stream_audit.py run1.mzML [run2.mzML ...] [--out-tsv audit.tsv] [--out-json audit.json]

Checks container readability, XML stream completeness (<mzML> / <indexedmzML>),
MS-level counts across all MS levels (MS:1000511), retention-time unit attributes
on MS:1000016 (UO:0000031 minute / UO:0000010 second), precursor/isolation window
statistics, and base64/zlib/IEEE binary peak decoding without loading the DOM.

Exits non-zero whenever any input fails I/O, is not valid mzML, has a truncated
or corrupt XML stream, or records binary decode errors (unless --allow-errors).

Standard library only.
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import os
import struct
import sys
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path

#: PSI-MS compression & encoding accessions handled without treating as IEEE floats.
NUMPRESS_ACCESSIONS = frozenset({
    "MS:1002312",  # MS-Numpress linear prediction compression
    "MS:1002313",  # MS-Numpress positive integer compression
    "MS:1002314",  # MS-Numpress short logged float compression
    "MS:1002746",  # MS-Numpress linear prediction + zlib
    "MS:1002747",  # MS-Numpress positive integer + zlib
    "MS:1002748",  # MS-Numpress short logged float + zlib
})

IEEE_TYPES: dict[str, tuple[int, str]] = {
    "MS:1000523": (8, "d"),  # 64-bit float
    "MS:1000521": (4, "f"),  # 32-bit float
    "MS:1000522": (8, "q"),  # 64-bit integer
    "MS:1000519": (4, "i"),  # 32-bit integer
}

PEAK_ARRAY_ACCESSIONS = frozenset({"MS:1000514", "MS:1000515"})
DEFAULT_MAX_PRECURSORS = 200_000
DEFAULT_MAX_WINDOWS = 10_000
MAX_ERROR_EXAMPLES = 5


class _HashingReader:
    """File reader wrapper computing SHA-256 while streaming bytes to iterparse."""

    def __init__(self, fh) -> None:
        self._fh = fh
        self._hash = hashlib.sha256()

    def read(self, size: int = -1) -> bytes:
        chunk = self._fh.read(size)
        if chunk:
            self._hash.update(chunk)
        return chunk

    def hexdigest(self) -> str:
        return self._hash.hexdigest()


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _iter_cv_params(node: ET.Element, param_groups: dict[str, list[dict[str, str]]]):
    for child in node.iter():
        tag = _local_tag(child.tag)
        if tag == "cvParam":
            yield child.attrib
        elif tag == "referenceableParamGroupRef":
            yield from param_groups.get(child.attrib.get("ref", ""), ())


def _parse_nonneg_int(
    raw: str | None, default: int | None = None
) -> tuple[int | None, str | None]:
    if raw is None or raw == "":
        return default, None
    try:
        value = int(raw)
    except ValueError:
        return None, f"invalid integer length {raw!r}"
    if value < 0:
        return None, f"negative array length {value}"
    return value, None


def _validate_binary_array(
    arr: ET.Element,
    default_len: int | None,
    param_groups: dict[str, list[dict[str, str]]],
) -> str | None:
    """Validate base64, zlib decompression, and packed IEEE byte counts for one array."""
    accs = {p.get("accession", "") for p in _iter_cv_params(arr, param_groups)}
    is_peak_array = bool(accs & PEAK_ARRAY_ACCESSIONS)

    length_attr = arr.attrib.get("arrayLength")
    expected_len, len_err = _parse_nonneg_int(length_attr, default_len)
    if len_err is not None:
        return len_err

    binary_el = next((c for c in arr if _local_tag(c.tag) == "binary"), None)
    b64_text = "".join((binary_el.text or "").split()) if binary_el is not None else ""

    if not b64_text:
        if expected_len is not None and expected_len > 0 and is_peak_array:
            return f"empty <binary> payload for expected length {expected_len}"
        return None

    try:
        raw = base64.b64decode(b64_text, validate=True)
    except Exception as exc:
        return f"invalid base64 payload: {exc}"

    if "MS:1000574" in accs:
        try:
            raw = zlib.decompress(raw)
        except zlib.error as exc:
            return f"zlib decompression failed: {exc}"

    if accs & NUMPRESS_ACCESSIONS:
        return None

    fmt_spec = next((IEEE_TYPES[a] for a in IEEE_TYPES if a in accs), None)
    if fmt_spec is None:
        return None

    width, fmt = fmt_spec
    if len(raw) % width != 0:
        return f"byte length {len(raw)} not divisible by element width {width}"

    actual_len = len(raw) // width
    if expected_len is not None and actual_len != expected_len:
        return f"decoded length {actual_len} != expected {expected_len}"

    if raw:
        try:
            struct.unpack(f"<{actual_len}{fmt}", raw)
        except struct.error as exc:
            return f"struct unpack failed: {exc}"
    return None


def _rt_unit_from_cv(param: dict[str, str]) -> str:
    u_acc = param.get("unitAccession", "")
    u_name = (param.get("unitName") or "").lower()
    if u_acc == "UO:0000031" or u_name == "minute":
        return "minute"
    if u_acc == "UO:0000010" or u_name == "second":
        return "second"
    return "unspecified"


def _record_spectrum(
    elem: ET.Element,
    param_groups: dict[str, list[dict[str, str]]],
    state: dict,
    *,
    max_tracked_precursors: int,
    max_tracked_windows: int,
) -> None:
    state["spectra_total"] += 1
    spec_id = elem.attrib.get("id") or f"index={elem.attrib.get('index', state['spectra_total'] - 1)}"

    ms_level = "unknown"
    for p in _iter_cv_params(elem, param_groups):
        acc = p.get("accession")
        if acc == "MS:1000511" and p.get("value"):
            ms_level = p["value"]
            break
    ms_counts: dict[str, int] = state["ms_level_counts"]
    ms_counts[ms_level] = ms_counts.get(ms_level, 0) + 1

    # Retention time lives inside scanList/scan; attributes live on the same MS:1000016 cvParam.
    for scan in elem.iter():
        stag = _local_tag(scan.tag)
        if stag == "cvParam" and scan.attrib.get("accession") == "MS:1000016":
            unit = _rt_unit_from_cv(scan.attrib)
            state["rt_units"].add(unit)
            if unit in ("minute", "second") and "value" in scan.attrib:
                try:
                    rt_val = float(scan.attrib["value"])
                    rt_min = rt_val / 60.0 if unit == "second" else rt_val
                    if state["rt_min_raw"] is None or rt_min < state["rt_min_raw"]:
                        state["rt_min_raw"] = rt_min
                    if state["rt_max_raw"] is None or rt_min > state["rt_max_raw"]:
                        state["rt_max_raw"] = rt_min
                except ValueError:
                    pass
        elif stag == "isolationWindow":
            lower = upper = None
            for wp in _iter_cv_params(scan, param_groups):
                wacc = wp.get("accession")
                if wacc == "MS:1000828" and "value" in wp:
                    try:
                        lower = float(wp["value"])
                    except ValueError:
                        pass
                elif wacc == "MS:1000829" and "value" in wp:
                    try:
                        upper = float(wp["value"])
                    except ValueError:
                        pass
            if lower is not None and upper is not None:
                width_key = f"{round(lower + upper, 4)}"
                widths: dict[str, int] = state["isolation_window_widths"]
                if width_key in widths or len(widths) < max_tracked_windows:
                    widths[width_key] = widths.get(width_key, 0) + 1
                else:
                    state["windows_truncated"] = True
        elif stag == "selectedIon":
            for sp in _iter_cv_params(scan, param_groups):
                if sp.get("accession") == "MS:1000744" and "value" in sp:
                    try:
                        mz_key = round(float(sp["value"]), 2)
                        state["precursor_count"] += 1
                        pset: set[float] = state["precursors"]
                        if len(pset) < max_tracked_precursors:
                            pset.add(mz_key)
                        else:
                            state["precursors_truncated"] = True
                    except ValueError:
                        pass

    default_len, def_err = _parse_nonneg_int(elem.attrib.get("defaultArrayLength"), None)
    if def_err is not None:
        state["binary_decode_errors"] += 1
        if len(state["error_examples"]) < MAX_ERROR_EXAMPLES:
            state["error_examples"].append(f"{spec_id}: defaultArrayLength {def_err}")
        default_len = None

    for arr in elem.iter():
        if _local_tag(arr.tag) != "binaryDataArray":
            continue
        state["binary_arrays_checked"] += 1
        err = _validate_binary_array(arr, default_len, param_groups)
        if err is not None:
            state["binary_decode_errors"] += 1
            if len(state["error_examples"]) < MAX_ERROR_EXAMPLES:
                state["error_examples"].append(f"{spec_id}: {err}")


def _finalize_result(
    file_path: Path,
    size_bytes: int,
    sha256: str,
    state: dict,
    stream_status: str,
    error: str,
) -> dict:
    rt_units: set[str] = state["rt_units"]
    if len(rt_units) == 1:
        rt_unit = next(iter(rt_units))
    elif rt_units:
        rt_unit = "mixed"
    else:
        rt_unit = "unspecified"

    valid_rt = rt_unit in ("minute", "second") and state["rt_min_raw"] is not None
    ms_counts: dict[str, int] = state["ms_level_counts"]
    ms1_count = ms_counts.get("1", 0)
    ms2_count = ms_counts.get("2", 0)

    if stream_status == "ok" and state["binary_decode_errors"] > 0:
        stream_status = "decode_error"
        examples = "; ".join(state["error_examples"])
        error = f"{state['binary_decode_errors']} binary decode error(s): {examples}"

    return {
        "file": file_path.name,
        "path": str(file_path),
        "size_bytes": size_bytes,
        "sha256": sha256,
        "stream_status": stream_status,
        "spectra_total": state["spectra_total"],
        "declared_spectrum_count": state["declared_spectrum_count"],
        "ms1_count": ms1_count,
        "ms2_count": ms2_count,
        "ms_level_counts": ms_counts,
        "rt_unit": rt_unit,
        "rt_min_minutes": state["rt_min_raw"] if valid_rt else None,
        "rt_max_minutes": state["rt_max_raw"] if valid_rt else None,
        "precursor_count": state["precursor_count"],
        "distinct_precursor_targets": len(state["precursors"]),
        "distinct_precursors_truncated": state["precursors_truncated"],
        "isolation_window_widths": state["isolation_window_widths"],
        "binary_arrays_checked": state["binary_arrays_checked"],
        "binary_decode_errors": state["binary_decode_errors"],
        "error_examples": state["error_examples"],
        "error": error,
    }


def audit_mzml_file(
    path: str | Path,
    *,
    max_tracked_precursors: int = DEFAULT_MAX_PRECURSORS,
    max_tracked_windows: int = DEFAULT_MAX_WINDOWS,
) -> dict:
    """Stream-parse one mzML file with O(1) DOM memory and return an audit record."""
    file_path = Path(path)
    state: dict = {
        "spectra_total": 0,
        "declared_spectrum_count": None,
        "ms_level_counts": {},
        "rt_units": set(),
        "rt_min_raw": None,
        "rt_max_raw": None,
        "precursor_count": 0,
        "precursors": set(),
        "precursors_truncated": False,
        "isolation_window_widths": {},
        "windows_truncated": False,
        "binary_arrays_checked": 0,
        "binary_decode_errors": 0,
        "error_examples": [],
    }

    try:
        size_bytes = file_path.stat().st_size
    except OSError as exc:
        return _finalize_result(file_path, 0, "", state, "io_error", str(exc))

    param_groups: dict[str, list[dict[str, str]]] = {}
    stack: list[ET.Element] = []
    saw_mzml = False
    sha256 = ""

    try:
        with file_path.open("rb") as raw_fh:
            reader = _HashingReader(raw_fh)
            for event, elem in ET.iterparse(reader, events=("start", "end")):
                if event == "start":
                    stack.append(elem)
                    tag = _local_tag(elem.tag)
                    if tag == "mzML":
                        saw_mzml = True
                    elif tag == "spectrumList" and "count" in elem.attrib:
                        decl, _ = _parse_nonneg_int(elem.attrib.get("count"), None)
                        if decl is not None:
                            state["declared_spectrum_count"] = decl
                    continue

                if stack:
                    stack.pop()
                parent = stack[-1] if stack else None
                tag = _local_tag(elem.tag)

                if tag == "referenceableParamGroup":
                    gid = elem.attrib.get("id", "")
                    if gid:
                        param_groups[gid] = [
                            dict(c.attrib) for c in elem if _local_tag(c.tag) == "cvParam"
                        ]
                elif tag == "spectrum":
                    _record_spectrum(
                        elem,
                        param_groups,
                        state,
                        max_tracked_precursors=max_tracked_precursors,
                        max_tracked_windows=max_tracked_windows,
                    )

                if tag in ("spectrum", "chromatogram", "referenceableParamGroup", "offset"):
                    elem.clear()
                    if parent is not None:
                        try:
                            parent.remove(elem)
                        except ValueError:
                            pass

            sha256 = reader.hexdigest()
    except ET.ParseError as exc:
        msg = f"XML parse error after {state['spectra_total']} spectra: {exc}"
        return _finalize_result(file_path, size_bytes, sha256, state, "incomplete_xml", msg)
    except OSError as exc:
        return _finalize_result(file_path, size_bytes, sha256, state, "io_error", str(exc))

    if not saw_mzml:
        return _finalize_result(
            file_path, size_bytes, sha256, state, "invalid_mzml", "Root <mzML> element not found"
        )

    return _finalize_result(file_path, size_bytes, sha256, state, "ok", "")


TSV_FIELDS = (
    "file",
    "path",
    "size_bytes",
    "sha256",
    "stream_status",
    "spectra_total",
    "declared_spectrum_count",
    "ms1_count",
    "ms2_count",
    "ms_level_counts",
    "rt_unit",
    "rt_min_minutes",
    "rt_max_minutes",
    "precursor_count",
    "distinct_precursor_targets",
    "isolation_window_widths",
    "binary_arrays_checked",
    "binary_decode_errors",
    "error",
)


def _write_tsv(records: list[dict], dest) -> None:
    writer = csv.DictWriter(dest, fieldnames=TSV_FIELDS, delimiter="\t", lineterminator="\n")
    writer.writeheader()
    for rec in records:
        row = {k: rec.get(k, "") for k in TSV_FIELDS}
        row["ms_level_counts"] = json.dumps(rec["ms_level_counts"], sort_keys=True)
        row["isolation_window_widths"] = json.dumps(rec["isolation_window_widths"], sort_keys=True)
        writer.writerow(row)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="mzml_stream_audit.py",
        description="Stream-audit mzML container integrity, MS levels, RT units, and binary peak arrays.",
    )
    parser.add_argument("inputs", nargs="+", help="One or more mzML file paths to audit.")
    parser.add_argument("--out-tsv", help="Optional path to write a multi-file TSV summary table.")
    parser.add_argument("--out-json", help="Optional path to write full JSON audit records.")
    parser.add_argument(
        "--format",
        choices=("json", "tsv"),
        default="json",
        help="Stdout summary format (default: json).",
    )
    parser.add_argument(
        "--allow-errors",
        action="store_true",
        help="Return exit code 0 even if incomplete XML or binary decode errors are observed.",
    )
    args = parser.parse_args(argv)

    records = [audit_mzml_file(p) for p in args.inputs]

    if args.out_tsv:
        out_tsv = Path(args.out_tsv)
        out_tsv.parent.mkdir(parents=True, exist_ok=True)
        with out_tsv.open("w", newline="", encoding="utf-8") as fh:
            _write_tsv(records, fh)

    if args.out_json:
        out_json = Path(args.out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")

    if args.format == "tsv":
        _write_tsv(records, sys.stdout)
    else:
        sys.stdout.write(json.dumps(records, indent=2) + "\n")

    failures = [r for r in records if r["stream_status"] != "ok"]
    for rec in failures:
        sys.stderr.write(
            f"[mzml_stream_audit] {rec['file']}: status={rec['stream_status']} error={rec['error']}\n"
        )

    if failures and not args.allow_errors:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
