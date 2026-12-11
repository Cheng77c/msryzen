"""Wrapper script for DIA-Umpire SE (run.form: wrapper)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import script_io

_UMPIRE_WINDOW_BLOCK = re.compile(
    r"==window setting begin[ \t]*\r?\n(.*?)==window setting end[ \t]*(?:\r?\n|$)",
    re.S,
)
_MAX_UMPIRE_WINDOWS = 1000
_DEFAULT_BATMASS_REL = "fragpipe-24.0/tools/batmass-io-1.36.5.jar"
_UNCONFIGURED = "未配置"

_ID = re.compile(rb'\bid="([^"]*)"')
_SPECTRUM_TAG = re.compile(rb"<spectrum\b[^>]*>")
_INDEX_ATTR = re.compile(rb'(\bindex=")(\d+)(")')
_SCAN = re.compile(rb"\bscan=(\d+)")
_REF = re.compile(rb'spectrumRef="[^"]*"')
_XSCAN_TAG = re.compile(rb"<scan\s[^>]*>")
_XNUM = re.compile(rb'\bnum="(\d+)"')
_OPENER = re.compile(rb"<(spectrum|chromatogram)[\s>]")
_MZML_HEADER = (
    b'<?xml version="1.0" encoding="utf-8"?>\n'
    b'<indexedmzML xmlns="http://psi.hupo.org/ms/mzml" '
    b'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
    b'xsi:schemaLocation="http://psi.hupo.org/ms/mzml '
    b'http://psidev.info/files/ms/mzML/xsd/mzML1.1.2_idx.xsd">\n'
)


class WrapperError(ValueError):
    """Refusal raised before launching DIA-Umpire; exits 1 and surfaces as an execution failure."""


class InputRefused(WrapperError):
    """The inputs cannot be run; reported to the platform as InputError."""

    error_type = "InputError"


class ParamRefused(WrapperError):
    """A parameter value cannot be run; reported to the platform as ParamError."""

    error_type = "ParamError"


def _parse_extra_params(extra: Any) -> dict[str, str]:
    text = str(extra or "").strip()
    if not text:
        return {}
    out: dict[str, str] = {}
    for raw in re.split(r"[\n;]+", text):
        item = raw.strip()
        if not item or item.startswith("#"):
            continue
        if "=" not in item:
            raise ParamRefused(f"extra_params entry must be 'key = value', got: {item!r}")
        key, value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ParamRefused(f"extra_params entry has an empty key: {item!r}")
        out[key] = value.strip()
    return out


def _merge_config_lines(lines: list[str], extra: Any) -> list[str]:
    entries = _parse_extra_params(extra)
    if not entries:
        return lines
    out = list(lines)
    for key, value in entries.items():
        for idx, line in enumerate(out):
            if "=" in line and line.split("=", 1)[0].strip() == key:
                out[idx] = f"{key} = {value}"
                break
        else:
            out.append(f"{key} = {value}")
    return out


def _parse_window_row(row: str) -> str:
    parts = row.split()
    try:
        lo, hi = float(parts[0]), float(parts[1])
        ok = len(parts) == 2 and 0 < lo < hi
    except (ValueError, IndexError):
        ok = False
    if not ok:
        raise ParamRefused(
            "extra_params: window row must be 'start end' (two increasing "
            f"m/z values separated by a tab), got: {row!r}",
        )
    return f"{parts[0]}\t{parts[1]}"


def _split_umpire_windows(extra: Any) -> tuple[str, list[str]]:
    text = str(extra or "")
    if "==window setting" not in text:
        return text, []
    match = _UMPIRE_WINDOW_BLOCK.search(text)
    if match is None:
        raise ParamRefused(
            "extra_params: a '==window setting begin' line needs a matching "
            "'==window setting end' line after it, with the window rows between",
        )
    rows = [_parse_window_row(row) for raw in match.group(1).splitlines() if (row := raw.strip())]
    if not rows or len(rows) > _MAX_UMPIRE_WINDOWS:
        raise ParamRefused(
            f"extra_params: the window table needs 1 to {_MAX_UMPIRE_WINDOWS} rows, got {len(rows)}",
        )
    rest = text[: match.start()] + text[match.end() :]
    if "==window setting" in rest:
        raise ParamRefused("extra_params: only one '==window setting' block is allowed")
    return rest, ["==window setting begin", *rows, "==window setting end"]


def _iter_tag_matches(path: Path, tag_re: re.Pattern[bytes], chunk: int = 1 << 20) -> Iterator[bytes]:
    carry = b""
    with path.open("rb") as fh:
        while data := fh.read(chunk):
            buf = carry + data
            end = 0
            for match in tag_re.finditer(buf):
                end = match.end()
                yield match.group(0)
            carry = buf[max(end, len(buf) - 4096) :]


def _scan_numbering(path: Path, chunk: int = 1 << 20) -> tuple[int, int, bool]:
    first = last = count = bare = 0
    ordered = True
    for tag in _iter_tag_matches(path, _SPECTRUM_TAG, chunk):
        ident = _ID.search(tag)
        scan = _SCAN.search(ident.group(1)) if ident else None
        if scan is None:
            bare += 1
            continue
        num = int(scan.group(1))
        if count == 0:
            first = num
        elif num != last + 1:
            ordered = False
        last, count = num, count + 1
    if bare and count:
        raise ValueError(f"{bare} spectra carry no scan number in their id, {count} do")
    return first, count, ordered and (count == 0 or first == 1)


def _mzxml_scan_numbers_ok(path: Path, chunk: int = 1 << 20) -> tuple[int, int, bool]:
    first = last = count = 0
    ordered = True
    for tag in _iter_tag_matches(path, _XSCAN_TAG, chunk):
        num_m = _XNUM.search(tag)
        if num_m is None:
            continue
        num = int(num_m.group(1))
        if count == 0:
            first = num
        elif num != last + 1:
            ordered = False
        last, count = num, count + 1
    return first, count, ordered and (count == 0 or first == 1)


def _renumber_spectrum(block: bytes, num: int) -> bytes:
    match = _SPECTRUM_TAG.search(block)
    if match is None:
        return block
    tag = _ID.sub(lambda g: b'id="' + _SCAN.sub(b"scan=%d" % num, g.group(1)) + b'"', match.group(0), count=1)
    tag = _INDEX_ATTR.sub(lambda g: g.group(1) + b"%d" % (num - 1) + g.group(3), tag, count=1)
    return _REF.sub(b'spectrumRef=""', block[: match.start()] + tag + block[match.end() :])


def _take_mzml_item(buf: bytes, eof: bool, path: Path) -> tuple[list[tuple[str, bytes]], bytes, bool, bool]:
    """Return ``(emitted, remainder, need_more, done)`` for the current mzML buffer."""
    match = _OPENER.search(buf)
    if match is None:
        if eof:
            return ([("other", buf)] if buf else []), b"", False, True
        cut = buf.rfind(b">", 0, max(len(buf) - 16, 0)) + 1
        return ([("other", buf[:cut])] if cut else []), buf[cut:], True, False
    kind = match.group(1).decode()
    close = b"</" + match.group(1) + b">"
    at = buf.find(close, match.end())
    if at >= 0:
        out: list[tuple[str, bytes]] = [("other", buf[: match.start()])] if match.start() else []
        end = at + len(close)
        out.append((kind, buf[match.start() : end]))
        return out, buf[end:], False, False
    if eof:
        raise ValueError(f"{path}: file ends inside a {kind}")
    return [], buf, True, False


def _iter_mzml_elements(path: Path, chunk: int = 1 << 20) -> Iterator[tuple[str, bytes]]:
    buf = b""
    eof = False
    with path.open("rb") as fh:
        while True:
            items, buf, need_more, done = _take_mzml_item(buf, eof, path)
            yield from items
            if done:
                return
            if need_more:
                more = fh.read(chunk)
                eof = not more
                buf += more


def _write_mzml_index(out: Any, digest: Any, offsets: dict[str, list[tuple[bytes, int]]]) -> None:
    def put(data: bytes) -> None:
        out.write(data)
        digest.update(data)

    index_at = out.tell()
    names = [name for name in ("spectrum", "chromatogram") if offsets[name]]
    put(b'<indexList count="%d">\n' % len(names))
    for name in names:
        put(b'  <index name="%s">\n' % name.encode())
        for ident, pos in offsets[name]:
            put(b'    <offset idRef="%s">%d</offset>\n' % (ident, pos))
        put(b"  </index>\n")
    put(b"</indexList>\n")
    put(b"<indexListOffset>%d</indexListOffset>\n" % index_at)
    put(b"<fileChecksum>")
    out.write(digest.hexdigest().encode() + b"</fileChecksum>\n</indexedmzML>\n")


def _consume_other_mzml(data: bytes, in_mzml: bool) -> tuple[bool, bytes | None, bool]:
    if not in_mzml:
        at = re.search(rb"<mzML[\s>]", data)
        if at is None:
            return False, None, False
        in_mzml, data = True, data[at.start() :]
    end = data.find(b"</mzML>")
    if end >= 0:
        return True, data[: end + len(b"</mzML>")] + b"\n", True
    return in_mzml, data, False


def _stream_renumbered_mzml(src: Path, out: Any) -> None:
    offsets: dict[str, list[tuple[bytes, int]]] = {"spectrum": [], "chromatogram": []}
    digest = hashlib.sha1()
    in_mzml = False
    seq = 0

    def put(data: bytes) -> None:
        out.write(data)
        digest.update(data)

    put(_MZML_HEADER)
    for kind, data in _iter_mzml_elements(src):
        if kind == "other":
            in_mzml, chunk_out, finished = _consume_other_mzml(data, in_mzml)
            if chunk_out is not None:
                put(chunk_out)
            if finished:
                break
            continue
        if kind == "spectrum":
            seq += 1
            data = _renumber_spectrum(data, seq)
        ident = _ID.search(data[:4096])
        offsets[kind].append((ident.group(1) if ident else b"", out.tell()))
        put(data)
    _write_mzml_index(out, digest, offsets)


def _prepare_scan_input(mzml: Path, output_dir: Path) -> tuple[Path, str | None]:
    if not mzml.is_file():
        return mzml, None
    suffix = mzml.suffix.lower()
    if suffix == ".mzxml":
        try:
            first, count, ordinary = _mzxml_scan_numbers_ok(mzml)
        except OSError as exc:
            raise InputRefused(f"diaumpire cannot read {mzml.name}: {exc}") from exc
        if not ordinary:
            raise InputRefused(
                f"diaumpire input {mzml.name} has scan numbers that start at {first} or are not "
                f"consecutive ({count} scans); DIA-Umpire reads such a file as empty (0 peak curves). "
                "Convert it to mzML first (the conversion step), then use that file.",
            )
        return mzml, None
    if suffix != ".mzml":
        return mzml, None
    try:
        first, count, ordinary = _scan_numbering(mzml)
        if ordinary:
            return mzml, None
        # Atomic rename replaces the staged entry without mutating a hardlinked upstream file.
        target = script_io.atomic_write_beneath(
            output_dir, mzml.name, lambda out: _stream_renumbered_mzml(mzml, out), replace_symlink=True,
        )
    except (ValueError, OSError) as exc:
        raise InputRefused(
            f"diaumpire cannot read the scan numbers of {mzml.name} and could not "
            f"renumber them (DIA-Umpire needs scans 1..N): {exc}",
        ) from exc
    note = (
        f"diaumpire: scan numbers of the input start at {first} or are not consecutive; "
        f"the {count} spectra were renumbered 1..{count} in the copy given to DIA-Umpire "
        "(the original file is unchanged)."
    )
    return target, note


def _render_params_lines(params: Mapping[str, Any]) -> list[str]:
    bool_str = {True: "true", False: "false"}
    threads = int(v) if (v := params.get("threads")) is not None else 7
    lines = [
        f"Thread = {threads}",
        f"RPmax = {int(params.get('RPmax', 25))}",
        f"RFmax = {int(params.get('RFmax', 500))}",
        f"CorrThreshold = {float(params.get('CorrThreshold', 0.0))}",
        f"DeltaApex = {float(params.get('DeltaApex', 0.2))}",
        f"RTOverlap = {float(params.get('RTOverlap', 0.3))}",
        f"AdjustFragIntensity = {bool_str[bool(params.get('AdjustFragIntensity', True))]}",
        f"BoostComplementaryIon = {bool_str[bool(params.get('BoostComplementaryIon', False))]}",
        f"ExportPrecursorPeak = {bool_str[bool(params.get('ExportPrecursorPeak', False))]}",
        f"SE.MS1PPM = {float(params.get('MS1PPM', 10.0))}",
        f"SE.MS2PPM = {float(params.get('MS2PPM', 20.0))}",
        f"SE.SN = {float(params.get('MS1SN', 1.1))}",
        f"SE.MS2SN = {float(params.get('MS2SN', 1.1))}",
        f"SE.MassDefectFilter = {bool_str[bool(params.get('MassDefectFilter', True))]}",
        f"SE.MassDefectOffset = {float(params.get('MassDefectOffset', 0.1))}",
        f"Q1 = {bool_str[bool(params.get('Q1', True))]}",
        f"Q2 = {bool_str[bool(params.get('Q2', True))]}",
        f"Q3 = {bool_str[bool(params.get('Q3', True))]}",
        f"WindowType = {params.get('WindowType', 'SWATH') or 'SWATH'}",
        f"WindowSize = {int(params.get('WindowSize', 10))}",
        f"SE.Resolution = {int(params.get('Resolution', 60000))}",
        f"SE.EstimateBG = {bool_str[bool(params.get('EstimateBG', False))]}",
        f"SE.MinMSIntensity = {float(params.get('MinMSIntensity', 1.0))}",
        f"SE.MinMSMSIntensity = {float(params.get('MinMSMSIntensity', 1.0))}",
        f"SE.NoMissedScan = {int(params.get('NoMissedScan', 1))}",
        f"SE.MaxCurveRTRange = {float(params.get('MaxCurveRTRange', 2.0))}",
        f"SE.RemoveGroupedPeaks = {bool_str[bool(params.get('RemoveGroupedPeaks', True))]}",
        f"SE.RemoveGroupedPeaksRTOverlap = {float(params.get('RemoveGroupedPeaksRTOverlap', 0.3))}",
        f"SE.RemoveGroupedPeaksCorr = {float(params.get('RemoveGroupedPeaksCorr', 0.3))}",
        f"SE.MinNoPeakCluster = {int(params.get('MinNoPeakCluster', 2))}",
        f"SE.MaxNoPeakCluster = {int(params.get('MaxNoPeakCluster', 4))}",
        f"SE.IsoPattern = {float(params.get('IsoPattern', 0.3))}",
        f"SE.StartCharge = {int(params.get('StartCharge', 1))}",
        f"SE.EndCharge = {int(params.get('EndCharge', 5))}",
        f"SE.MS2StartCharge = {int(params.get('MS2StartCharge', 2))}",
        f"SE.MS2EndCharge = {int(params.get('MS2EndCharge', 5))}",
        f"SE.MinFrag = {int(params.get('MinFrag', 10))}",
        f"SE.StartRT = {float(params.get('StartRT', 0.0))}",
        f"SE.EndRT = {float(params.get('EndRT', 9999.0))}",
        f"SE.MinMZ = {float(params.get('MinMZ', 200.0))}",
        f"SE.MinPrecursorMass = {float(params.get('MinPrecursorMass', 600.0))}",
        f"SE.MaxPrecursorMass = {float(params.get('MaxPrecursorMass', 5000.0))}",
    ]
    extra, windows = _split_umpire_windows(params.get("extra_params"))
    return _merge_config_lines(lines, extra) + windows


def _heap_flag(heap_mb_raw: str | None) -> str:
    # The platform sizes the heap from resources.jvm_heap; guessing here would hide a broken launch.
    text = (heap_mb_raw or "").strip()
    heap_mb = int(text) if text.isdigit() else 0
    if heap_mb <= 0:
        raise WrapperError(
            "diaumpire: MSRYZEN_HEAP_MB (the JVM heap the platform sizes from 'ram_gb') must be "
            f"a positive integer, got {heap_mb_raw!r}",
        )
    if heap_mb >= 1024 and heap_mb % 1024 == 0:
        return f"-Xmx{heap_mb // 1024}G"
    return f"-Xmx{heap_mb}m"


def _build_java_argv(
    ctx: Mapping[str, Any],
    mzml: Path,
    params_path: Path,
    heap_flag: str,
) -> list[str]:
    params = ctx.get("params") or {}
    roots = ctx.get("roots") or {}
    java_exe = str(ctx.get("launcher") or "java")
    binary = str(ctx.get("binary") or "")
    fragpipe_root = roots.get("fragpipe")
    default_batmass = str(Path(fragpipe_root) / _DEFAULT_BATMASS_REL) if fragpipe_root else _UNCONFIGURED
    batmass = str(params.get("batmass_jar_path") or default_batmass)
    return [
        java_exe,
        heap_flag,
        "-cp",
        os.pathsep.join([binary, batmass]),
        "dia_umpire_se.DIA_Umpire_SE",
        str(mzml),
        str(params_path),
    ]


def _run_plan(ctx: Mapping[str, Any], heap_mb_raw: str | None, dry_run_path: str | None) -> int:
    heap_flag = _heap_flag(heap_mb_raw)
    all_inputs = [Path(p) for p in ctx.get("all_inputs") or ()]
    if len(all_inputs) != 1:
        raise InputRefused(f"diaumpire takes exactly 1 mzML input, got {len(all_inputs)}")
    mzml = all_inputs[0]
    if mzml.suffix.lower() not in (".mzml", ".mzxml"):
        raise InputRefused(f"diaumpire input must be .mzML/.mzXML, got {mzml.name}")
    output_dir = Path(str(ctx["output_dir"]))
    mzml, renumbered = _prepare_scan_input(mzml, output_dir)
    try:
        params_text = "\n".join(_render_params_lines(ctx.get("params") or {})) + "\n"
    except TypeError as exc:
        # A null numeric parameter cannot be rendered into its line.
        raise ParamRefused(str(exc)) from exc
    params_path = script_io.write_text_beneath(output_dir, "diaumpire_se.params", params_text)
    argv = _build_java_argv(ctx, mzml, params_path, heap_flag)
    if dry_run_path is not None:
        if renumbered is None:
            payload: dict[str, Any] = {
                "kind": "list",
                "inner_argv": argv,
                "files": {"diaumpire_se.params": params_text},
            }
        else:
            note_step = {
                "run": [sys.executable, "-c", "import sys; print(sys.argv[1])", renumbered],
                "cwd": str(output_dir),
                "prepare": True,
            }
            payload = {
                "kind": "plan",
                "steps": [note_step, {"run": argv}],
                "files": {"diaumpire_se.params": params_text},
            }
        dry_p = Path(dry_run_path)
        script_io.write_text_beneath(dry_p.parent, dry_p.name, json.dumps(payload, ensure_ascii=False))
        return 0
    if renumbered is not None:
        print(renumbered, flush=True)
    return subprocess.run(argv, check=False).returncode


def main(argv: list[str] | None = None) -> int:
    """Entry point for the DIA-Umpire wrapper."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--context", required=True)
    parser.add_argument("--heap-mb", default=None)
    parser.add_argument("--dry-run", dest="dry_run", default=None)
    ns = parser.parse_args(argv)
    try:
        ctx = json.loads(Path(ns.context).read_text(encoding="utf-8"))
        return _run_plan(ctx, ns.heap_mb, ns.dry_run)
    except (WrapperError, TypeError, ValueError, OSError) as exc:
        error_type = getattr(exc, "error_type", None)
        if error_type is None:
            print(str(exc), file=sys.stderr)
            return 1
        print(json.dumps({"error": {"type": error_type, "message": str(exc)}}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
