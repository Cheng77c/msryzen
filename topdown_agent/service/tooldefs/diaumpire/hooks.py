"""Hooks of the builtin tool diaumpire (see tool.yaml `hooks:`)."""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any

from topdown_agent.common.atomic import commit_atomic
from topdown_agent.service import mzml_rewrite, roots, stepplan
from topdown_agent.service.hookkit import java_bin as _java_bin
from topdown_agent.service.hookkit import merge_config_lines as _merge_config_lines
from topdown_agent.service.hookkit import previewing as _previewing
from topdown_agent.service.models import InputError, ParamError, ToolProgress
from topdown_agent.service.specs import _jvm_ram
from topdown_agent.service.stepplan import StepPlan

_UMPIRE_WINDOW_BLOCK = re.compile(
    r"==window setting begin[ \t]*\r?\n(.*?)==window setting end[ \t]*(?:\r?\n|$)", re.S)


_MAX_UMPIRE_WINDOWS = 1000


def _split_umpire_windows(extra: Any) -> tuple[str, list[str]]:
    """Take the variable-window table out of ``extra_params``.

    DIA-Umpire's own params file carries it as ``==window setting begin`` /
    ``==window setting end`` around ``start<TAB>end`` rows: not ``key = value``
    lines, so the generic parser refuses it. Only that exact shape passes: rows of two
    increasing numbers, at most ``_MAX_UMPIRE_WINDOWS``. Returns the remaining text and the
    lines of the block (markers included)."""
    text = str(extra or "")
    if "==window setting" not in text:
        return text, []
    m = _UMPIRE_WINDOW_BLOCK.search(text)
    if m is None:
        raise ParamError("extra_params: a '==window setting begin' line needs a matching "
                         "'==window setting end' line after it, with the window rows between")
    rows = []
    for raw in m.group(1).splitlines():
        row = raw.strip()
        if not row:
            continue
        parts = row.split()
        try:
            lo, hi = float(parts[0]), float(parts[1])
            ok = len(parts) == 2 and 0 < lo < hi
        except (ValueError, IndexError):
            ok = False
        if not ok:
            raise ParamError(f"extra_params: window row must be 'start end' (two increasing "
                             f"m/z values separated by a tab), got: {row!r}")
        rows.append(f"{parts[0]}\t{parts[1]}")
    if not rows or len(rows) > _MAX_UMPIRE_WINDOWS:
        raise ParamError(f"extra_params: the window table needs 1 to {_MAX_UMPIRE_WINDOWS} rows, "
                         f"got {len(rows)}")
    rest = text[:m.start()] + text[m.end():]
    if "==window setting" in rest:
        raise ParamError("extra_params: only one '==window setting' block is allowed")
    return rest, ["==window setting begin", *rows, "==window setting end"]


def _drop_existing_entry(output_dir: Path, name: str) -> None:
    from topdown_agent.service import beneath_io
    try:
        beneath_io.stat_entry(output_dir, name, follow=False)
    except FileNotFoundError:
        return
    beneath_io.drop_entry(output_dir, name)


def _umpire_scan_input(mzml: Path, output_dir: Path) -> tuple[Path, str | None]:
    """The mzML DIA-Umpire is handed, and a sentence for the run's output when it is not `mzml`.

    DIA-Umpire takes a scan number for an array position: spectra numbered from 12000, or
    with gaps, read as empty (0 peak curves, no error). Such a file is rewritten, streaming,
    as scan=1..N into this node's directory, over the staged name (a rename, so a hard link
    or clone of the customer's file is left as it was). Only the copy handed to the tool is
    renumbered: its products are pseudo-spectra that do not point back at an original scan.
    """
    if _previewing() or not mzml.is_file():
        return mzml, None
    if mzml.suffix.lower() == ".mzxml":
        # The streaming rewriter is mzML only (mzXML nests scans and keeps offsets and a
        # checksum by scan number); refusing is cheaper than a second rewriter.
        try:
            first, count, ordinary = mzml_rewrite.mzxml_scan_numbers_ok(mzml)
        except OSError as exc:
            raise InputError(f"diaumpire cannot read {mzml.name}: {exc}") from exc
        if not ordinary:
            raise InputError(
                f"diaumpire input {mzml.name} has scan numbers that start at {first} or are not "
                f"consecutive ({count} scans); DIA-Umpire reads such a file as empty (0 peak curves). "
                "Convert it to mzML first (the conversion step), then use that file.")
        return mzml, None
    if mzml.suffix.lower() != ".mzml":
        return mzml, None
    try:
        first, count, ordinary = mzml_rewrite.scan_numbering(mzml)
        if ordinary:
            return mzml, None
        from topdown_agent.service import beneath_io
        beneath_io.ensure_root_dir(output_dir)
        target = output_dir / mzml.name
        tmp = target.with_name(target.name + ".renumber")
        try:
            _drop_existing_entry(output_dir, tmp.name)
            os.close(beneath_io.open_file(output_dir, tmp.name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
            mzml_rewrite.renumbered_copy(mzml, tmp)
            commit_atomic(tmp, target, sync_file=False)
        finally:
            tmp.unlink(missing_ok=True)
    except (ValueError, OSError) as exc:
        raise InputError(f"diaumpire cannot read the scan numbers of {mzml.name} and could not "
                         f"renumber them (DIA-Umpire needs scans 1..N): {exc}") from exc
    return target, (f"diaumpire: scan numbers of the input start at {first} or are not consecutive; "
                    f"the {count} spectra were renumbered 1..{count} in the copy given to DIA-Umpire "
                    "(the original file is unchanged).")


def build_command(
    params: dict[str, Any], inputs: tuple[Path, ...], output_dir: Path
) -> list[str]:
    """Not declarable: it writes diaumpire_se.params, sizes the heap and renumbers an mzML whose scans are not 1..N."""
    binary = str(params.get("binary_path")
                 or roots.resolve_ref_or_placeholder("fragpipe", "dia-umpire/DIA_Umpire_SE-2.3.4.jar"))
    if len(inputs) != 1:
        raise InputError(f"diaumpire takes exactly 1 mzML input, got {len(inputs)}")
    mzml = inputs[0]
    if mzml.suffix.lower() not in (".mzml", ".mzxml"):
        raise InputError(f"diaumpire input must be .mzML/.mzXML, got {mzml.name}")
    mzml, renumbered = _umpire_scan_input(mzml, output_dir)

    bool_str = {True: "true", False: "false"}
    lines = [
        f"Thread = {int(v) if (v := params.get('threads')) is not None else 7}",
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
        # Isolation scheme: without these DIA-Umpire falls back to its built-in
        # SWATH/10 Th assumption, which silently mis-deconvolutes any other
        # acquisition (variable windows, MSX, MSE).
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
    lines = _merge_config_lines(lines, extra) + windows
    params_path = output_dir / "diaumpire_se.params"
    if not _previewing():
        from topdown_agent.service import beneath_io
        beneath_io.ensure_root_dir(output_dir)
        beneath_io.write_text_atomic(output_dir, "diaumpire_se.params", "\n".join(lines) + "\n", mkdir_parents=False)

    ram = _jvm_ram(params.get("ram_gb"), 12, "diaumpire")
    # DIA_Umpire_SE jar is NOT a fat jar — reading mzML needs batmass-io (umich.ms.fileio.*) on the
    # classpath, and `-jar` ignores -cp (NoClassDefFoundError), so launch via `-cp jar:batmass MainClass`.
    batmass = str(params.get("batmass_jar_path")
                  or roots.resolve_ref_or_placeholder("fragpipe", "fragpipe-24.0/tools/batmass-io-1.36.5.jar"))
    argv = [
        _java_bin(params), f"-Xmx{ram}G",
        "-cp", os.pathsep.join([binary, batmass]),
        "dia_umpire_se.DIA_Umpire_SE",
        str(mzml), str(params_path),
    ]
    if renumbered is None:
        return argv
    # Visible in the run's output (same way as philosopher-report's name-prefix note).
    note = stepplan.run([sys.executable, "-c", "import sys; print(sys.argv[1])", renumbered],
                        output_dir, prepare=True)
    return StepPlan((note, stepplan.run(argv)))


def parse_progress(
    line: str, params: dict[str, Any], status: str, elapsed: float
) -> ToolProgress | None:
    del params, status
    if not any(t in line for t in ("MS1", "MS2", "Processing", "Cluster",
                                    "Writing", "Done", "Q1", "Q2", "Q3")):
        return None
    return ToolProgress(
        tool="diaumpire",
        status="completed" if "Done" in line else "running",
        message=line.strip()[:120],
        timestamp="",
        elapsed_seconds=elapsed,
        last_log_line=line.strip()[:200],
    )


def validate_inputs(
    inputs: tuple[Path, ...], params: dict[str, Any]
) -> None:
    del params
    if len(inputs) != 1:
        raise InputError(f"diaumpire takes exactly 1 mzML input, got {len(inputs)}")
    mz = inputs[0]
    if mz.suffix.lower() not in (".mzml", ".mzxml"):
        raise InputError(f"diaumpire input must be .mzML/.mzXML, got {mz.name}")
    if not mz.exists():
        raise InputError(f"input does not exist: {mz}")
