"""Hooks of the builtin tool crystalc (see tool.yaml `hooks:`)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from topdown_agent.service import roots
from topdown_agent.service.hookkit import java_bin as _java_bin
from topdown_agent.service.hookkit import previewing as _previewing
from topdown_agent.service.models import InputError, ToolProgress
from topdown_agent.service.specs import _jvm_ram


def build_command(
    params: dict[str, Any], inputs: tuple[Path, ...], output_dir: Path
) -> list[str]:
    """Not declarable: the params file joins two parameters on one line (precursor_charge), the run
    reads a local copy of it, and the -Xmx heap comes from `_jvm_ram`."""
    _tools = roots.resolve_ref_or_placeholder("fragpipe", "fragpipe-24.0/tools")
    binary = str(params.get("binary_path") or f"{_tools}/original-crystalc-1.5.10.jar")
    grppr = str(params.get("grppr_jar_path") or f"{_tools}/grppr-0.3.23.jar")
    # batmass-io provides the pepXML JAXB parser crystalc.Run needs; without it
    # on the classpath crystalc dies with ClassNotFoundException for the
    # glassfish JAXB ContextFactory. Mirror FragPipe 24's invocation exactly.
    batmass = str(params.get("batmass_jar_path") or f"{_tools}/batmass-io-1.36.5.jar")
    pepxml = next((p for p in inputs if p.name.lower().endswith((".pepxml", ".pep.xml"))), None)
    fasta  = next((p for p in inputs if p.suffix.lower() in (".fas", ".fasta", ".fa")), None)
    mzml   = next((p for p in inputs if p.suffix.lower() in (".mzml", ".mzxml")), None)
    if pepxml is None:
        raise InputError("crystalc requires a .pepXML input")
    if fasta is None:
        raise InputError("crystalc requires a .fasta input (decoy DB)")
    if mzml is None:
        raise InputError("crystalc requires a .mzML/.mzXML input (raw spectra)")

    raw_dir = mzml.parent
    _params_text = (
        f"thread = {int(v) if (v := params.get('threads')) is not None else -1}\n"
        f"fasta = {fasta}\n"
        f"raw_file_location = {raw_dir}\n"
        f"raw_file_extension = {params.get('raw_file_extension', 'mzML')}\n"
        f"output_location = {output_dir}\n"
        f"precursor_charge = {int(params.get('precursor_charge_min', 1))} "
        f"{int(params.get('precursor_charge_max', 6))}\n"
        f"isotope_number = {int(params.get('isotope_number', 3))}\n"
        f"precursor_mass = {float(params.get('precursor_mass_ppm', 20.0))}\n"
        f"precursor_isolation_window = {float(params.get('precursor_isolation_window', 0.7))}\n"
        f"correct_isotope_error = {str(bool(params.get('correct_isotope_error', False))).lower()}\n"
    )
    # Keep a copy in output_dir for debugging, but run crystalc against a LOCAL
    # params file. On NFS, crystalc reads its params immediately after the
    # parent writes it and intermittently sees an empty file (newly-created
    # file attribute caching) → "NullPointerException: value is null". A local
    # tempfile sidesteps NFS read-after-write entirely.
    if _previewing():
        # The run's local copy gets a random name; the preview names the kept one.
        params_file = output_dir / "crystalc.params"
    else:
        from topdown_agent.service import beneath_io
        try:
            beneath_io.ensure_root_dir(output_dir)
            beneath_io.write_text_atomic(output_dir, "crystalc.params", _params_text, mkdir_parents=False)
        except OSError:
            pass
        import os as _os
        import tempfile as _tf
        _fd, _local = _tf.mkstemp(prefix="crystalc-", suffix=".params")
        with _os.fdopen(_fd, "w", encoding="utf-8") as _fh:
            _fh.write(_params_text)
        params_file = Path(_local)

    ram = _jvm_ram(params.get("ram_gb"), 8, "crystalc")
    return [
        _java_bin(params), f"-Dlibs.thermo.dir={roots.resolve_ref_or_placeholder('fragpipe', 'msfragger/ext/thermo')}",
        f"-Xmx{ram}G",
        "-cp", os.pathsep.join([binary, batmass, grppr]),
        "crystalc.Run", str(params_file), str(pepxml),
    ]


def parse_progress(
    line: str, params: dict[str, Any], status: str, elapsed: float
) -> ToolProgress | None:
    del params, status
    if "%" not in line and "Processing" not in line and "Done" not in line:
        return None
    return ToolProgress(
        tool="crystalc",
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
    peps = [p for p in inputs if p.name.lower().endswith((".pepxml", ".pep.xml"))]
    fastas = [p for p in inputs if p.suffix.lower() in (".fas", ".fasta", ".fa")]
    raws = [p for p in inputs if p.suffix.lower() in (".mzml", ".mzxml")]
    missing = [n for n, ok in (("pepXML (from msfragger)", bool(peps)),
                               ("fasta (decoy DB from philosopher-database)", bool(fastas)),
                               ("mzML (from msconvert)", bool(raws))) if not ok]
    if missing:
        raise InputError(
            f"crystalc requires {missing} among inputs, got {[p.name for p in inputs]}"
        )
    if len(peps) != 1 or len(raws) != 1:
        raise InputError(
            "crystalc is single-run: expected exactly one pepXML and one mzML "
            f"after sharding, got pepXML={len(peps)} mzML={len(raws)}. "
            "Add map_over to the crystalc step for multi-run workflows."
        )
    for p in inputs:
        if not p.exists():
            raise InputError(f"input does not exist: {p}")
