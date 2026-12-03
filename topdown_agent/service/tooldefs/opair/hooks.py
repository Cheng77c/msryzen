"""Hooks of the builtin tool opair (see tool.yaml `hooks:`)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from topdown_agent.service import roots, stepplan
from topdown_agent.service.hookkit import extra_argv as _extra_argv
from topdown_agent.service.hookkit import previewing as _previewing
from topdown_agent.service.models import InputError, ToolProgress
from topdown_agent.service.stepplan import StepPlan

_OPAIR_REPORT_TSVS = {
    "psm.tsv", "peptide.tsv", "protein.tsv", "ion.tsv",
    "modification.tsv", "combined_ion.tsv",
}


def build_command(
    params: dict[str, Any], inputs: tuple[Path, ...], output_dir: Path
) -> list[str]:
    """Not declarable: it writes the mzML file list, copies psm.tsv in, and adds a PairScans step per mzML.

    O-Pair paired localization needs three things co-located in the output
    (working) dir: ``psm.tsv``, the per-run MSFragger results table
    (``<run>.tsv``, read by CMD's ParseScanPairTable), and a ``<run>.pairs``
    scan-pair file. The pairs come from FragPipe's PairScans step
    (``org.nesvilab.fragpipe.util.PairScans <mzML> <threads> HCD ETD …``),
    which only finds pairs for genuine HCD+ETD paired-scan acquisitions. Each
    mzML is linked into output_dir so PairScans writes its ``.pairs`` there
    (not next to the source), where CMD looks for it. An inline glycan list is
    written to a file too. The plan runs stage → pair → localize in order,
    stopping at the first failure.
    """
    psm = next((p for p in inputs if p.name.lower() == "psm.tsv"), None)
    mzmls = tuple(p for p in inputs if p.suffix.lower() in (".mzml", ".mzxml"))
    # The per-run MSFragger results table (scannum/peptide/localization columns,
    # e.g. nglyco_o_1.tsv) — any .tsv input that isn't a philosopher report.
    perrun = tuple(p for p in inputs
                   if p.suffix.lower() == ".tsv" and p.name.lower() not in _OPAIR_REPORT_TSVS)
    if psm is None or not mzmls:
        raise InputError("opair requires psm.tsv + at least one mzML input")
    if not perrun:
        # MSFragger-CLI (vs GUI) does not produce a per-run .tsv; O-Pair
        # can still localize O-glycans without paired-scan data — the
        # report-level psm.tsv is enough for the basic localization path.
        pass
    from topdown_agent.service import beneath_io

    preview = _previewing()
    if not preview:
        beneath_io.ensure_root_dir(output_dir)
    # CMD derives the scan-pair path as <rawfile_dir>/<run>.pairs, where
    # rawfile_dir is the directory of the mzML in the LCMS file list — it
    # ignores any explicit path. So the file list must point at the mzML
    # *symlinks we drop into output_dir* (created in the chain below), making
    # output_dir the rawfile dir where PairScans' .pairs also lands.
    link_paths = [output_dir / m.name for m in mzmls]
    filelist = output_dir / "filelist_opair.txt"
    if not preview:
        beneath_io.write_text_atomic(
            output_dir, "filelist_opair.txt", "\n".join(str(p) for p in link_paths) + "\n", mkdir_parents=False,
        )

    # opair CMD.dll 1.1.2 requires -g to be a file path; if the spec has an
    # inline comma-separated glycan list, materialize it as a file.
    glyco_db_val = str(params["glyco_db"])
    if "," in glyco_db_val and not Path(glyco_db_val).exists():
        glyco_db_file = output_dir / "glyco_db.txt"
        if not preview:
            beneath_io.write_text_atomic(
                output_dir, "glyco_db.txt",
                "\n".join(g.strip() for g in glyco_db_val.split(",") if g.strip()) + "\n",
                mkdir_parents=False,
            )
        glyco_db_val = str(glyco_db_file)

    binary = str(params.get("binary_path")
                 or roots.resolve_ref_or_placeholder("fragpipe", "opair/CMD.dll"))
    # dotnet is opair's launcher (mirrors the msconvert/wine, maxquant/dotnet
    # pattern): tool_service.windows.toml sets [tools.opair].launcher, which
    # service.py injects as launcher_path. dotnet_bin stays as a narrower,
    # explicit override for whoever already depends on it.
    dotnet = str(params.get("launcher_path") or params.get("dotnet_bin")
                 or roots.resolve_ref_or_placeholder("dotnet", "dotnet"))
    threads = max(1, int(params.get("threads", 8) or 8))
    act1 = str(params.get("activation1") or "HCD")
    act2 = str(params.get("activation2") or "ETD")
    _fp_jar = str(params.get("fragpipe_jar_path")
                  or roots.resolve_ref_or_placeholder("fragpipe", "fragpipe-24.0/lib/fragpipe-24.0.jar"))
    _batmass = str(params.get("batmass_jar_path")
                   or roots.resolve_ref_or_placeholder("fragpipe", "fragpipe-24.0/tools/batmass-io-1.36.5.jar"))
    # NOT _java_bin(params): opair's own launcher_path is dotnet (above), so
    # the auxiliary PairScans java call needs its own, separate override.
    java_bin = str(params.get("java_bin") or "java")

    staged_psm = output_dir / "psm.tsv"
    # 1. stage psm.tsv + per-run results table(s) into the working dir. A
    # direct copy (matching the old `cp -f`'s real, independent-file
    # semantics exactly — unlike stepplan.Link, which symlinks on POSIX),
    # done in-process instead of spawning `cp`: there is no `cp` program on
    # Windows. Not a StepPlan step: like every other builder's config-file
    # write, it happens once while the plan is being built.
    if not preview:
        if psm.parent != output_dir:
            beneath_io.copy_into_beneath(psm, output_dir, "psm.tsv", follow_src=True, mode=None, preserve_stat=True)
        for t in perrun:
            if t.parent != output_dir:
                beneath_io.copy_into_beneath(t, output_dir, t.name, follow_src=True, mode=None, preserve_stat=True)
    pre: list[stepplan.Step] = []
    # 2. symlink each mzML into output_dir + run PairScans → <stem>.pairs there
    for mz, link in zip(mzmls, link_paths):
        pre.append(stepplan.Link(str(mz), str(link)))
        pre.append(stepplan.run([
            java_bin, "-Xmx16G", "-cp", os.pathsep.join([_fp_jar, _batmass]),
            "org.nesvilab.fragpipe.util.PairScans",
            str(link), str(threads), act1, act2, "false", "false",
        ]))

    cmd = [
        dotnet, binary,
        "-b", str(params["ms2_tol"]),
        "-c", str(params["ms1_tol"]),
        "-g", glyco_db_val,
        "-x", str(params["glycan_residues_file"]),
        "-y", str(params["glycan_mods_file"]),
        "-n", str(int(params["max_glycans"])),
        "-i", str(int(params["min_isotope_error"])),
        "-j", str(int(params["max_isotope_error"])),
        "-r", str(filelist),
        "-s", str(staged_psm),
        "-o", str(output_dir),
        "-t", str(threads),
        "-v", str(params.get("verbosity", "normal") or "normal"),
    ]
    # No -p: CMD finds <run>.pairs in the rawfile dir (= output_dir via the
    # symlinked mzML), which is where PairScans wrote it.
    if bool(params.get("filter_oxonium", False)):
        # opair's -f requires a real file path (an empty value crashes the .NET
        # arg parser); fall back to the filter table shipped beside the binary.
        oxo = str(params.get("oxonium_filter_file") or "").strip()
        if not oxo:
            default_oxo = Path(binary).parent / "Glycan_Mods" / "OxoniumFilter.tsv"
            if default_oxo.exists():
                oxo = str(default_oxo)
        if oxo:
            cmd += ["-f", oxo, "-m", str(params["oxonium_min_intensity"])]
    cmd += _extra_argv(params.get("extra_cmdline"))

    # `pre`'s entries are already Step objects (Link / Run); only the final
    # dotnet invocation is still a plain argv.
    return StepPlan(tuple(pre) + (stepplan.run(cmd),))


def parse_progress(
    line: str, params: dict[str, Any], status: str, elapsed: float
) -> ToolProgress | None:
    del params, status
    if not any(m in line for m in ("PSM", "Run finished", "Localiz", "Welcome")):
        return None
    return ToolProgress(
        tool="opair",
        status="completed" if "Run finished" in line else "running",
        message=line.strip()[:120],
        timestamp="",
        elapsed_seconds=elapsed,
        last_log_line=line.strip()[:200],
    )


def validate_inputs(
    inputs: tuple[Path, ...], params: dict[str, Any]
) -> None:
    del params
    psm = next((p for p in inputs if p.name.lower() == "psm.tsv"), None)
    mzmls = tuple(p for p in inputs if p.suffix.lower() in (".mzml", ".mzxml"))
    perrun = tuple(p for p in inputs
                   if p.suffix.lower() == ".tsv" and p.name.lower() not in _OPAIR_REPORT_TSVS)
    if psm is None or not mzmls:
        raise InputError("opair requires psm.tsv + at least one mzML")
    if not perrun:
        # MSFragger-CLI (vs GUI) does not produce a per-run .tsv; O-Pair
        # can still localize O-glycans without paired-scan data — the
        # report-level psm.tsv is enough for the basic localization path.
        pass
    if not psm.exists():
        raise InputError(f"input does not exist: {psm}")
    for m in (*mzmls, *perrun):
        if not m.exists():
            raise InputError(f"input does not exist: {m}")
