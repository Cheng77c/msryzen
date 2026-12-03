"""Hooks of the builtin tool ptmshepherd (see tool.yaml `hooks:`)."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from topdown_agent.service import roots
from topdown_agent.service import staging as _staging
from topdown_agent.service.hookkit import java_bin as _java_bin
from topdown_agent.service.hookkit import merge_config_lines as _merge_config_lines
from topdown_agent.service.hookkit import previewing as _previewing
from topdown_agent.service.models import InputError, ToolProgress
from topdown_agent.service.specs import _file_sha256, _gather_spectra_dir, _jvm_ram
from topdown_agent.workspace import layout

_RUNS_PARTS = Path(layout.PRODUCT_RUNS_DIR).parts


def _jobs_rel(path: Path) -> str | None:
    """`path` relative to its enclosing ``PRODUCT_RUNS_DIR`` directory, or None if it has none."""
    parts = Path(path).parts
    n = len(_RUNS_PARTS)
    for i in range(len(parts) - n, -1, -1):
        if parts[i:i + n] == _RUNS_PARTS:
            tail = parts[i + n:]
            return "/".join(tail) if tail else None
    return None


def _supersede_marker(psm: Path) -> str:
    """Marker body for ptmshepherd_source.txt: where the source report psm.tsv
    lives (relative to the jobs root when it has one, so moving the workspace
    keeps it valid) plus its content hash (so a moved session still matches)."""
    real = os.path.realpath(psm)
    rel = _jobs_rel(Path(real))
    return json.dumps({"rel": rel, "abs": real, "sha256": _file_sha256(Path(real))})


def build_command(
    params: dict[str, Any], inputs: tuple[Path, ...], output_dir: Path
) -> list[str]:
    """Not declarable: it copies psm.tsv and its siblings in, writes a marker and the config, and sizes the heap."""
    # Use FragPipe 24's ptmshepherd-3.0.11.jar, NOT the old 2.0.5_CLI fat jar.
    # The CLI jar bundles an ancient batmass-io that can't read the mzBIN
    # format current MSFragger writes ("Incompatible mzBIN version" error);
    # being first on the classpath it shadowed the newer batmass-io-1.36.5.
    binary = str(
        params.get("binary_path")
        or roots.resolve_ref_or_placeholder("fragpipe", "fragpipe-24.0/tools/ptmshepherd-3.0.11.jar")
    )
    psm  = next((p for p in inputs if p.suffix.lower() == ".tsv"), None)
    mzmls = [p for p in inputs if p.suffix.lower() in (".mzml", ".mzxml")]
    if psm is None:
        raise InputError("ptmshepherd requires a psm.tsv input")
    if not mzmls:
        raise InputError("ptmshepherd requires an mzML/mzXML input (spectra source)")
    mzml = mzmls[0]

    # PTMShepherd annotates the psm.tsv IN PLACE: it writes `<psm>.anno.tmp`
    # beside it, then renames that over the psm.tsv. The psm.tsv is the
    # upstream philosopher-report's product, so it is never handed over: the
    # tool gets a REAL copy (not a link — a link would be edited through)
    # under this node's directory, and the annotated table ends up there.
    # Skipped during validation preview: nothing is written, the argv names the copy.
    from topdown_agent.service import beneath_io

    own_psm = output_dir / psm.name
    if not (_previewing() or not output_dir.exists()):
        beneath_io.ensure_root_dir(output_dir)
        src_psm = _staging.staged_source(output_dir, psm) or psm
        if not own_psm.parent.samefile(psm.parent):
            if own_psm.is_symlink() or own_psm.exists():
                _staging.remove_leftover(own_psm, psm, root=output_dir)
            _staging.copy_path(psm, own_psm)
        if not own_psm.parent.samefile(src_psm.parent):
            # IonQuant takes peptide.tsv / protein.tsv from the psm.tsv's own
            # directory, so the siblings come along; the marker names the
            # report psm.tsv this one was annotated from, so a consumer fed
            # both can use only the annotated one.
            for sib in ("peptide.tsv", "protein.tsv"):
                if (src_psm.parent / sib).is_file() and not os.path.lexists(output_dir / sib):
                    beneath_io.copy_into_beneath(src_psm.parent / sib, output_dir, sib, follow_src=True, mode=None)
            marker = output_dir / "ptmshepherd_source.txt"
            if not os.path.lexists(marker):
                beneath_io.write_text_atomic(
                    output_dir, "ptmshepherd_source.txt", _supersede_marker(src_psm), mkdir_parents=False,
                )
    psm = own_psm

    # PTMShepherd matches every run named in psm.tsv against the files of ONE
    # directory, so runs converted into separate per-file directories (one
    # convert node per raw) must be gathered into one. Inputs already sharing a
    # directory are left where they are.
    if output_dir.exists() and not _previewing():
        beneath_io.ensure_root_dir(output_dir)
        try:
            os.close(beneath_io.open_dir(output_dir, "spectra"))
        except FileNotFoundError:
            pass
    spectra_dir = _gather_spectra_dir(mzmls, output_dir, "ptmshepherd")
    # The dataset line is split on whitespace by the tool (StringTokenizer, no
    # quoting): a space in either path cuts it in two and the run is then
    # reported as "could not find mzData". `%`, `#`, `&`, CJK are fine.
    for what, path in (("psm.tsv", psm), ("spectra directory", spectra_dir)):
        if any(ch.isspace() for ch in str(path)):
            raise InputError(
                f"ptmshepherd cannot read the {what} path {str(path)!r}: PTM-Shepherd splits "
                "its dataset line on whitespace, so the path must not contain spaces. "
                "Rename the folder or file (or move the workspace) to a path without spaces.")

    # `dataset = <id> <psm.tsv> <mzml_DIR>` — note: dir not file. FragPipe
    # uses `exp1_1` (or the manifest's experiment id); the numeric `01` we
    # used before is fine for PTMShepherd 2.x but 3.x is pickier about how
    # it splits the line — use a non-numeric token to be safe.
    bool_str = {True: "true", False: "false"}
    fasta = next((p for p in inputs if p.suffix.lower() in (".fasta", ".fas")), None)
    massdiff_varmod = int(bool(params.get("msfragger_massdiff_to_varmod", False)))
    glyco_on = bool(params.get("glyco_mode", False))
    lines = [
        f"dataset = exp1_1 {psm} {spectra_dir}",
        f"database = {fasta}" if fasta is not None else None,
        f"threads = {int(v) if (v := params.get('threads')) is not None else 0}",
        # Default 0, matching FragPipe's own shepherd.config. A philosopher
        # psm.tsv already carries proper "Modified Peptide"/"Assigned
        # Modifications" columns; forcing =1 makes PTMShepherd 3.x re-synthesise
        # mods from Delta Mass and crash in removeModFromModifiedPeptide
        # (StringIndexOutOfBounds) on rows that already have them. Set =1 only
        # for a psm.tsv whose "Modified Peptide" column is entirely empty.
        f"msfragger_massdiff_to_varmod = {massdiff_varmod}",
        # PTMShepherd reads this to decide whether MSFragger already
        # localized delta-mass fragment ions. Pair with the matching
        # MSFragger config (open / mass-offset → 1, closed → 0).
        f"localize_delta_mass = {int(bool(params.get('localize_delta_mass', True)))}",
        # Default false: our chain runs Percolator (+ optionally Crystal-C),
        # so the psm.tsv lacks MSFragger's localized-ion columns. PTMShepherd
        # 3.x throws IndexOutOfBounds in annotateLineUsingMSFragger when this
        # is true but those columns are absent, and it explicitly refuses the
        # MSFragger-localization path after Crystal-C. Let PTMShepherd localize.
        f"use_msfragger_localization = {bool_str[bool(params.get('use_msfragger_localization', False))]}",
        f"histo_smoothbins = {int(params.get('histo_smoothbins', 2))}",
        f"histo_bindivs = {int(params.get('histo_bindivs', 5000))}",
        f"histo_normalizeTo = {params.get('histo_normalizeTo', 'psms')}",
        f"peakpicking_promRatio = {float(params.get('peakpicking_promRatio', 0.3))}",
        f"peakpicking_mass_units = {int(params.get('peakpicking_mass_units', 0))}",
        f"peakpicking_width = {float(params.get('peakpicking_width', 0.002))}",
        f"peakpicking_topN = {int(params.get('peakpicking_topN', 500))}",
        f"peakpicking_minPsm = {int(params.get('peakpicking_minPsm', 10))}",
        f"precursor_mass_units = {int(params.get('precursor_mass_units', 0))}",
        f"precursor_tol = {float(params.get('precursor_tol', 0.01))}",
        f"varmod_masses = {params.get('varmod_masses', '')}",
        f"annotation_tol = {float(params.get('annotation_tol', 0.01))}",
        f"annotation_file = {params.get('annotation_file', 'common')}",
        f"mass_offsets = {params.get('mass_offsets', '')}",
        f"isotope_error = {params.get('isotope_error', '0/1')}",
        f"spectra_ppmtol = {float(params.get('spectra_ppmtol', 20.0))}",
        f"spectra_maxfragcharge = {int(params.get('spectra_maxfragcharge', 2))}",
        f"spectra_maxPrecursorCharge = {int(params.get('spectra_maxPrecursorCharge', 4))}",
        f"spectra_condPeaks = {int(params.get('spectra_condPeaks', 150))}",
        f"spectra_condRatio = {float(params.get('spectra_condRatio', 0.0001))}",
        f"localization_allowed_res = {params.get('localization_allowed_res', '')}",
        f"localization_background = {int(params.get('localization_background', 4))}",
        f"annotate_assigned_mods = {bool_str[bool(params.get('annotate_assigned_mods', False))]}",
        f"iontype_a = {int(bool(params.get('iontype_a', False)))}",
        f"iontype_b = {int(bool(params.get('iontype_b', True)))}",
        f"iontype_c = {int(bool(params.get('iontype_c', False)))}",
        f"iontype_x = {int(bool(params.get('iontype_x', False)))}",
        f"iontype_y = {int(bool(params.get('iontype_y', True)))}",
        f"iontype_z = {int(bool(params.get('iontype_z', False)))}",
        f"compare_betweenRuns = {bool_str[bool(params.get('compare_betweenRuns', False))]}",
        # PTM-Shepherd 3.x reads `run_glyco_mode`; the FragPipe-side name is
        # `glyco_mode`. Writing the UI name into the config made the toggle a
        # no-op — the tool silently ignores keys it doesn't know.
        f"run_glyco_mode = {bool_str[glyco_on]}",
        f"output_extended = {bool_str[bool(params.get('output_extended', False))]}",
        f"prep_for_ionquant = {bool_str[bool(params.get('prep_for_ionquant', False))]}",
    ]

    # Glycan branch — only emitted in glyco mode so ordinary open searches keep
    # PTM-Shepherd's own defaults.
    if glyco_on:
        lines += [
            f"n_glyco = {bool_str[bool(params.get('n_glyco', True))]}",
            f"glyco_fdr = {float(params.get('glyco_fdr', 0.01))}",
            f"glyco_ppm_tol = {float(params.get('glyco_ppm_tol', 30.0))}",
            f"glyco_isotope_min = {int(params.get('glyco_isotope_min', -1))}",
            f"glyco_isotope_max = {int(params.get('glyco_isotope_max', 3))}",
            f"glyco_lda = {bool_str[bool(params.get('glyco_lda', False))]}",
            f"cap_y_ions = {params.get('cap_y_ions', '')}",
            f"glyco_cap_y_ions_normalize = {int(params.get('glyco_cap_y_ions_normalize', 1))}",
            f"max_cap_y_charge = {int(params.get('max_cap_y_charge', 0))}",
            f"diag_ions = {params.get('diag_ions', '')}",
            # PTM-Shepherd's own `--config` template prints `diag_ions_normalize`,
            # but 3.0.11 only reads `glyco_diag_ions_normalize` (verified against
            # the jar's class strings) — the template's spelling is inert.
            f"glyco_diag_ions_normalize = {int(params.get('diag_ions_normalize', 1))}",
            f"remainder_masses = {params.get('remainder_masses', '')}",
            f"remainder_mass_allowed_res = {params.get('remainder_mass_allowed_res', 'all')}",
            f"remove_glycan_delta_mass = {bool_str[bool(params.get('remove_glycan_delta_mass', True))]}",
            f"put_glycans_to_assigned_mods = {bool_str[bool(params.get('put_glycans_to_assigned_mods', True))]}",
            f"print_full_glyco_params = {bool_str[bool(params.get('print_full_glyco_params', False))]}",
            f"print_decoys = {bool_str[bool(params.get('print_decoys', False))]}",
        ]
        glyco_db = str(params.get("glycodatabase", "") or "").strip()
        if glyco_db:
            lines.append(f"glycodatabase = {glyco_db}")

    # Diagnostic-ion extraction / mining.
    diagextract = bool(params.get("run_diagextract_mode", False))
    diagmine = bool(params.get("run_diagmine_mode", False))
    lines += [
        f"run_diagextract_mode = {bool_str[diagextract]}",
        f"run_diagmine_mode = {bool_str[diagmine]}",
    ]
    if diagmine:
        lines += [
            f"diagmine_minPeps = {int(params.get('diagmine_minPeps', 25))}",
            f"diagmine_minIonsPerSpec = {int(params.get('diagmine_minIonsPerSpec', 2))}",
            f"diagmine_diagMinFoldChange = {float(params.get('diagmine_diagMinFoldChange', 3.0))}",
            f"diagmine_diagMinSpecDiff = {float(params.get('diagmine_diagMinSpecDiff', 25.0))}",
            f"diagmine_fragMinFoldChange = {float(params.get('diagmine_fragMinFoldChange', 3.0))}",
            f"diagmine_fragMinSpecDiff = {float(params.get('diagmine_fragMinSpecDiff', 25.0))}",
            f"diagmine_fragMinPropensity = {float(params.get('diagmine_fragMinPropensity', 12.5))}",
            f"diagmine_pepMinFoldChange = {float(params.get('diagmine_pepMinFoldChange', 3.0))}",
            f"diagmine_pepMinSpecDiff = {float(params.get('diagmine_pepMinSpecDiff', 25.0))}",
        ]

    rendered = _merge_config_lines(
        [l for l in lines if l is not None], params.get("extra_params")
    )
    config = "\n".join(rendered) + "\n"
    config_path = output_dir / "ptmshepherd_config.txt"
    if not _previewing():
        beneath_io.ensure_root_dir(output_dir)
        beneath_io.write_text_atomic(output_dir, "ptmshepherd_config.txt", config, mkdir_parents=False)

    ram = _jvm_ram(params.get("ram_gb"), 16, "ptmshepherd")
    # FragPipe-bundled `ptmshepherd-<v>.jar` has no Main-Class manifest; use
    # explicit `-cp <jar> <MainClass>`. We also need to bring in batmass-io
    # (umich.ms.fileio.*) — PTMShepherd reads mzML via that lib at runtime.
    # Explicit deps matching FragPipe 24's invocation — avoids pulling a stale
    # batmass-io from a broad lib/*:tools/* glob.
    _t = roots.resolve_ref_or_placeholder("fragpipe", "fragpipe-24.0/tools")
    cp_extra = params.get(
        "classpath_extra",
        os.pathsep.join([
            f"{_t}/batmass-io-1.36.5.jar",
            f"{_t}/commons-math3-3.6.1.jar",
            f"{_t}/hipparchus-1.8/hipparchus-core-1.8.jar",
            f"{_t}/hipparchus-1.8/hipparchus-stat-1.8.jar",
        ])
    )
    classpath = os.pathsep.join([binary, cp_extra]) if cp_extra else binary
    return [
        _java_bin(params), f"-Xmx{ram}G",
        "-cp", classpath,
        "edu.umich.andykong.ptmshepherd.PTMShepherd",
        str(config_path),
    ]


def parse_progress(
    line: str, params: dict[str, Any], status: str, elapsed: float
) -> ToolProgress | None:
    del params, status
    if not any(t in line for t in ("Running", "Peakpick", "Annotat",
                                    "Localiz", "Writing", "Done")):
        return None
    return ToolProgress(
        tool="ptmshepherd",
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
    have_psm  = any(p.name.lower() == "psm.tsv" for p in inputs)
    have_raw  = any(p.suffix.lower() in (".mzml", ".mzxml") for p in inputs)
    missing = [n for n, ok in (("psm.tsv (from philosopher-report)", have_psm),
                               ("mzML (from msconvert)", have_raw)) if not ok]
    if missing:
        raise InputError(
            f"ptmshepherd requires {missing} among inputs, got {[p.name for p in inputs]}"
        )
    for p in inputs:
        if not p.exists():
            raise InputError(f"input does not exist: {p}")
