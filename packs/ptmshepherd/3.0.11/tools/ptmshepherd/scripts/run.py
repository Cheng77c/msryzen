"""Wrapper script for PTM-Shepherd 3.0.11 (run.form: wrapper).

Stages a private copy of ``psm.tsv`` with its ``peptide.tsv``/``protein.tsv``
siblings and ``ptmshepherd_source.txt``, gathers multi-directory spectra into
``output_dir/spectra``, renders ``ptmshepherd_config.txt``, and launches
``edu.umich.andykong.ptmshepherd.PTMShepherd`` with the host-leased heap.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import unicodedata
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import script_io

_UNCONFIGURED = "未配置"
_DEFAULT_TOOL_REL = "fragpipe-24.0/tools"
_DEFAULT_JAR_REL = "fragpipe-24.0/tools/ptmshepherd-3.0.11.jar"
_EXTRA_JARS = (
    "batmass-io-1.36.5.jar",
    "commons-math3-3.6.1.jar",
    "hipparchus-1.8/hipparchus-core-1.8.jar",
    "hipparchus-1.8/hipparchus-stat-1.8.jar",
)
_BOOL_STR = {True: "true", False: "false"}


class WrapperError(ValueError):
    """Refusal raised before launching PTM-Shepherd."""


class InputRefused(WrapperError):
    """Input problem reported through the C1 stderr protocol as InputError."""

    error_type = "InputError"


class ParamRefused(WrapperError):
    """Parameter problem reported through the C1 stderr protocol as ParamError."""

    error_type = "ParamError"


def _name_key(name: str) -> str:
    return unicodedata.normalize("NFC", name).casefold()


def _same_file(a: Path, b: Path) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return a.resolve() == b.resolve()


def _pick_inputs(all_inputs: list[Path]) -> tuple[Path, list[Path], Path | None]:
    psm = next((p for p in all_inputs if p.suffix.lower() == ".tsv"), None)
    mzmls = [p for p in all_inputs if p.suffix.lower() in (".mzml", ".mzxml")]
    if psm is None:
        raise InputRefused("ptmshepherd requires a psm.tsv input")
    if not mzmls:
        raise InputRefused("ptmshepherd requires an mzML/mzXML input (spectra source)")
    fasta = next((p for p in all_inputs if p.suffix.lower() in (".fasta", ".fas")), None)
    return psm, mzmls, fasta


def _expected_sibling_names(ctx: Mapping[str, Any]) -> frozenset[str]:
    mounted = ctx.get("mounted_siblings")
    if not isinstance(mounted, Mapping):
        return frozenset()
    raw = mounted.get("psms")
    if not isinstance(raw, list):
        return frozenset()
    return frozenset(Path(str(p)).name for p in raw if p)


def _copy_sibling(src_psm: Path, output_dir: Path, sib: str, expected: frozenset[str]) -> None:
    cand = src_psm.parent / sib
    if not cand.is_file():
        if sib in expected:
            raise FileNotFoundError(f"expected mounted sibling {sib!r} is missing at {cand}")
        return
    dst = output_dir / sib
    if os.path.lexists(dst) and not dst.is_symlink() and dst.is_file():
        return
    script_io.copy_file_beneath(cand, output_dir, sib, follow_src=True, replace_symlink=False)


def _stage_psm_and_siblings(
    psm: Path,
    output_dir: Path,
    staged_sources: Mapping[str, Any],
    expected_siblings: frozenset[str] = frozenset(),
) -> Path:
    script_io.ensure_dir_beneath(output_dir)
    own_psm = output_dir / psm.name
    raw_src = staged_sources.get(str(psm))
    src_psm = Path(str(raw_src)) if raw_src else psm
    if not _same_file(own_psm.parent, psm.parent):
        script_io.copy_file_beneath(psm, output_dir, psm.name, follow_src=True, replace_symlink=True)
    if not _same_file(own_psm.parent, src_psm.parent):
        for sib in ("peptide.tsv", "protein.tsv"):
            _copy_sibling(src_psm, output_dir, sib, expected_siblings)
        marker = output_dir / "ptmshepherd_source.txt"
        if not (os.path.lexists(marker) and not marker.is_symlink() and marker.is_file()):
            script_io.write_text_beneath(
                output_dir,
                "ptmshepherd_source.txt",
                script_io.build_source_marker(src_psm, hash_fallback=own_psm),
                replace_symlink=False,
            )
    return own_psm


def _place_spectrum_file(src: Path, spectra_dir: Path) -> None:
    real = Path(os.path.realpath(src))
    dst = spectra_dir / src.name
    if os.path.lexists(dst):
        if dst.is_symlink():
            raise script_io.BeneathIOError(f"refusing to write through symlink: {src.name}")
        if _same_file(dst, real):
            return
        script_io.copy_file_beneath(real, spectra_dir, src.name, follow_src=False, preserve_stat=True)
        return
    script_io.link_or_copy(real, spectra_dir, src.name, prefer_hardlink=True, follow_src=False)


def _gather_spectra_dir(mzmls: list[Path], output_dir: Path) -> Path:
    if os.path.lexists(output_dir / "spectra"):
        script_io.ensure_dir_beneath(output_dir, "spectra")
    if len({p.parent for p in mzmls}) <= 1:
        return mzmls[0].parent
    names: dict[str, Path] = {}
    for p in mzmls:
        key = _name_key(p.name)
        prior = names.get(key)
        if prior is not None and not _same_file(prior, p):
            raise InputRefused(
                f"ptmshepherd: two spectra inputs share the name {p.name!r} "
                f"({prior} vs {p}); runs are told apart by file name, rename one",
            )
        names.setdefault(key, p)
    spectra_dir = script_io.ensure_dir_beneath(output_dir, "spectra")
    for src in names.values():
        try:
            _place_spectrum_file(src, spectra_dir)
        except script_io.BeneathIOError:
            raise
        except OSError as exc:
            raise InputRefused(
                f"ptmshepherd: could not stage {src.name!r} into {spectra_dir} "
                f"(hard link refused, copy failed: {exc}); free disk space or "
                "use a workspace on one volume",
            ) from exc
    return spectra_dir


def _check_no_spaces(psm: Path, spectra_dir: Path) -> None:
    for what, path in (("psm.tsv", psm), ("spectra directory", spectra_dir)):
        if any(ch.isspace() for ch in str(path)):
            raise InputRefused(
                f"ptmshepherd cannot read the {what} path {str(path)!r}: PTM-Shepherd splits "
                "its dataset line on whitespace, so the path must not contain spaces. "
                "Rename the folder or file (or move the workspace) to a path without spaces.",
            )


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


def _base_config_lines(
    params: Mapping[str, Any], psm: Path, spectra_dir: Path, fasta: Path | None,
) -> list[str]:
    massdiff_varmod = int(bool(params.get("msfragger_massdiff_to_varmod", False)))
    glyco_on = bool(params.get("glyco_mode", False))
    lines = [
        f"dataset = exp1_1 {psm} {spectra_dir}",
        f"database = {fasta}" if fasta is not None else None,
        f"threads = {int(v) if (v := params.get('threads')) is not None else 0}",
        f"msfragger_massdiff_to_varmod = {massdiff_varmod}",
        f"localize_delta_mass = {int(bool(params.get('localize_delta_mass', True)))}",
        f"use_msfragger_localization = {_BOOL_STR[bool(params.get('use_msfragger_localization', False))]}",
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
        f"annotate_assigned_mods = {_BOOL_STR[bool(params.get('annotate_assigned_mods', False))]}",
        f"iontype_a = {int(bool(params.get('iontype_a', False)))}",
        f"iontype_b = {int(bool(params.get('iontype_b', True)))}",
        f"iontype_c = {int(bool(params.get('iontype_c', False)))}",
        f"iontype_x = {int(bool(params.get('iontype_x', False)))}",
        f"iontype_y = {int(bool(params.get('iontype_y', True)))}",
        f"iontype_z = {int(bool(params.get('iontype_z', False)))}",
        f"compare_betweenRuns = {_BOOL_STR[bool(params.get('compare_betweenRuns', False))]}",
        f"run_glyco_mode = {_BOOL_STR[glyco_on]}",
        f"output_extended = {_BOOL_STR[bool(params.get('output_extended', False))]}",
        f"prep_for_ionquant = {_BOOL_STR[bool(params.get('prep_for_ionquant', False))]}",
    ]
    return [line for line in lines if line is not None]


def _glyco_config_lines(params: Mapping[str, Any]) -> list[str]:
    if not bool(params.get("glyco_mode", False)):
        return []
    lines = [
        f"n_glyco = {_BOOL_STR[bool(params.get('n_glyco', True))]}",
        f"glyco_fdr = {float(params.get('glyco_fdr', 0.01))}",
        f"glyco_ppm_tol = {float(params.get('glyco_ppm_tol', 30.0))}",
        f"glyco_isotope_min = {int(params.get('glyco_isotope_min', -1))}",
        f"glyco_isotope_max = {int(params.get('glyco_isotope_max', 3))}",
        f"glyco_lda = {_BOOL_STR[bool(params.get('glyco_lda', False))]}",
        f"cap_y_ions = {params.get('cap_y_ions', '')}",
        f"glyco_cap_y_ions_normalize = {int(params.get('glyco_cap_y_ions_normalize', 1))}",
        f"max_cap_y_charge = {int(params.get('max_cap_y_charge', 0))}",
        f"diag_ions = {params.get('diag_ions', '')}",
        # PTM-Shepherd 3.0.11 only reads `glyco_diag_ions_normalize`; its `--config` spelling is inert.
        f"glyco_diag_ions_normalize = {int(params.get('diag_ions_normalize', 1))}",
        f"remainder_masses = {params.get('remainder_masses', '')}",
        f"remainder_mass_allowed_res = {params.get('remainder_mass_allowed_res', 'all')}",
        f"remove_glycan_delta_mass = {_BOOL_STR[bool(params.get('remove_glycan_delta_mass', True))]}",
        f"put_glycans_to_assigned_mods = {_BOOL_STR[bool(params.get('put_glycans_to_assigned_mods', True))]}",
        f"print_full_glyco_params = {_BOOL_STR[bool(params.get('print_full_glyco_params', False))]}",
        f"print_decoys = {_BOOL_STR[bool(params.get('print_decoys', False))]}",
    ]
    glyco_db = str(params.get("glycodatabase", "") or "").strip()
    if glyco_db:
        lines.append(f"glycodatabase = {glyco_db}")
    return lines


def _diagmine_config_lines(params: Mapping[str, Any]) -> list[str]:
    diagextract = bool(params.get("run_diagextract_mode", False))
    diagmine = bool(params.get("run_diagmine_mode", False))
    lines = [
        f"run_diagextract_mode = {_BOOL_STR[diagextract]}",
        f"run_diagmine_mode = {_BOOL_STR[diagmine]}",
    ]
    if not diagmine:
        return lines
    return lines + [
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


def _render_config(
    params: Mapping[str, Any], psm: Path, spectra_dir: Path, fasta: Path | None,
) -> str:
    try:
        lines = [
            *_base_config_lines(params, psm, spectra_dir, fasta),
            *_glyco_config_lines(params),
            *_diagmine_config_lines(params),
        ]
    except TypeError as exc:
        raise ParamRefused(str(exc)) from exc
    rendered = _merge_config_lines(lines, params.get("extra_params"))
    return "\n".join(rendered) + "\n"


def _xmx_flag(params: Mapping[str, Any]) -> str:
    raw_env = os.environ.get("MSRYZEN_HEAP_MB", "").strip()  # noqa: TID251  reason: wrapper script reads pre-leased heap env
    if raw_env:
        heap_mb = max(1, int(raw_env))
        if heap_mb % 1024 == 0:
            return f"-Xmx{heap_mb // 1024}G"
        return f"-Xmx{heap_mb}m"
    raw_gb = params.get("ram_gb")
    ram_gb = max(1, int(raw_gb)) if raw_gb is not None else 16
    return f"-Xmx{ram_gb}G"


def _build_java_argv(
    ctx: Mapping[str, Any],
    params: Mapping[str, Any],
    config_path: Path,
) -> list[str]:
    roots = ctx.get("roots") or {}
    fp_root = str(roots.get("fragpipe") or "").strip()
    tools_dir = Path(fp_root) / _DEFAULT_TOOL_REL if fp_root else Path(_UNCONFIGURED)
    binary = str(ctx.get("binary") or (Path(fp_root) / _DEFAULT_JAR_REL if fp_root else _UNCONFIGURED))
    default_extra = os.pathsep.join(str(tools_dir / jar) for jar in _EXTRA_JARS)
    cp_extra = params.get("classpath_extra", default_extra)
    classpath = os.pathsep.join([binary, cp_extra]) if cp_extra else binary
    java_bin = str(ctx.get("launcher") or "java")
    return [
        java_bin,
        _xmx_flag(params),
        "-cp",
        classpath,
        "edu.umich.andykong.ptmshepherd.PTMShepherd",
        str(config_path),
    ]


def build_plan(ctx: Mapping[str, Any]) -> tuple[list[str], str]:
    """Stage psm.tsv/siblings/spectra, write ``ptmshepherd_config.txt``, and return ``(argv, config)``."""
    params = dict(ctx.get("params") or {})
    output_dir = Path(str(ctx["output_dir"]))
    all_inputs = [Path(p) for p in (ctx.get("all_inputs") or ())]
    staged_sources = ctx.get("staged_sources") or {}

    psm, mzmls, fasta = _pick_inputs(all_inputs)
    own_psm = _stage_psm_and_siblings(psm, output_dir, staged_sources, _expected_sibling_names(ctx))
    spectra_dir = _gather_spectra_dir(mzmls, output_dir)
    _check_no_spaces(own_psm, spectra_dir)

    config = _render_config(params, own_psm, spectra_dir, fasta)
    config_path = script_io.write_text_beneath(
        output_dir, "ptmshepherd_config.txt", config, replace_symlink=False,
    )
    argv = _build_java_argv(ctx, params, config_path)
    return argv, config


def main(cli_args: list[str] | None = None) -> int:
    """Entrypoint supporting ``--context <json>`` and optional ``--dry-run <json>``."""
    parser = argparse.ArgumentParser(description="PTM-Shepherd wrapper script")
    parser.add_argument("--context", required=True)
    parser.add_argument("--dry-run", dest="dry_run", default=None)
    ns = parser.parse_args(cli_args)

    try:
        ctx = json.loads(Path(ns.context).read_text(encoding="utf-8"))
        inner_argv, config = build_plan(ctx)
    except WrapperError as exc:
        err_type = getattr(exc, "error_type", None)
        if err_type is None:
            print(str(exc), file=sys.stderr)
            return 1
        print(json.dumps({"error": {"type": err_type, "message": str(exc)}}, ensure_ascii=False), file=sys.stderr)
        return 2
    except (ValueError, TypeError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    if ns.dry_run:
        payload = {"kind": "list", "inner_argv": inner_argv, "files": {"ptmshepherd_config.txt": config}}
        dry_p = Path(ns.dry_run)
        script_io.write_text_beneath(dry_p.parent, dry_p.name, json.dumps(payload, ensure_ascii=False))
        return 0

    return subprocess.run(inner_argv, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
