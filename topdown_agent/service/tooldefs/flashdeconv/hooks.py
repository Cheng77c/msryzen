"""Hooks of the builtin tool flashdeconv (see tool.yaml `hooks:`)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from topdown_agent.service.hookkit import extra_argv as _extra_argv
from topdown_agent.service.hookkit import require_file as _require_file
from topdown_agent.service.models import FieldError

# ---------------------------------------------------------------------------
# FLASHDeconv (OpenMS)

# Progress lines look like "  0.11 % ", "  4.11 % ", emitted via \r overrides.
# The runner splits on \r/\n/\r\n so each percent appears as its own logical line.


def validate_inputs(inputs: tuple[Path, ...], params: dict[str, Any]) -> None:
    del params
    if len(inputs) != 1:
        raise ValueError("flashdeconv requires exactly one input file")
    path = inputs[0]
    errors: list[FieldError] = []
    _require_file(path, "input_files[0]", errors)
    if path.suffix.lower() != ".mzml":
        errors.append(FieldError(field="input_files[0]", code="UNSUPPORTED_EXTENSION", message="flashdeconv only accepts .mzML inputs"))
    if errors:
        raise ValueError("flashdeconv input validation failed: " + "; ".join(err.message for err in errors))


def _flashdeconv_output_paths(stem: str, params: dict[str, Any], output_dir: Path) -> dict[str, Path]:
    """Compute the FLASHDeconv output filenames under output_dir.

    Naming follows the TopFD convention so downstream TopPIC ingest is identical
    regardless of which deconvolver produced the files.
    """
    return {
        "tsv":            output_dir / f"{stem}.tsv",
        "msalign1":       output_dir / f"{stem}_ms1.msalign",
        "msalign2":       output_dir / f"{stem}_ms2.msalign",
        "feature1":       output_dir / f"{stem}_ms1.feature",
        "feature2":       output_dir / f"{stem}_ms2.feature",
        "spec1_tsv":      output_dir / f"{stem}_spec1.tsv",
        "spec2_tsv":      output_dir / f"{stem}_spec2.tsv",
        "spec3_tsv":      output_dir / f"{stem}_spec3.tsv",
        "spec4_tsv":      output_dir / f"{stem}_spec4.tsv",
        "deconv_mzml":    output_dir / f"{stem}_deconv.mzML",
        "annotated_mzml": output_dir / f"{stem}_annotated.mzML",
        "quant_tsv":      output_dir / f"{stem}_quant.tsv",
    }


def build_command(params: dict[str, Any], inputs: tuple[Path, ...], output_dir: Path) -> list[str]:
    """Not declarable: switch-gated output flags carry derived `<stem>_*` paths; list params expand per item."""
    binary = str(params.get("binary_path", "FLASHDeconv"))
    cmd = [binary]
    input_path = inputs[0]
    stem = input_path.stem
    out = _flashdeconv_output_paths(stem, params, output_dir)
    # Mandatory I/O — always emit
    cmd.extend(["-in", str(input_path)])
    cmd.extend(["-out", str(out["tsv"])])

    # TopFD-compatible outputs (default ON so flashdeconv can drop in for topfd)
    if params.get("write_msalign1", True):
        cmd.extend(["-out_msalign1", str(out["msalign1"])])
    if params.get("write_msalign2", True):
        cmd.extend(["-out_msalign2", str(out["msalign2"])])
    if params.get("write_feature1", True):
        cmd.extend(["-out_feature1", str(out["feature1"])])
    if params.get("write_feature2", True):
        cmd.extend(["-out_feature2", str(out["feature2"])])

    # Optional outputs (default OFF)
    if params.get("write_spec1", False):
        cmd.extend(["-out_spec1", str(out["spec1_tsv"])])
    if params.get("write_spec2", False):
        cmd.extend(["-out_spec2", str(out["spec2_tsv"])])
    if params.get("write_spec3", False):
        cmd.extend(["-out_spec3", str(out["spec3_tsv"])])
    if params.get("write_spec4", False):
        cmd.extend(["-out_spec4", str(out["spec4_tsv"])])
    if params.get("write_deconv_mzml", False):
        cmd.extend(["-out_mzml", str(out["deconv_mzml"])])
    if params.get("write_annotated_mzml", False):
        cmd.extend(["-out_annotated_mzml", str(out["annotated_mzml"])])
    if params.get("write_quant_tsv", False):
        cmd.extend(["-out_quant", str(out["quant_tsv"])])

    if params.get("keep_empty_out", False):
        cmd.append("-keep_empty_out")
    if params.get("write_detail", False):
        cmd.append("-write_detail")
    if (v := params.get("mzml_mass_charge")) is not None:
        cmd.extend(["-mzml_mass_charge", str(int(v))])

    # Range filters — only emit if user supplied a non-default value
    for key, flag in (
        ("min_mz", "-min_mz"),
        ("max_mz", "-max_mz"),
        ("min_rt", "-min_rt"),
        ("max_rt", "-max_rt"),
        ("max_ms_level", "-max_ms_level"),
    ):
        if params.get(key) is not None:
            cmd.extend([flag, str(params[key])])

    # Common TOPP options
    if (v := params.get("threads")) is not None:
        cmd.extend(["-threads", str(int(v))])
    if (v := params.get("debug")) is not None:
        cmd.extend(["-debug", str(int(v))])
    if log := params.get("log_file"):
        cmd.extend(["-log", str(log)])
    if ini := params.get("ini_file"):
        cmd.extend(["-ini", str(ini)])
    if params.get("no_progress", False):
        cmd.append("-no_progress")
    if params.get("force", False):
        cmd.append("-force")

    # FLASHDeconv algorithm parameters (-FD:*)
    for key, flag in (
        ("fd_ida_log",                "-FD:ida_log"),
        ("fd_allowed_isotope_error",  "-FD:allowed_isotope_error"),
        ("fd_precursor_ms1_window",   "-FD:precursor_MS1_window"),
        ("fd_isolation_window",       "-FD:isolation_window"),
        ("fd_merging_method",         "-FD:merging_method"),
        ("fd_merging_min_ms_level",   "-FD:merging_min_ms_level"),
        ("fd_merging_max_ms_level",   "-FD:merging_max_ms_level"),
    ):
        if params.get(key) is not None:
            cmd.extend([flag, str(params[key])])
    if params.get("fd_report_fdr", False):
        cmd.append("-FD:report_FDR")
    if params.get("fd_use_rna_averagine", False):
        cmd.append("-FD:use_RNA_averagine")

    # Spectral deconvolution parameters (-SD:*) — list params joined by spaces
    for key, flag in (
        ("sd_min_mass",         "-SD:min_mass"),
        ("sd_max_mass",         "-SD:max_mass"),
        ("sd_min_charge",       "-SD:min_charge"),
        ("sd_max_charge",       "-SD:max_charge"),
        ("sd_precursor_charge", "-SD:precursor_charge"),
        ("sd_precursor_mz",     "-SD:precursor_mz"),
    ):
        if params.get(key) is not None:
            cmd.extend([flag, str(params[key])])
    for key, flag in (
        ("sd_tol",     "-SD:tol"),
        ("sd_min_cos", "-SD:min_cos"),
        ("sd_min_snr", "-SD:min_snr"),
    ):
        items = params.get(key) or ()
        if items:
            cmd.append(flag)
            cmd.extend(str(item) for item in items)

    # Feature tracing parameters (-ft:*)
    for key, flag in (
        ("ft_mass_error_ppm",        "-ft:mass_error_ppm"),
        ("ft_ion_mobility_tolerance", "-ft:ion_mobility_tolerance"),
        ("ft_quant_method",          "-ft:quant_method"),
        ("ft_min_sample_rate",       "-ft:min_sample_rate"),
        ("ft_min_trace_length",      "-ft:min_trace_length"),
        ("ft_max_trace_length",      "-ft:max_trace_length"),
        ("ft_min_cos",               "-ft:min_cos"),
    ):
        if params.get(key) is not None:
            cmd.extend([flag, str(params[key])])

    # Isobaric quantification parameters (-iq:*)
    if (v := params.get("iq_type")) is not None and v != "none":
        cmd.extend(["-iq:type", str(v)])
    if (v := params.get("iq_isotope_correction")) is not None:
        cmd.extend(["-iq:isotope_correction", str(v).lower()])
    if (v := params.get("iq_reporter_mz_tol")) is not None:
        cmd.extend(["-iq:reporter_mz_tol", str(v)])
    if params.get("iq_only_fully_quantified", False):
        cmd.append("-iq:only_fully_quantified")

    cmd.extend(_extra_argv(params.get("extra_cmdline")))
    return cmd
