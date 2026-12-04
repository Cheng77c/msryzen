"""Hooks of the builtin tool msconvert (see tool.yaml `hooks:`)."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from topdown_agent.service.hookkit import read_head as _read_head
from topdown_agent.service.hookkit import require_file as _require_file
from topdown_agent.service.models import FieldError
from topdown_agent.service.mzml_rewrite import has_zlib_arrays
from topdown_agent.service.specs import _few, _msconvert_open_format_outfile

# ---------------------------------------------------------------------------
# Escape hatches for the long tail of tool parameters
#
# `service.validate` rejects any param not declared in `param_defs`
# (UNKNOWN_PARAM), so a knob that isn't modelled here is unreachable. Modelling
# every option of every tool is impractical (MSBooster alone has 129 keys,
# DIA-NN 229 CLI options), so each tool additionally exposes one escape hatch:
#   * CLI tools           → `extra_cmdline`  (shell-quoted argv fragment)
#   * params-file tools   → `extra_params`   ("key = value" entries)
# First-class ParamDefs stay the discoverable, validated surface; the hatch
# covers the rest without pretending to model it.


def _require_dir(path: Path, field: str, errors: list[FieldError]) -> None:
    if not path.exists():
        errors.append(FieldError(field=field, code="FILE_NOT_FOUND", message=f"{path} does not exist"))
        return
    if not path.is_dir():
        errors.append(FieldError(field=field, code="NOT_A_DIR", message=f"{path} is not a directory"))
        return
    if not any(path.iterdir()):
        errors.append(FieldError(field=field, code="EMPTY_DIR", message=f"{path} is empty"))


# ---------------------------------------------------------------------------
# msconvert


def validate_inputs(inputs: tuple[Path, ...], params: dict[str, Any]) -> None:
    errors: list[FieldError] = []
    if not inputs:
        errors.append(FieldError(field="input_files", code="EMPTY", message="msconvert requires at least one input"))
    for idx, path in enumerate(inputs):
        suffix = path.suffix.lower()
        if suffix in {".mzml", ".mzxml"}:
            _require_file(path, f"input_files[{idx}]", errors)
            if path.exists() and path.is_file() and "<?xml" not in _read_head(path, 4096):
                errors.append(FieldError(field=f"input_files[{idx}]", code="INVALID_FORMAT", message="XML header missing"))
        elif suffix in {".raw", ".wiff"}:
            _require_file(path, f"input_files[{idx}]", errors)
        elif suffix == ".d":
            _require_dir(path, f"input_files[{idx}]", errors)
        else:
            errors.append(FieldError(field=f"input_files[{idx}]", code="UNSUPPORTED_EXTENSION", message=f"unsupported extension: {suffix}"))
    if len({p.name for p in inputs}) != len(inputs):
        errors.append(FieldError(field="input_files", code="DUPLICATE_BASENAME", message="input files must have unique basenames"))
    if errors:
        raise ValueError("msconvert input validation failed: " + "; ".join(err.message for err in errors))


def build_command(params: dict[str, Any], inputs: tuple[Path, ...], output_dir: Path) -> list[str]:
    """Not declarable: the format is a flag name (`--mzML`), zlib has two spellings, an mzML input names --outfile."""
    binary = str(params.get("binary_path", "msconvert"))
    launcher = params.get("launcher_path")
    fmt = str(params.get("output_format", "mzML"))
    prefix = [str(launcher), binary] if launcher else [binary]
    cmd = [*prefix, *(str(p) for p in inputs), f"--{fmt}", "-o", str(output_dir)]
    if params.get("verbose", True):
        cmd.append("-v")
    if (v := params.get("precision")) is not None:
        cmd.append("--32" if int(v) == 32 else "--64")
    # msconvert compresses by default, so "off" has to be stated (`--zlib=off`;
    # pwiz 3.0.25323 then writes Compression-None, MS:1000576).
    cmd.append("-z" if params.get("zlib", True) else "--zlib=off")
    for item in params.get("filters", []) or []:
        cmd.extend(["--filter", str(item)])
    for item in params.get("chromatogram_filters", []) or []:
        cmd.extend(["--chromatogramFilter", str(item)])
    if ext := params.get("extension"):
        # msconvert appends the -e value to the file name as written: without the dot the
        # product is `pxd000001mgf`.
        cmd.extend(["-e", "." + str(ext).lstrip(".")])
    if "mz_precision" in params and params["mz_precision"] is not None:
        cmd.append("--mz32" if int(params["mz_precision"]) == 32 else "--mz64")
    if "inten_precision" in params and params["inten_precision"] is not None:
        cmd.append("--inten32" if int(params["inten_precision"]) == 32 else "--inten64")
    for key, flag in (
        ("numpress_linear", "--numpressLinear"),
        ("numpress_pic", "--numpressPic"),
        ("numpress_slof", "--numpressSlof"),
    ):
        if params.get(key, False):
            cmd.append(flag)
    if outfile := params.get("outfile"):
        cmd.extend(["--outfile", str(outfile)])
    elif (named := _msconvert_open_format_outfile(params, inputs, fmt)):
        cmd.extend(["--outfile", named])
    if (v := params.get("mz_truncation")) is not None:
        cmd.extend(["--mzTruncation", str(int(v))])
    if (v := params.get("inten_truncation")) is not None:
        cmd.extend(["--intenTruncation", str(int(v))])
    for key, flag in (
        ("mz_delta", "--mzDelta"),
        ("inten_delta", "--intenDelta"),
        ("mz_linear", "--mzLinear"),
        ("inten_linear", "--intenLinear"),
        ("noindex", "--noindex"),
        ("numpress_all", "--numpressAll"),
        ("single_threaded", "--singleThreaded"),
        ("continue_on_error", "--continueOnError"),
        ("merge", "--merge"),
        ("combine_ion_mobility_spectra", "--combineIonMobilitySpectra"),
        ("dda_processing", "--ddaProcessing"),
        ("gzip", "--gzip"),
        ("sim_as_spectra", "--simAsSpectra"),
        ("srm_as_spectra", "--srmAsSpectra"),
        ("ignore_calibration_scans", "--ignoreCalibrationScans"),
        ("accept_zero_length_spectra", "--acceptZeroLengthSpectra"),
        ("ignore_missing_zero_samples", "--ignoreMissingZeroSamples"),
        ("ignore_unknown_instrument_error", "--ignoreUnknownInstrumentError"),
        ("strip_location_from_source_files", "--stripLocationFromSourceFiles"),
        ("strip_version_from_software", "--stripVersionFromSoftware"),
    ):
        if params.get(key, False):
            cmd.append(flag)
    if (v := params.get("numpress_linear_abs_tol")) is not None:
        cmd.append(f"--numpressLinearAbsTol={float(v)}")
    if contact := params.get("contact_info"):
        cmd.extend(["-i", str(contact)])
    if filelist := params.get("filelist"):
        cmd.extend(["-f", str(filelist)])
    if config_file := params.get("config_file"):
        cmd.extend(["-c", str(config_file)])
    if (v := params.get("mzmlb_chunk_size")) is not None:
        cmd.extend(["--mzMLbChunkSize", str(int(v))])
    if (v := params.get("mzmlb_compression_level")) is not None:
        cmd.extend(["--mzMLbCompressionLevel", str(int(v))])
    if (v := params.get("run_index_set")) is not None:
        cmd.extend(["--runIndexSet", str(v)])
    return cmd


# What msconvert prints for a run it could not convert — and then exits 0:
#   Error writing run 1:
#   zlib error: iostream stream error
#   Conversion failed for 1 runs in day30c_1_2-C,3_01_11347.mzML.
#   Error processing file /share/lyc/MSRyzen-Data\day30c_1_2-C,3_01_11347.mzML
MSCONVERT_FAILURE_RE = re.compile(
    r"Conversion failed for \d+ runs? in (?P<failed>.+?)\.?$"
    r"|Error processing file (?P<errored>.+?)$"
)


def verify_run(output_files: tuple[str, ...], log_file: Path) -> list[str]:
    """Why a msconvert run that exited 0 still failed, if it did.

    Two independent signals, since either can be missing: the log's own
    failure lines, and an mzML / mzXML output that stops before its closing
    tag (the truncated file those failures leave behind).
    """
    from topdown_agent.service.hookkit import mz_file_closed

    reported: list[str] = []
    try:
        with log_file.open(encoding="utf-8", errors="replace") as fh:
            for line in fh:
                m = MSCONVERT_FAILURE_RE.search(line.strip())
                if m is not None:
                    reported.append(re.split(r"[\\/]", m.group("failed") or m.group("errored"))[-1])
    except OSError:
        pass
    unclosed = [Path(f).name for f in output_files
                if f.lower().endswith((".mzml", ".mzxml"))
                and Path(f).is_file() and not mz_file_closed(Path(f))]
    problems: list[str] = []
    if reported:
        problems.append("conversion failed (reported in the log despite exit code 0) for "
                        + _few(list(dict.fromkeys(reported))))
    if unclosed:
        problems.append("output is truncated (no closing tag): " + _few(unclosed))
    if not output_files:
        # An argument msconvert rejects ("invalid syntax ... for IntegerSet
        # interval") prints its usage error, writes nothing and exits 0; the
        # run completed with no product.
        problems.append("no output was written" + _last_error_line(log_file))
    return problems


def verify_params(output_files: tuple[str, ...], params: dict[str, Any]) -> list[str]:
    """Outputs whose array compression is not what the run asked for (mzML only).

    Off requested but zlib declared: the flag did nothing. On requested but
    uncompressed arrays declared: likewise. numpress arrays carry their own
    encoding terms, so with numpress requested only the "off" half is judged.
    """
    from topdown_agent.service.mzml_rewrite import has_uncompressed_arrays

    want_zlib = bool(params.get("zlib", True))
    numpress = any(params.get(k) for k in ("numpress_linear", "numpress_pic", "numpress_slof", "numpress_all"))
    wrong: list[str] = []
    for f in output_files:
        path = Path(f)
        if not f.lower().endswith(".mzml") or not path.is_file():
            continue
        if (not want_zlib and has_zlib_arrays(path)) or (
            want_zlib
            and not numpress
            and has_uncompressed_arrays(path)
            and not has_zlib_arrays(path)
        ):
            wrong.append(path.name)
    if not wrong:
        return []
    return [f"请求的压缩设置与输出不一致（请求 zlib={'开启' if want_zlib else '关闭'}）: " + _few(wrong)]


def _last_error_line(log_file: Path) -> str:
    """``: <the log's last line that reads like an error>``, or empty."""
    last = ""
    try:
        with log_file.open(encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if re.search(r"error|invalid|exception|failed|cannot|unable", line, re.I):
                    last = line.strip()
    except OSError:
        return ""
    return f": {last[:300]}" if last else ""
