"""Hooks of the builtin tool diann (see tool.yaml `hooks:`)."""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from topdown_agent.service import roots
from topdown_agent.service.hookkit import extra_argv as _extra_argv
from topdown_agent.service.hookkit import previewing as _previewing
from topdown_agent.service.models import InputError, ParamError, ToolProgress
from topdown_agent.service.tooldefs.graph import GraphView, Issue, StepView


def build_command(
    params: dict[str, Any], inputs: tuple[Path, ...], output_dir: Path
) -> list[str]:
    """Not declarable: inputs back --lib/--fasta, each spectra file adds --f, the temp dir is made and guarded."""
    binary = str(params.get("binary_path") or roots.resolve_ref_or_placeholder("fragpipe", "diann/diann-1.8.1.8"))
    library = str(params.get("library_path") or "").strip()
    if not library:
        # Hybrid mode: upstream easypqp produces library.tsv as an input.
        lib_inputs = [
            p for p in inputs
            if p.suffix.lower() == ".tsv" and "library" in p.name.lower()
        ]
        if lib_inputs:
            library = str(lib_inputs[0])

    fasta = str(params.get("fasta_path") or "").strip()
    if not fasta:
        fasta_inputs = [p for p in inputs if p.suffix.lower() in (".fasta", ".fas", ".fa")]
        if fasta_inputs:
            fasta = str(fasta_inputs[0])
    fasta_search = bool(params.get("fasta_search", False))

    # Library-free mode digests the FASTA in silico, so a spectral library is
    # optional there; every other mode still needs one.
    if not library and not fasta_search:
        raise InputError(
            "diann requires `library_path` (.tsv / .speclib), or set `fasta_search=true` "
            "with `fasta_path` for a library-free search"
        )
    if fasta_search and not fasta:
        raise InputError("diann fasta_search=true requires `fasta_path` (or a .fasta input)")
    if library and not Path(library).exists():
        raise InputError(f"diann library_path does not exist: {library}")
    mzmls = [p for p in inputs if p.suffix.lower() in (".mzml", ".mzxml", ".d", ".raw")]
    if not mzmls:
        raise InputError("diann requires at least one spectra input (.mzML/.mzXML/.d/.raw)")

    argv: list[str] = [binary]
    for mz in mzmls:
        argv += ["--f", str(mz)]
    if library:
        argv += ["--lib", library]
    argv += [
        "--threads",     str(int(v) if (v := params.get("threads")) is not None else 8),
        "--verbose",     "1",
        "--out",         str(output_dir / "report.tsv"),
        "--qvalue",      f"{float(params.get('precursor_qvalue', 0.01))}",
        "--matrix-qvalue", f"{float(params.get('protein_qvalue', 0.01))}",
    ]
    # FragPipe never sends --matrix-spec-q; DIA-NN's own default is "no
    # run-specific filter", which is exactly what we used to spell out as 1.0.
    # Only pass it when someone actually asked for a cutoff.
    if (spec_q := params.get("matrix_spec_qvalue")) is not None:
        argv += ["--matrix-spec-q", f"{float(spec_q)}"]
    if params.get("matrices", True):
        argv.append("--matrices")
    if params.get("mbr", False):
        argv.append("--reanalyse")
    if params.get("relaxed_protein_inference", False):
        argv.append("--relaxed-prot-inf")
    if params.get("no_protein_inference", False):
        argv.append("--no-prot-inf")
    # NOTE: `skip_quant` used to emit `--no-quant`, which DIA-NN 1.8.x does not
    # recognise (it prints "unrecognised option" and runs quantification
    # anyway). The real switches are --no-quant-files / --quant-only.
    if params.get("no_quant_files", False):
        argv.append("--no-quant-files")
    if params.get("quant_only", False):
        argv.append("--quant-only")
    if fasta:
        argv += ["--fasta", fasta]

    # Library-free / library-generation.
    if fasta_search:
        argv.append("--fasta-search")
    if params.get("gen_spec_lib", False):
        argv.append("--gen-spec-lib")
        out_lib = str(params.get("out_lib") or "").strip() or str(output_dir / "report-lib.tsv")
        argv += ["--out-lib", out_lib]
    elif str(params.get("out_lib") or "").strip():
        argv += ["--out-lib", str(params["out_lib"]).strip()]
    if params.get("predictor", False):
        argv.append("--predictor")
    if cut := str(params.get("cut") or "").strip():
        argv += ["--cut", cut]
    for key, flag, caster in (
        ("missed_cleavages", "--missed-cleavages", int),
        ("min_pep_len",      "--min-pep-len",      int),
        ("max_pep_len",      "--max-pep-len",      int),
        ("min_pr_mz",        "--min-pr-mz",        float),
        ("max_pr_mz",        "--max-pr-mz",        float),
        ("min_pr_charge",    "--min-pr-charge",    int),
        ("max_pr_charge",    "--max-pr-charge",    int),
        ("min_fr_mz",        "--min-fr-mz",        float),
        ("max_fr_mz",        "--max-fr-mz",        float),
        ("max_var_mods",     "--var-mods",         int),
        ("mass_acc",         "--mass-acc",         float),
        ("mass_acc_ms1",     "--mass-acc-ms1",     float),
        ("scan_window",      "--window",           int),
        ("pg_level",         "--pg-level",         int),
    ):
        value = params.get(key)
        if value is not None and value != "":
            argv += [flag, str(caster(value))]
    for key, flag in (
        ("met_excision",     "--met-excision"),
        ("unimod4",          "--unimod4"),
        ("unimod35",         "--unimod35"),
        ("smart_profiling",  "--smart-profiling"),
        ("peak_center",      "--peak-center"),
        ("no_ifs_removal",   "--no-ifs-removal"),
        ("report_lib_info",  "--report-lib-info"),
        ("individual_mass_acc", "--individual-mass-acc"),
        ("individual_windows",  "--individual-windows"),
        ("no_maxlfq",        "--no-maxlfq"),
        ("no_normalization", "--no-norm"),
        ("il_eq",            "--il-eq"),
        ("reannotate",       "--reannotate"),
    ):
        if params.get(key, False):
            argv.append(flag)
    for entry in str(params.get("var_mods") or "").split(";"):
        mod = entry.strip()
        if mod:
            argv += ["--var-mod", mod]
    # DIA-NN's own default puts the .quant files beside the inputs, so --temp is fixed to this
    # node's directory: a `temp_dir` may name a folder inside it, never elsewhere,
    # and extra_cmdline may not override it.
    # Containment resolves links: a staged input is a link into the user's data (sample.d).
    from topdown_agent.path_bounds import is_within
    from topdown_agent.service import beneath_io
    temp_dir = str(params.get("temp_dir") or "").strip() or "diann_temp"
    temp_path = Path(os.path.normpath(output_dir / temp_dir))
    try:
        rel_temp = beneath_io.rel_from_path(output_dir, temp_path, allow_root=True)
    except beneath_io.BeneathPathError as exc:
        raise InputError(f"diann temp_dir 必须在本节点目录内（{output_dir}），不能是 {temp_dir}") from exc
    if not is_within(output_dir, temp_path):
        raise InputError(f"diann temp_dir 必须在本节点目录内（{output_dir}），不能是 {temp_dir}")
    extra = _extra_argv(params.get("extra_cmdline"))
    # One shlex item may hold "--temp X" (DIA-NN 1.8.1.8 reads it); only exact lowercase
    # "--temp" is recognised by it, though case is ignored here anyway.
    if any(re.match(r"\s*--temp(\s|=|$)", a, re.I) for a in extra):
        raise InputError("diann 的 --temp 固定在本节点目录，extra_cmdline 里不能再写 --temp；需要时改用 temp_dir")
    if any(re.match(r"\s*--cfg(\s|=|$)", a, re.I) for a in extra):
        raise InputError("diann 的 extra_cmdline 里不能用 --cfg：配置文件里可以写 --temp，"
                         "把临时文件引到本节点目录之外；请把需要的选项直接写进 extra_cmdline")
    if not _previewing():
        try:
            beneath_io.ensure_root_dir(output_dir)
            beneath_io.mkdir_p(output_dir, rel_temp)
        except (beneath_io.BeneathPathError, OSError) as exc:
            raise InputError(f"diann temp_dir 必须在本节点目录内（{output_dir}），不能是 {temp_dir}") from exc
    argv += ["--temp", str(temp_path)]

    argv.extend(extra)
    return argv


def parse_progress(
    line: str, params: dict[str, Any], status: str, elapsed: float
) -> ToolProgress | None:
    del params, status
    if not any(t in line for t in ("Loading", "Processing", "Identif",
                                    "Quantify", "Writing", "Cross-run",
                                    "report.tsv", "Done")):
        return None
    return ToolProgress(
        tool="diann",
        status="completed" if "Done" in line else "running",
        message=line.strip()[:120],
        timestamp="",
        elapsed_seconds=elapsed,
        last_log_line=line.strip()[:200],
    )


def _sniff_diann_library(path: Path, version: str = "1.8.2-beta8") -> str | None:
    from topdown_agent.service.input_formats import validate_diann_library_format
    return validate_diann_library_format(path, version)


def validate_inputs(
    inputs: tuple[Path, ...], params: dict[str, Any]
) -> None:
    if not inputs:
        raise InputError("diann requires at least one spectra input")
    spectra = [p for p in inputs if p.suffix.lower() in (".mzml", ".mzxml", ".d", ".raw")]
    lib_inputs = [
        p for p in inputs
        if p.suffix.lower() == ".tsv" and "library" in p.name.lower()
    ]
    fasta_inputs = [p for p in inputs if p.suffix.lower() in (".fasta", ".fas", ".fa")]
    # A library.tsv (or, for library-free searches, a fasta) supplied via
    # inputs is the only legal non-spectra type; anything else is a
    # misconfiguration.
    extras = [
        p for p in inputs
        if p not in spectra and p not in lib_inputs and p not in fasta_inputs
    ]
    if extras:
        raise InputError(
            f"diann inputs must be .mzML/.mzXML/.d/.raw, library*.tsv or .fasta "
            f"(got {extras[0].name})"
        )
    if not spectra:
        raise InputError("diann requires at least one spectra input (.mzML/.mzXML/.d/.raw)")
    for p in inputs:
        if not p.exists():
            raise InputError(f"input does not exist: {p}")
    lib_param = str(params.get("library_path") or "").strip()
    fasta_param = str(params.get("fasta_path") or "").strip()
    if not lib_param and not lib_inputs:
        # Library-free (--fasta-search) digests the fasta in silico instead.
        if params.get("fasta_search", False):
            if not fasta_param and not fasta_inputs:
                raise ParamError(
                    "fasta_search=true requires fasta_path (or a .fasta input)"
                )
        else:
            raise ParamError(
                "library_path param is required (or upstream easypqp must supply "
                "library*.tsv, or set fasta_search=true for a library-free search)"
            )


def preflight(step: StepView, graph: GraphView) -> list[Issue]:
    """Not declarable: after a spectral-library builder upstream, DIA-NN must still read the
    run's raw spectra (the builder's products are not spectra)."""
    if not any(graph.capable(a, "spectral_library_builder") for a in graph.ancestors(step.step_id)):
        return []
    if "workflow.raw" in {b.source for b in step.inputs}:
        return []
    return [Issue("error", "DIANN_RAW_BYPASS_REQUIRED", f"steps.{step.step_id}.inputs",
                  "DIA-NN after EasyPQP must bind spectra from workflow.raw")]
