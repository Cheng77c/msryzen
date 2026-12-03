"""Hooks of the builtin tool easypqp (see tool.yaml `hooks:`)."""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

from topdown_agent.service import stepplan
from topdown_agent.service.hookkit import extra_argv as _extra_argv
from topdown_agent.service.hookkit import launcher_prefix as _ip_launcher_prefix
from topdown_agent.service.hookkit import previewing as _previewing
from topdown_agent.service.models import InputError, ParamError, ToolProgress
from topdown_agent.service.stepplan import StepPlan

_EASYPQP_LIB_EXPORT = Path(__file__).parent / "resources" / "easypqp_lib_export.py"


def _easypqp_spectra_stem(path: Path) -> str:
    """`<run>_calibrated.mzML` → `<run>` (gen_con_spec_lib.py:277-278)."""
    return re.sub(r"_(?:un)?calibrated$", "", path.stem)


def _easypqp_pepxml_stem(path: Path) -> str:
    """`interact-<run>_rank3.mod.pep.xml` → `<run>` (gen_con_spec_lib.py:282-285).

    FragPipe strips *every* suffix (`common_funcs.name_no_ext`), then the
    `interact-` prefix and the `_rank<N>` tag, and pairs case-insensitively
    against the spectra basename.
    """
    stem = path.name[: len(path.name) - sum(len(s) for s in path.suffixes)]
    return re.sub(r"_rank\d+$", "", re.sub(r"^interact-", "", stem))


def _pair_easypqp_pepxmls(
    mzmls: tuple[Path, ...], pepxmls: list[Path]
) -> dict[Path, list[Path]]:
    """Map each spectra file to *all* the pepXMLs that belong to it.

    FragPipe's `pairing_pepxml_spectra_v3` + the `groupby((basename, spectra))`
    collapse right after it (gen_con_spec_lib.py:276-293, 528-531): one
    `easypqp convert` per spectra file, fed the whole rank1..rankN family of
    that run in a single `--pepxml` list. A single pepXML is paired with every
    spectra file (FragPipe's `len(pep_xmls) == 1` short-circuit).
    """
    if len(pepxmls) == 1:
        return {mz: list(pepxmls) for mz in mzmls}
    paired: dict[Path, list[Path]] = {}
    for mz in mzmls:
        base = _easypqp_spectra_stem(mz).casefold()
        matched = [p for p in pepxmls if _easypqp_pepxml_stem(p).casefold() == base]
        if not matched:
            raise InputError(
                f"easypqp: no pepXML matches spectra file {mz.name!r} — got "
                f"{[p.name for p in pepxmls]}. Every mzML needs its own "
                "interact-<run>[_rank<N>].pep.xml."
            )
        paired[mz] = matched
    return paired


def build_command(
    params: dict[str, Any], inputs: tuple[Path, ...], output_dir: Path
) -> list[str]:
    """Not declarable: one convert step per mzML, fed the pepXMLs paired to it by run name.

    List params go in as Python literals; `easypqp library` and the FragPipe export end the plan."""
    from_psm = bool(params.get("convert_from_psm", False))
    # Inputs arrive in DAG-edge order and report emits several .tsv; pick each
    # role by name/suffix rather than position.
    pepxmls = sorted(
        (p for p in inputs if p.name.lower().endswith(".pep.xml")), key=lambda p: p.name
    )
    psm_tsv = next((p for p in inputs if p.name.lower() == "psm.tsv"), None)
    mzmls = tuple(p for p in inputs if p.suffix.lower() in (".mzml", ".mzxml"))
    if psm_tsv is None or not mzmls or (not pepxmls and not from_psm):
        raise InputError(
            "easypqp requires (interact.pep.xml, ≥1 mzML, psm.tsv)"
            if not from_psm else "easypqp convertpsm requires (≥1 mzML, psm.tsv)"
        )
    # `convertpsm` never reads a pepXML, so don't demand a pairing for it.
    pepxml_by_mzml = (
        {} if from_psm else _pair_easypqp_pepxmls(mzmls, pepxmls)
    )
    labile_mods = str(params.get("labile_mods") or "").strip()
    if labile_mods and labile_mods not in ("oglyc", "nglyc", "nglyc+"):
        raise ParamError(
            f"labile_mods must be one of oglyc/nglyc/nglyc+, got {labile_mods!r}"
        )
    if not _previewing():
        from topdown_agent.service import beneath_io
        beneath_io.ensure_root_dir(output_dir)
    pickle_dir = output_dir / "pickles"

    binary = str(params.get("binary_path") or "easypqp")
    # Windows bundle: easypqp is a script run by the bundled python.exe from its own
    # environment (launcher_path); Linux: the console script itself.
    prog = _ip_launcher_prefix({**params, "binary_path": binary})
    # easypqp's --fragment_types/--fragment_charges use a PythonLiteralOption:
    # the value must be a Python list-literal string, e.g. "['b', 'y']".
    frag_type_args = [
        "--fragment_types",
        repr([str(t) for t in (params.get("fragment_types") or ("b", "y"))]),
    ]
    frag_charge_args = [
        "--fragment_charges",
        repr([int(c) for c in (params.get("fragment_charges") or (1, 2, 3, 4))]),
    ]

    def _maybe(flag_on: str, flag_off: str, value: bool) -> list[str]:
        return [flag_on] if value else [flag_off]

    convert_cmds: list[list[str]] = []
    pkl_paths: list[str] = []
    for mz in mzmls:
        # easypqp `library` discovers pickles by the `.psmpkl`/`.peakpkl` tags
        # in the filename — not arbitrary names.
        psms_pkl = pickle_dir / f"{mz.stem}.psmpkl"
        peaks_pkl = pickle_dir / f"{mz.stem}.peakpkl"
        # `convertpsm` reads Philosopher's psm.tsv; `convert` reads the
        # validator's pepXML. Same option surface otherwise, except the glyco
        # knobs (--decoy_prefix / --labile_mods / --max_glycan_q), which exist
        # on `convertpsm` alone.
        if from_psm:
            source_args = ["--psm", str(psm_tsv)]
        else:
            # `--pepxml` takes either one path or a Python list literal of
            # paths; a DIA search reports rank1..rankN and FragPipe feeds the
            # whole family to one convert call. Keeping only rank1 drops every
            # rank2+ PSM from the library, because `easypqp library` joins the
            # pickles to psm.tsv on `<run>_<scan>_rank<N>` (library.py:129-134)
            # and the missing ranks simply never match.
            run_pepxmls = pepxml_by_mzml[mz]
            source_args = [
                "--pepxml",
                str(run_pepxmls[0]) if len(run_pepxmls) == 1
                else repr([str(p) for p in run_pepxmls]),
            ]
        argv = [
            *prog, "convertpsm" if from_psm else "convert",
            *source_args,
            "--spectra", str(mz),
            "--psms", str(psms_pkl),
            "--peaks", str(peaks_pkl),
            "--max_delta_unimod", str(params["max_delta_unimod"]),
            "--max_delta_ppm",    str(params["max_delta_ppm"]),
            *frag_type_args,
            *frag_charge_args,
        ]
        argv += _maybe("--enable_specific_losses", "--no-enable_specific_losses",
                       bool(params.get("enable_specific_losses", False)))
        argv += _maybe("--enable_unspecific_losses", "--no-enable_unspecific_losses",
                       bool(params.get("enable_unspecific_losses", False)))
        argv += _maybe("--enable_unannotated", "--no-enable_unannotated",
                       bool(params.get("enable_unannotated", False)))
        argv += _maybe("--enable_massdiff", "--no-enable_massdiff",
                       bool(params.get("enable_massdiff", False)))
        if (max_psm_pep := params.get("max_psm_pep")) is not None:
            argv += ["--max_psm_pep", str(max_psm_pep)]
        if unimod_xml := str(params.get("unimod_xml") or "").strip():
            argv += ["--unimod", unimod_xml]
        if exclude_range := str(params.get("exclude_range") or "").strip():
            argv += ["--exclude-range", exclude_range]
        if (digits := params.get("precision_digits")) is not None:
            argv += ["--precision_digits", str(int(digits))]
        if from_psm:
            argv += ["--decoy_prefix", str(params.get("decoy_prefix") or "rev_")]
            if labile_mods:
                argv += ["--labile_mods", labile_mods]
            argv += ["--max_glycan_q", str(params.get("max_glycan_q", 1.0))]
        argv += _extra_argv(params.get("extra_convert_cmdline"))
        convert_cmds.append(argv)
        pkl_paths.append(str(psms_pkl))
        pkl_paths.append(str(peaks_pkl))

    # easypqp library requires psm.tsv AND its sibling peptide.tsv (both written
    # together by philosopher-report); with --psmtsv but no --peptidetsv it
    # aborts with "There is a psm.tsv but no peptide.tsv." Derive the sibling.
    peptide_tsv = psm_tsv.parent / "peptide.tsv"
    library_argv = [
        *prog, "library",
        "--out", str(output_dir / "easypqp_lib_openswath.tsv"),
        "--psmtsv", str(psm_tsv),
        *(["--peptidetsv", str(peptide_tsv)] if peptide_tsv.exists() else []),
        "--rt_lowess_fraction",     str(params["rt_lowess_fraction"]),
        "--im_lowess_fraction",     str(params["im_lowess_fraction"]),
        "--psm_fdr_threshold",      str(params["psm_fdr_threshold"]),
        "--peptide_fdr_threshold",  str(params["peptide_fdr_threshold"]),
        "--protein_fdr_threshold",  str(params["protein_fdr_threshold"]),
        "--peptide_plot", str(output_dir / "easypqp_peptide_report.pdf"),
        "--protein_plot", str(output_dir / "easypqp_protein_report.pdf"),
    ]
    # FragPipe never passes these (easypqp defaults both to True) and the
    # export below needs the `easypqp_rt_alignment_*.alignment_pkl` that only
    # RT calibration writes. A single run is *not* a reason to skip alignment:
    # the run aligns against itself and the self-merge keeps every peptide.
    library_argv += [
        "--perform_rt_calibration",
        "True" if params.get("perform_rt_calibration", True) else "False",
        "--perform_im_calibration",
        "True" if params.get("perform_im_calibration", True) else "False",
    ]
    library_argv += _maybe("--nofdr", "--no-fdr-filtering",
                           bool(params.get("nofdr", False)))
    library_argv += _maybe("--diannpqp", "--no-diann-pqp",
                           bool(params.get("diannpqp", False)))
    library_argv += _maybe("--proteotypic", "--no-proteotypic",
                           bool(params.get("proteotypic", True)))
    library_argv += _maybe("--consensus", "--no-consensus",
                           bool(params.get("consensus", True)))
    for key, flag in (
        ("rt_reference", "--rt_reference"),
        ("rt_filter",    "--rt_filter"),
        ("im_reference", "--im_reference"),
        ("im_filter",    "--im_filter"),
    ):
        if value := str(params.get(key) or "").strip():
            library_argv += [flag, value]
    for key, flag, caster in (
        ("rt_psm_fdr_threshold", "--rt_psm_fdr_threshold", float),
        ("im_psm_fdr_threshold", "--im_psm_fdr_threshold", float),
        ("min_peptides",         "--min_peptides",         int),
    ):
        value = params.get(key)
        if value is not None:
            library_argv += [flag, str(caster(value))]
    # --pi0_lambda takes three positional floats.
    if pi0 := str(params.get("pi0_lambda") or "").strip():
        parts = pi0.replace(",", " ").split()
        if len(parts) != 3:
            raise ParamError(
                f"pi0_lambda needs three values (<START> <END> <STEPS>), got {pi0!r}"
            )
        library_argv += ["--pi0_lambda", *parts]
    library_argv += _extra_argv(params.get("extra_library_cmdline"))
    library_argv += pkl_paths

    # FragPipe post-processes easypqp's output before DIA-NN ever sees it
    # (gen_con_spec_lib.py:578 → easypqp_lib_export). Without it the library
    # carries no FragmentType/FragmentCharge/... columns, DIA-NN falls back to
    # regenerating every transition from the modified sequence, and any
    # modification it cannot name aborts the run with SIGSEGV.
    export_argv = [
        sys.executable, str(_EASYPQP_LIB_EXPORT), str(output_dir), str(psm_tsv)
    ]

    # No `mkdir.exe` on Windows: the directory is made in-process (its parent,
    # output_dir, exists by the time the plan runs).
    cmds = convert_cmds + [library_argv, export_argv]
    return StepPlan((stepplan.MakeDir(str(pickle_dir)), *(stepplan.run(c) for c in cmds)))


def parse_progress(
    line: str, params: dict[str, Any], status: str, elapsed: float
) -> ToolProgress | None:
    del params, status
    keywords = ("Converting", "PSMs after", "library", "Aligning", "Calibration", "Writing")
    if not any(k in line for k in keywords):
        return None
    return ToolProgress(
        tool="easypqp",
        status="running",
        message=line.strip()[:120],
        timestamp="",
        elapsed_seconds=elapsed,
        last_log_line=line.strip()[:200],
    )


def validate_inputs(
    inputs: tuple[Path, ...], params: dict[str, Any]
) -> None:
    from_psm = bool(params.get("convert_from_psm", False))
    peps = tuple(p for p in inputs if p.name.lower().endswith(".pep.xml"))
    psm = next((p for p in inputs if p.name.lower() == "psm.tsv"), None)
    mzmls = tuple(p for p in inputs if p.suffix.lower() in (".mzml", ".mzxml"))
    # `convertpsm` reads psm.tsv, so a pepXML is optional on that path (the DAG
    # still wires the validator in for ordering, and FragPipe still runs it).
    if psm is None or not mzmls or (not peps and not from_psm):
        raise InputError(
            "easypqp requires ("
            + ("interact.pep.xml from peptideprophet/iprophet, "
               if not from_psm else "")
            + "≥1 mzML from msconvert, psm.tsv from philosopher-report); got "
            f"{[p.name for p in inputs]}"
        )
    for p in (*peps, psm, *mzmls):
        if not p.exists():
            raise InputError(f"input does not exist: {p}")
