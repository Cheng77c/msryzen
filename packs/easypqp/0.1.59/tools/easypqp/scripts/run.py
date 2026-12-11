"""Wrapper script for EasyPQP (packs/easypqp/0.1.59).

Pairs pepXML rank families to each spectra file by normalized run stem, runs one
``easypqp convert``/``convertpsm`` per spectra file, runs ``easypqp library``
with sibling ``peptide.tsv`` when present, and finishes with FragPipe's library
export helper.
"""
from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import script_io

_REFUSAL_EXIT = 2
_VALID_LABILE_MODS = frozenset({"oglyc", "nglyc", "nglyc+"})
_EXPORT_SCRIPT = Path(__file__).resolve().parent.parent / "resources" / "easypqp_lib_export.py"


class _InputError(ValueError):
    """Inputs cannot be paired or are incomplete."""


class _ParamError(ValueError):
    """Parameter value cannot be rendered."""


def _refuse(error_type: str, message: str) -> int:
    sys.stderr.write(json.dumps({"error": {"type": error_type, "message": message}}, ensure_ascii=False) + "\n")
    return _REFUSAL_EXIT


def _extra_argv(raw: Any) -> list[str]:
    text = str(raw or "").strip()
    if not text:
        return []
    try:
        return shlex.split(text)
    except ValueError as exc:
        raise _ParamError(f"extra_cmdline is not shell-parsable: {exc}") from exc


def _spectra_stem(path: Path) -> str:
    return re.sub(r"_(?:un)?calibrated$", "", path.stem)


def _pepxml_stem(path: Path) -> str:
    stem = path.name[: len(path.name) - sum(len(s) for s in path.suffixes)]
    return re.sub(r"_rank\d+$", "", re.sub(r"^interact-", "", stem))


def _pair_pepxmls(mzmls: tuple[Path, ...], pepxmls: list[Path]) -> dict[Path, list[Path]]:
    if len(pepxmls) == 1:
        return {mz: list(pepxmls) for mz in mzmls}
    paired: dict[Path, list[Path]] = {}
    for mz in mzmls:
        base = _spectra_stem(mz).casefold()
        matched = [p for p in pepxmls if _pepxml_stem(p).casefold() == base]
        if not matched:
            raise _InputError(
                f"easypqp: no pepXML matches spectra file {mz.name!r} — got "
                f"{[p.name for p in pepxmls]}. Every mzML needs its own "
                "interact-<run>[_rank<N>].pep.xml.",
            )
        paired[mz] = matched
    return paired


def _classify_inputs(
    raw_inputs: list[str],
    *,
    from_psm: bool,
) -> tuple[list[Path], Path, tuple[Path, ...]]:
    paths = tuple(Path(p) for p in raw_inputs)
    pepxmls = sorted((p for p in paths if p.name.lower().endswith(".pep.xml")), key=lambda p: p.name)
    psm_tsv = next((p for p in paths if p.name.lower() == "psm.tsv"), None)
    mzmls = tuple(p for p in paths if p.suffix.lower() in (".mzml", ".mzxml"))
    if psm_tsv is None or not mzmls or (not pepxmls and not from_psm):
        raise _InputError(
            "easypqp convertpsm requires (≥1 mzML, psm.tsv)"
            if from_psm
            else "easypqp requires (interact.pep.xml, ≥1 mzML, psm.tsv)",
        )
    return pepxmls, psm_tsv, mzmls


def _bool_flag(flag_on: str, flag_off: str, value: bool) -> list[str]:
    return [flag_on] if value else [flag_off]


def _append_convert_options(
    argv: list[str],
    params: Mapping[str, Any],
    *,
    from_psm: bool,
    labile_mods: str,
) -> None:
    argv += _bool_flag("--enable_specific_losses", "--no-enable_specific_losses",
                       bool(params.get("enable_specific_losses", False)))
    argv += _bool_flag("--enable_unspecific_losses", "--no-enable_unspecific_losses",
                       bool(params.get("enable_unspecific_losses", False)))
    argv += _bool_flag("--enable_unannotated", "--no-enable_unannotated",
                       bool(params.get("enable_unannotated", False)))
    argv += _bool_flag("--enable_massdiff", "--no-enable_massdiff",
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


def _build_convert_steps(
    prog: list[str],
    params: Mapping[str, Any],
    mzmls: tuple[Path, ...],
    pepxml_by_mzml: Mapping[Path, list[Path]],
    psm_tsv: Path,
    pickle_dir: Path,
) -> tuple[list[list[str]], list[str]]:
    from_psm = bool(params.get("convert_from_psm", False))
    labile_mods = str(params.get("labile_mods") or "").strip()
    if labile_mods and labile_mods not in _VALID_LABILE_MODS:
        raise _ParamError(f"labile_mods must be one of oglyc/nglyc/nglyc+, got {labile_mods!r}")
    frag_type_args = ["--fragment_types", repr([str(t) for t in (params.get("fragment_types") or ("b", "y"))])]
    frag_charge_args = ["--fragment_charges", repr([int(c) for c in (params.get("fragment_charges") or (1, 2, 3, 4))])]
    convert_cmds: list[list[str]] = []
    pkl_paths: list[str] = []
    for mz in mzmls:
        psms_pkl = pickle_dir / f"{mz.stem}.psmpkl"
        peaks_pkl = pickle_dir / f"{mz.stem}.peakpkl"
        if from_psm:
            source_args = ["--psm", str(psm_tsv)]
        else:
            run_pepxmls = pepxml_by_mzml[mz]
            source_args = [
                "--pepxml",
                str(run_pepxmls[0]) if len(run_pepxmls) == 1 else repr([str(p) for p in run_pepxmls]),
            ]
        argv = [
            *prog, "convertpsm" if from_psm else "convert",
            *source_args,
            "--spectra", str(mz),
            "--psms", str(psms_pkl),
            "--peaks", str(peaks_pkl),
            "--max_delta_unimod", str(params["max_delta_unimod"]),
            "--max_delta_ppm", str(params["max_delta_ppm"]),
            *frag_type_args,
            *frag_charge_args,
        ]
        _append_convert_options(argv, params, from_psm=from_psm, labile_mods=labile_mods)
        convert_cmds.append(argv)
        pkl_paths.extend((str(psms_pkl), str(peaks_pkl)))
    return convert_cmds, pkl_paths


def _append_library_options(argv: list[str], params: Mapping[str, Any]) -> None:
    argv += [
        "--perform_rt_calibration",
        "True" if params.get("perform_rt_calibration", True) else "False",
        "--perform_im_calibration",
        "True" if params.get("perform_im_calibration", True) else "False",
    ]
    argv += _bool_flag("--nofdr", "--no-fdr-filtering", bool(params.get("nofdr", False)))
    argv += _bool_flag("--diannpqp", "--no-diann-pqp", bool(params.get("diannpqp", False)))
    argv += _bool_flag("--proteotypic", "--no-proteotypic", bool(params.get("proteotypic", True)))
    argv += _bool_flag("--consensus", "--no-consensus", bool(params.get("consensus", True)))
    for key, flag in (
        ("rt_reference", "--rt_reference"),
        ("rt_filter", "--rt_filter"),
        ("im_reference", "--im_reference"),
        ("im_filter", "--im_filter"),
    ):
        if value := str(params.get(key) or "").strip():
            argv += [flag, value]
    for key, flag, caster in (
        ("rt_psm_fdr_threshold", "--rt_psm_fdr_threshold", float),
        ("im_psm_fdr_threshold", "--im_psm_fdr_threshold", float),
        ("min_peptides", "--min_peptides", int),
    ):
        value = params.get(key)
        if value is not None:
            argv += [flag, str(caster(value))]
    if pi0 := str(params.get("pi0_lambda") or "").strip():
        parts = pi0.replace(",", " ").split()
        if len(parts) != 3:
            raise _ParamError(f"pi0_lambda needs three values (<START> <END> <STEPS>), got {pi0!r}")
        argv += ["--pi0_lambda", *parts]
    argv += _extra_argv(params.get("extra_library_cmdline"))


def _build_library_argv(
    prog: list[str],
    params: Mapping[str, Any],
    psm_tsv: Path,
    output_dir: Path,
    pkl_paths: list[str],
) -> list[str]:
    peptide_tsv = psm_tsv.parent / "peptide.tsv"
    argv = [
        *prog, "library",
        "--out", str(output_dir / "easypqp_lib_openswath.tsv"),
        "--psmtsv", str(psm_tsv),
        *(["--peptidetsv", str(peptide_tsv)] if peptide_tsv.exists() else []),
        "--rt_lowess_fraction", str(params["rt_lowess_fraction"]),
        "--im_lowess_fraction", str(params["im_lowess_fraction"]),
        "--psm_fdr_threshold", str(params["psm_fdr_threshold"]),
        "--peptide_fdr_threshold", str(params["peptide_fdr_threshold"]),
        "--protein_fdr_threshold", str(params["protein_fdr_threshold"]),
        "--peptide_plot", str(output_dir / "easypqp_peptide_report.pdf"),
        "--protein_plot", str(output_dir / "easypqp_protein_report.pdf"),
    ]
    _append_library_options(argv, params)
    argv += pkl_paths
    return argv


def _build_plan(ctx: Mapping[str, Any]) -> tuple[list[dict[str, Any]], Path]:
    params: dict[str, Any] = dict(ctx.get("params") or {})
    output_dir = Path(str(ctx["output_dir"]))
    from_psm = bool(params.get("convert_from_psm", False))
    pepxmls, psm_tsv, mzmls = _classify_inputs(list(ctx.get("all_inputs") or ()), from_psm=from_psm)
    pepxml_by_mzml = {} if from_psm else _pair_pepxmls(mzmls, pepxmls)
    binary = str(ctx.get("binary") or "easypqp")
    launcher = str(ctx.get("launcher") or "").strip()
    prog = [launcher, binary] if launcher else [binary]
    pickle_dir = output_dir / "pickles"
    convert_cmds, pkl_paths = _build_convert_steps(prog, params, mzmls, pepxml_by_mzml, psm_tsv, pickle_dir)
    library_argv = _build_library_argv(prog, params, psm_tsv, output_dir, pkl_paths)
    export_argv = [sys.executable, str(_EXPORT_SCRIPT), str(output_dir), str(psm_tsv)]
    steps: list[dict[str, Any]] = [
        {"mkdir": str(pickle_dir)},
        *({"run": cmd} for cmd in (*convert_cmds, library_argv, export_argv)),
    ]
    return steps, output_dir


def main(argv: list[str] | None = None) -> int:
    """Entry point supporting ``--context <json>`` and optional ``--dry-run <json>``."""
    parser = argparse.ArgumentParser(description="EasyPQP wrapper")
    parser.add_argument("--context", required=True)
    parser.add_argument("--dry-run", dest="dry_run", default=None)
    ns = parser.parse_args(argv)

    ctx = json.loads(Path(ns.context).read_text(encoding="utf-8"))
    try:
        steps, output_dir = _build_plan(ctx)
    except _InputError as exc:
        return _refuse("InputError", str(exc))
    except (_ParamError, TypeError, ValueError) as exc:
        return _refuse("ParamError", str(exc))

    if ns.dry_run:
        dry_p = Path(ns.dry_run)
        payload = {"kind": "plan", "steps": steps}
        script_io.write_text_beneath(dry_p.parent, dry_p.name, json.dumps(payload, ensure_ascii=False))
        return 0

    script_io.ensure_dir_beneath(output_dir, "pickles")
    for entry in steps:
        if "run" not in entry:
            continue
        proc = subprocess.run([str(t) for t in entry["run"]], cwd=str(output_dir), check=False)
        if proc.returncode != 0:
            return proc.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
