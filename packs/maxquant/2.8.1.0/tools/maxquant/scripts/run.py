"""Wrapper script for MaxQuant 2.8.1.0 (run.form: wrapper).

Orchestrates MaxQuant-specific mzML preprocessing (delegated to sibling
``mzml_prep``), ensures real spectra files live in ``output_dir`` when invoked
directly or in dry-run, renders ``mqpar.xml`` from the checked-in template plus
``extra_mqpar``, launches MaxQuantCmd.dll (with optional dotnet launcher), and
cleans up any temporary spectra copies created by the wrapper itself.
"""
from __future__ import annotations

import argparse
import contextlib
import errno
import json
import os
import re
import stat
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import mqpar_presets
import mzml_prep
import script_io

_MQPAR_TEMPLATE = Path(__file__).resolve().parent.parent / "resources" / "mqpar-template-2.8.1.0.xml"
_MQ_SPECTRA_EXTS = (".raw", ".d", ".mzml")
_MAX_DIR_DEPTH = 32
_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)

_ROOT_OPTIONAL_KNOBS: tuple[tuple[str, str, str], ...] = (
    ("site_fdr", "./siteFdr", "float"),
    ("max_peptide_mass", "./maxPeptideMass", "float"),
    ("min_razor_peptides", "./minRazorPeptides", "int"),
    ("min_unique_peptides", "./minUniquePeptides", "int"),
    ("min_ratio_count", "./minRatioCount", "int"),
    ("matching_time_window", "./matchingTimeWindow", "float"),
    ("alignment_time_window", "./alignmentTimeWindow", "float"),
    ("andromeda_cache_size", "./andromedaCacheSize", "int"),
    ("decoy_mode", "./decoyMode", "str"),
    ("ibaq", "./ibaq", "bool"),
    ("ibaq_log_fit", "./ibaqLogFit", "bool"),
    ("top3", "./top3", "bool"),
    ("include_contaminants", "./includeContaminants", "bool"),
    ("second_peptide", "./secondPeptide", "bool"),
    ("use_delta_score", "./useDeltaScore", "bool"),
    ("dependent_peptides", "./dependentPeptides", "bool"),
    ("match_unidentified_features", "./matchUnidentifiedFeatures", "bool"),
    ("write_mztab", "./writeMzTab", "bool"),
    ("write_all_peptides_table", "./writeAllPeptidesTable", "bool"),
    ("separate_lfq", "./separateLfq", "bool"),
    ("advanced_ratios", "./advancedRatios", "bool"),
)
_PG_OPTIONAL_KNOBS: tuple[tuple[str, str, str], ...] = (
    ("main_search_tol_ppm", "mainSearchTol", "float"),
    ("first_search_tol_ppm", "firstSearchTol", "float"),
    ("isotope_match_tol", "isotopeMatchTol", "float"),
    ("max_charge", "maxCharge", "int"),
    ("max_var_mods", "maxNmods", "int"),
    ("enzyme_mode", "enzymeMode", "int"),
    ("multiplicity", "multiplicity", "int"),
    ("max_labeled_aa", "maxLabeledAa", "int"),
    ("ms_instrument", "msInstrument", "instrument"),
    ("reporter_mass_tolerance", "reporterMassTolerance", "float"),
    ("reporter_pif", "reporterPif", "float"),
    ("reporter_normalization", "reporterNormalization", "int"),
    ("filter_pif", "filterPif", "bool"),
    ("fast_lfq", "fastLfq", "bool"),
    ("lfq_min_ratio_count", "lfqMinRatioCount", "int"),
    ("lfq_norm_type", "lfqNormType", "int"),
    ("dia_library_type", "diaLibraryType", "int"),
    ("dia_initial_prec_mass_tol_ppm", "diaInitialPrecMassTolPpm", "float"),
    ("dia_initial_frag_mass_tol_ppm", "diaInitialFragMassTolPpm", "float"),
)


class WrapperError(ValueError):
    """Refusal raised before launching MaxQuant."""


class InputRefused(WrapperError):
    """Input problem reported through the C1 stderr protocol as InputError."""

    error_type = "InputError"


class ParamRefused(WrapperError):
    """Parameter problem reported through the C1 stderr protocol as ParamError."""

    error_type = "ParamError"


@dataclass
class _DirCopyState:
    output_dir: Path
    top_name: str
    kept_files: set[str]
    kept_dirs: set[str]


def _mq_effective_instrument(params: Mapping[str, Any]) -> int:
    explicit = params.get("ms_instrument")
    if explicit is not None:
        return mqpar_presets.MQ_INSTRUMENTS[str(explicit)]
    run_type = str(params.get("lcms_run_type") or "Standard")
    default = mqpar_presets.MQ_RUN_TYPE_DEFAULTS.get(run_type, {}).get("msInstrument")
    return int(default) if default is not None else 0


def _mq_split_mods(value: object) -> list[str]:
    return [x.strip() for x in str(value or "").split(";") if x.strip()]


def _mq_set_text(parent: ET.Element, path: str, value: object) -> None:
    el = parent.find(path)
    if el is not None:
        el.text = str(value)


def _mq_repopulate(parent: ET.Element, path: str, child_tag: str, values: list[str]) -> None:
    container = parent.find(path)
    if container is None:
        return
    for child in list(container):
        container.remove(child)
    for val in values:
        ET.SubElement(container, child_tag).text = str(val)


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


def _apply_extra_mqpar(root: ET.Element, extra: Any) -> None:
    for path, value in _parse_extra_params(extra).items():
        rel = path if path.startswith(".") else f"./{path}"
        try:
            targets = root.findall(rel)
        except (SyntaxError, ValueError, KeyError, TypeError) as exc:
            raise ParamRefused(f"extra_mqpar path {path!r} is not a valid ElementTree XPath: {exc}") from exc
        if not targets:
            raise ParamRefused(
                f"extra_mqpar path {path!r} matches no element in mqpar.xml; "
                "use a path relative to the document root, e.g. 'numThreads' "
                "or 'parameterGroups/parameterGroup/maxCharge'",
            )
        for el in targets:
            el.text = value


def _format_knob(value: Any, kind: str) -> object:
    if kind == "instrument":
        return mqpar_presets.MQ_INSTRUMENTS[str(value)]
    if kind == "bool":
        return "True" if value else "False"
    if kind == "int":
        return int(value)
    if kind == "float":
        return float(value)
    return str(value)


def _apply_knobs(parent: ET.Element, params: Mapping[str, Any], knobs: tuple[tuple[str, str, str], ...]) -> None:
    for key, path, kind in knobs:
        value = params.get(key)
        if value is not None:
            _mq_set_text(parent, path, _format_knob(value, kind))


def _patch_root_fields(
    root: ET.Element,
    params: Mapping[str, Any],
    raw_files: tuple[Path, ...],
    experiments: tuple[str, ...] | None = None,
) -> None:
    _mq_set_text(root, "./fastaFiles/FastaFileInfo/fastaFilePath", params["fasta_path"])
    _mq_set_text(root, "./fastaFiles/FastaFileInfo/identifierParseRule",
                 params.get("fasta_identifier_parse_rule", r">(\S+)"))
    _mq_set_text(root, "./fastaFiles/FastaFileInfo/taxonomyParseRule", "")

    _mq_set_text(root, "./numThreads", int(v) if (v := params.get("threads")) is not None else 8)
    _mq_set_text(root, "./peptideFdr", float(params.get("psm_fdr", 0.01)))
    _mq_set_text(root, "./proteinFdr", float(params.get("protein_fdr", 0.01)))
    _mq_set_text(root, "./minPeptideLength", int(params.get("min_peptide_length", 7)))
    _mq_set_text(root, "./matchBetweenRuns", "True" if params.get("match_between_runs") else "False")
    if params.get("match_between_runs"):
        # The template carries 0 windows (generated with MBR off); apply MaxQuant's MBR defaults unless set.
        for key, path, default in (("matching_time_window", "./matchingTimeWindow", 0.7),
                                   ("alignment_time_window", "./alignmentTimeWindow", 20.0)):
            if params.get(key) is None:
                _mq_set_text(root, path, default)
    _apply_knobs(root, params, _ROOT_OPTIONAL_KNOBS)

    n = len(raw_files)
    exp_names = list(experiments) if experiments is not None else [Path(r).stem for r in raw_files]
    _mq_repopulate(root, "./filePaths", "string", [str(r) for r in raw_files])
    _mq_repopulate(root, "./experiments", "string", exp_names)
    _mq_repopulate(root, "./fractions", "short", ["32767"] * n)
    _mq_repopulate(root, "./ptms", "boolean", ["False"] * n)
    _mq_repopulate(root, "./paramGroupIndices", "int", ["0"] * n)
    _mq_repopulate(root, "./referenceChannel", "string", [""] * n)


def _write_isobaric_labels(pg: ET.Element, plex: str) -> None:
    labels = pg.find("isobaricLabels")
    if labels is None or not plex:
        return
    for child in list(labels):
        labels.remove(child)
    corrections = mqpar_presets.correction_fields(plex)
    for internal, terminal in mqpar_presets.isobaric_channels(plex):
        info = ET.SubElement(labels, "IsobaricLabelInfo")
        ET.SubElement(info, "internalLabel").text = internal
        ET.SubElement(info, "terminalLabel").text = terminal
        for factor in corrections:
            ET.SubElement(info, factor).text = "0"
        ET.SubElement(info, "tmtLike").text = "True"


def _patch_parameter_group(
    pg: ET.Element,
    params: Mapping[str, Any],
    *,
    run_type: str,
    lfq_mode: str,
    effective_instrument: int,
) -> None:
    _mq_set_text(pg, "lcmsRunType", run_type)
    for field, value in mqpar_presets.MQ_RUN_TYPE_DEFAULTS.get(run_type, {}).items():
        _mq_set_text(pg, field, value)
    for field, value in mqpar_presets.MQ_INSTRUMENT_DEFAULTS.get(effective_instrument, {}).items():
        _mq_set_text(pg, field, value)

    _mq_set_text(pg, "maxMissedCleavages", int(params.get("max_missed_cleavages", 2)))
    _mq_set_text(pg, "lfqMode", lfq_mode)
    _mq_repopulate(pg, "enzymes", "string", [str(params.get("enzyme", "Trypsin/P"))])
    _mq_repopulate(pg, "fixedModifications", "string", _mq_split_mods(params.get("fixed_mods")))
    _mq_repopulate(pg, "variableModifications", "string", _mq_split_mods(params.get("variable_mods")))

    _write_isobaric_labels(pg, str(params.get("isobaric_labels") or "").strip())
    if params.get("label_mods") is not None:
        channels = [c.strip() for c in str(params["label_mods"]).split("|")]
        _mq_repopulate(pg, "labelMods", "string", channels)
    if run_type in mqpar_presets.MQ_DIA_RUN_TYPES:
        n_channels = int(params.get("multiplicity") or 1)
        _mq_repopulate(pg, "diaLabelIndsForLibraryMatch", "int", [str(i) for i in range(n_channels)])

    _apply_knobs(pg, params, _PG_OPTIONAL_KNOBS)
    for key, field in (("dia_library_paths", "diaLibraryPaths"),
                       ("dia_evidence_paths", "diaEvidencePaths"),
                       ("dia_msms_paths", "diaMsmsPaths")):
        value = params.get(key)
        if value:
            _mq_repopulate(pg, field, "string", [str(v) for v in value])


def render_mqpar(
    params: Mapping[str, Any],
    raw_files: tuple[Path, ...],
    *,
    experiments: tuple[str, ...] | None = None,
) -> str:
    """Patch the checked-in 2.8.1.0 XML template with MaxQuant parameters."""
    tree = ET.parse(_MQPAR_TEMPLATE)
    root = tree.getroot()
    try:
        _patch_root_fields(root, params, raw_files, experiments=experiments)
        # MaxLFQ deadlocks on a single sample; force lfqMode=0 when fewer than 2 spectra files are present.
        lfq_mode = "1" if (params.get("lfq") and len(raw_files) >= 2) else "0"
        run_type = str(params.get("lcms_run_type") or "Standard")
        effective_instrument = _mq_effective_instrument(params)
        for pg in root.findall("./parameterGroups/parameterGroup"):
            _patch_parameter_group(
                pg, params, run_type=run_type, lfq_mode=lfq_mode, effective_instrument=effective_instrument,
            )
    except TypeError as exc:
        raise ParamRefused(str(exc)) from exc
    _apply_extra_mqpar(root, params.get("extra_mqpar"))
    return '<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(root, encoding="unicode")


def _cleanup_created_files(output_dir: Path, created_files: list[str]) -> None:
    for name in reversed(created_files):
        with contextlib.suppress(OSError):
            mzml_prep.unlink_regular_beneath(output_dir, name, strict=False, io_mod=script_io)


def _stat_followed(entry_path: str) -> os.stat_result:
    try:
        return os.stat(entry_path, follow_symlinks=True)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise InputRefused(f"MaxQuant: symlink cycle detected in {entry_path}") from exc
        raise


def _walk_copy_dir(
    src_dir: Path,
    rel_parts: tuple[str, ...],
    ancestors: frozenset[tuple[int, int]],
    state: _DirCopyState,
) -> None:
    if len(rel_parts) > _MAX_DIR_DEPTH:
        raise InputRefused(f"MaxQuant: directory depth exceeds {_MAX_DIR_DEPTH} in {src_dir}")
    with os.scandir(src_dir) as it:
        entries = sorted(it, key=lambda e: e.name)
    for entry in entries:
        st = _stat_followed(entry.path)
        child_parts = (*rel_parts, entry.name)
        child_rel = "/".join(child_parts)
        if stat.S_ISDIR(st.st_mode):
            key = (st.st_dev, st.st_ino)
            if key in ancestors:
                raise InputRefused(f"MaxQuant: symlink cycle detected in {entry.path}")
            script_io.ensure_dir_beneath(state.output_dir, f"{state.top_name}/{child_rel}")
            state.kept_dirs.add(child_rel)
            _walk_copy_dir(Path(entry.path), child_parts, ancestors | {key}, state)
        else:
            script_io.copy_file_beneath(
                Path(entry.path), state.output_dir, f"{state.top_name}/{child_rel}",
                follow_src=True, replace_symlink=False,
            )
            state.kept_files.add(child_rel)


def _prune_subdir_fd(dir_fd: int, name: str, rel: str, state: _DirCopyState) -> None:
    sub_fd = os.open(name, os.O_RDONLY | _O_DIRECTORY | _NOFOLLOW, dir_fd=dir_fd)
    try:
        _prune_dir_fd(sub_fd, rel, state)
    finally:
        os.close(sub_fd)
    if rel not in state.kept_dirs:
        os.rmdir(name, dir_fd=dir_fd)


def _prune_dir_fd(dir_fd: int, rel_prefix: str, state: _DirCopyState) -> None:
    for name in sorted(os.listdir(dir_fd)):
        st = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
        rel = f"{rel_prefix}/{name}" if rel_prefix else name
        if stat.S_ISLNK(st.st_mode):
            raise script_io.BeneathIOError(f"refusing to traverse or prune symlink: {state.top_name}/{rel}")
        if stat.S_ISDIR(st.st_mode):
            _prune_subdir_fd(dir_fd, name, rel, state)
        elif rel not in state.kept_files:
            os.unlink(name, dir_fd=dir_fd)


def _prune_dir_path(cur: Path, rel_prefix: str, state: _DirCopyState) -> None:
    with os.scandir(cur) as it:
        entries = sorted(it, key=lambda e: e.name)
    for entry in entries:
        rel = f"{rel_prefix}/{entry.name}" if rel_prefix else entry.name
        if entry.is_symlink():
            raise script_io.BeneathIOError(f"refusing to traverse or prune symlink: {state.top_name}/{rel}")
        if entry.is_dir(follow_symlinks=False):
            _prune_dir_path(Path(entry.path), rel, state)
            if rel not in state.kept_dirs:
                Path(entry.path).rmdir()
        elif rel not in state.kept_files:
            Path(entry.path).unlink()


def _prune_stale_children(state: _DirCopyState) -> None:
    if os.name != "nt" and os.unlink in os.supports_dir_fd and _NOFOLLOW:
        out_fd = os.open(state.output_dir, os.O_RDONLY | _O_DIRECTORY | _NOFOLLOW)
        try:
            top_fd = os.open(state.top_name, os.O_RDONLY | _O_DIRECTORY | _NOFOLLOW, dir_fd=out_fd)
        finally:
            os.close(out_fd)
        try:
            _prune_dir_fd(top_fd, "", state)
        finally:
            os.close(top_fd)
        return
    _prune_dir_path(state.output_dir / state.top_name, "", state)


def _copy_dir_beneath(src: Path, output_dir: Path, top_name: str) -> None:
    script_io.ensure_dir_beneath(output_dir, top_name)
    root_st = _stat_followed(str(src))
    state = _DirCopyState(output_dir=output_dir, top_name=top_name, kept_files=set(), kept_dirs=set())
    _walk_copy_dir(src, (), frozenset({(root_st.st_dev, root_st.st_ino)}), state)
    _prune_stale_children(state)


def _stage_spectrum(src: Path, output_dir: Path, placed: dict[str, Path], created_files: list[str]) -> Path:
    key = src.name.casefold() if os.name == "nt" else src.name
    if key in placed:
        return placed[key]
    if src.suffix.lower() == ".mzml":
        try:
            target = mzml_prep.stage_mzml(src, output_dir, created_files, script_io)
        except mzml_prep.MzmlPrepError as exc:
            raise InputRefused(str(exc)) from exc
        placed[key] = target
        return target
    dst = output_dir / src.name
    if os.path.lexists(dst) and not dst.is_symlink() and mzml_prep.same_file(src, dst):
        placed[key] = dst
        return dst
    if dst.is_symlink():
        raise script_io.BeneathIOError(f"refusing to write through symlink: {src.name}")
    if src.is_dir():
        _copy_dir_beneath(src, output_dir, src.name)
    else:
        script_io.copy_file_beneath(src, output_dir, src.name, follow_src=True, replace_symlink=False)
        created_files.append(src.name)
    placed[key] = dst
    return dst


def _collect_spectra(all_inputs: list[Path], *, case_insensitive: bool = os.name == "nt") -> list[Path]:
    # Duplicate-basename refusal stays in the wrapper (not input_rules.unique_basenames)
    # because the golden validate['basename-clash'] contract expects validate to succeed
    # and staging/plan construction to report both colliding paths.
    spectra = [p for p in all_inputs if p.suffix.lower() in _MQ_SPECTRA_EXTS]
    seen: dict[str, Path] = {}
    for path in spectra:
        key = path.name.casefold() if case_insensitive else path.name
        prior = seen.get(key)
        if prior is not None and not mzml_prep.same_file(prior, path):
            raise InputRefused(
                f"MaxQuant: two inputs share basename {path.name!r} "
                f"({prior} vs {path}); rename one so experiments stay distinct",
            )
        seen[key] = path
    return spectra


def build_plan(ctx: Mapping[str, Any]) -> tuple[list[str], str, Path, list[str]]:
    """Prepare staged spectra, render ``mqpar.xml``, and return execution metadata."""
    params = dict(ctx.get("params") or {})
    if not str(params.get("fasta_path") or "").strip():
        raise InputRefused(
            "MaxQuant requires fasta_path (a target-only protein FASTA — "
            "MaxQuant builds its reverse decoys internally)",
        )
    output_dir = Path(str(ctx["output_dir"]))
    all_inputs = [Path(p) for p in (ctx.get("all_inputs") or ())]
    spectra = _collect_spectra(all_inputs)
    script_io.ensure_dir_beneath(output_dir)

    placed: dict[str, Path] = {}
    created_files: list[str] = []
    try:
        raw_files = tuple(_stage_spectrum(p, output_dir, placed, created_files) for p in spectra)
        experiments = tuple(p.stem for p in spectra)
        mqpar_text = render_mqpar(params, raw_files, experiments=experiments)
        mqpar_path = script_io.write_text_beneath(output_dir, "mqpar.xml", mqpar_text, replace_symlink=False)
    except (WrapperError, ValueError, TypeError, OSError):
        _cleanup_created_files(output_dir, created_files)
        raise

    binary = str(ctx.get("binary") or "")
    launcher = ctx.get("launcher")
    prefix = [str(launcher), binary] if launcher else [binary]
    return [*prefix, str(mqpar_path)], mqpar_text, output_dir, created_files


def main(cli_args: list[str] | None = None) -> int:
    """Entrypoint supporting ``--context <json>`` and optional ``--dry-run <json>``."""
    parser = argparse.ArgumentParser(description="MaxQuant wrapper script")
    parser.add_argument("--context", required=True)
    parser.add_argument("--dry-run", dest="dry_run", default=None)
    ns = parser.parse_args(cli_args)

    try:
        ctx = json.loads(Path(ns.context).read_text(encoding="utf-8"))
        inner_argv, mqpar_text, output_dir, created_files = build_plan(ctx)
    except WrapperError as exc:
        err_type = getattr(exc, "error_type", None)
        if err_type is None:
            print(str(exc), file=sys.stderr)
            return 1
        print(json.dumps({"error": {"type": err_type, "message": str(exc)}}, ensure_ascii=False), file=sys.stderr)
        return 2
    except (ValueError, TypeError, OSError) as exc:
        if isinstance(exc, OSError) and exc.errno == errno.ELOOP:
            print(f"refusing to write through symlink: {exc}", file=sys.stderr)
        else:
            print(str(exc), file=sys.stderr)
        return 1

    if ns.dry_run:
        payload = {"kind": "list", "inner_argv": inner_argv, "files": {"mqpar.xml": mqpar_text}}
        dry_p = Path(ns.dry_run)
        script_io.write_text_beneath(dry_p.parent, dry_p.name, json.dumps(payload, ensure_ascii=False))
        return 0

    try:
        return subprocess.run(inner_argv, check=False).returncode
    finally:
        _cleanup_created_files(output_dir, created_files)


if __name__ == "__main__":
    raise SystemExit(main())
