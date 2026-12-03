"""Hooks of the builtin tool percolator-to-pepxml (see tool.yaml `hooks:`)."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable

from topdown_agent.service import roots
from topdown_agent.service.models import InputError, ToolProgress
from topdown_agent.service.tooldefs.graph import GraphView, Issue, StepView


def _pick_input(inputs: tuple[Path, ...], pred: Callable[[Path], bool], label: str) -> Path:
    for p in inputs:
        if pred(p):
            return p
    raise InputError(f"percolator-to-pepxml: missing {label} input")


def build_command(
    params: dict[str, Any], inputs: tuple[Path, ...], output_dir: Path
) -> list[str]:
    """Not declarable: the run's name is the pepXML's stem without a DIA `_rankN` suffix, and an
    unset updated_fasta_path is still passed as an empty positional."""
    pin    = _pick_input(inputs, lambda p: p.suffix.lower() == ".pin", ".pin file")
    pepxml = _pick_input(inputs, lambda p: p.name.lower().endswith(".pepxml"), ".pepXML file")
    mzml   = _pick_input(inputs, lambda p: p.suffix.lower() in (".mzml", ".mzxml"),
                        ".mzML/.mzXML (lcmsPath)")
    target = _pick_input(inputs, lambda p: "target_psms" in p.name and p.suffix == ".tsv",
                        "target_psms.tsv")
    decoy  = _pick_input(inputs, lambda p: "decoy_psms" in p.name and p.suffix == ".tsv",
                        "decoy_psms.tsv")

    # MSFragger emits <stem>.pepXML; the converter wants "basename" = path WITHOUT
    # the .pepXML suffix so it can also probe <basename>.pin / _edited.pin variants.
    # A DIA search reports its top-N ranks as <run>_rank1..rankN.pepXML while
    # still writing one <run>.pin — FragPipe passes the run, not a rank (its
    # dry-run shows a single conversion named after the run). Passing the rank
    # made the converter read past the end of the spectrum list and die.
    stem = pepxml.with_suffix("")
    if re.fullmatch(r".+_rank\d+", stem.name):
        stem = stem.with_name(re.sub(r"_rank\d+$", "", stem.name))
    basename = str(stem)
    out_prefix = str(output_dir / f"interact-{stem.name}")

    jar = str(params.get("jar_path") or roots.resolve_ref_or_placeholder("fragpipe", "fragpipe/fragpipe.jar"))
    data_type = str(params.get("data_type", "DDA"))
    min_prob = float(params.get("min_prob", 0.0))
    # The Java method's slot 7 is `lcmsPath` (mzML/mzXML, checked via
    # Files.exists) used to rewrite the pepXML's <base_name> attribute.
    # Slot 8 is the optional `updatedFastaPath` for <search_database>.
    lcms_path = str(mzml)
    updated_fasta = str(params.get("updated_fasta_path", ""))

    # default_binary is "java" itself here (unlike the other jar-based tools):
    # binary_path already carries tool_service.toml's [tools.percolator-to-pepxml]
    # override, so this reads that channel rather than launcher_path.
    java_bin = str(params.get("binary_path") or "java")
    return [
        java_bin, "-cp", jar,
        "org.nesvilab.fragpipe.tools.percolator.PercolatorOutputToPepXML",
        str(pin), basename, str(target), str(decoy),
        out_prefix, data_type, f"{min_prob}", lcms_path, updated_fasta,
    ]


def parse_progress(
    line: str, params: dict[str, Any], status: str, elapsed: float
) -> ToolProgress | None:
    """Converter is short-running and mostly silent; surface its own info lines."""
    del params, status
    if not line.strip():
        return None
    # The class doesn't emit structured progress; just heartbeat with the line.
    return ToolProgress(
        tool="percolator-to-pepxml",
        status="running",
        message=line.strip()[:120],
        timestamp="",
        elapsed_seconds=elapsed,
        last_log_line=line.strip()[:200],
    )


def validate_inputs(
    inputs: tuple[Path, ...], params: dict[str, Any]
) -> None:
    del params
    have_pin    = any(p.suffix.lower() == ".pin" for p in inputs)
    have_pep    = any(p.name.lower().endswith(".pepxml") for p in inputs)
    have_mzml   = any(p.suffix.lower() in (".mzml", ".mzxml") for p in inputs)
    have_target = any("target_psms" in p.name and p.suffix == ".tsv" for p in inputs)
    have_decoy  = any("decoy_psms"  in p.name and p.suffix == ".tsv" for p in inputs)
    missing = [name for name, ok in [
        (".pin (from msfragger)", have_pin), (".pepXML (from msfragger)", have_pep),
        (".mzML (lcmsPath, from msconvert)", have_mzml),
        ("target_psms.tsv (from percolator)", have_target),
        ("decoy_psms.tsv (from percolator)", have_decoy),
    ] if not ok]
    if missing:
        raise InputError(
            f"percolator-to-pepxml requires {missing} among inputs, got "
            f"{[p.name for p in inputs]}"
        )
    for p in inputs:
        if not p.exists():
            raise InputError(f"input does not exist: {p}")


def preflight(step: StepView, graph: GraphView) -> list[Issue]:
    """Not declarable: the conversion back to pepXML needs the search and the spectra it
    rescored somewhere upstream, not only on its parent."""
    ancestors = graph.ancestors(step.step_id)
    out: list[Issue] = []
    if not any(graph.capable(a, "psm_search") for a in ancestors):
        out.append(Issue("error", "MISSING_SEARCH_ANCESTOR", f"steps.{step.step_id}",
                         "percolator-to-pepxml requires an upstream msfragger step"))
    if not any(graph.capable(a, "spectra_producer") for a in ancestors):
        out.append(Issue("error", "MISSING_SPECTRA_ANCESTOR", f"steps.{step.step_id}",
                         "percolator-to-pepxml requires an upstream spectra producer"))
    return out
