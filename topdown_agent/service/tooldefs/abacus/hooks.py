"""Hooks of the builtin tool abacus (see tool.yaml `hooks:`)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from topdown_agent.service import roots, stepplan
from topdown_agent.service.hookkit import extra_argv as _extra_argv
from topdown_agent.service.hookkit import philosopher_init_step as _philosopher_init_step
from topdown_agent.service.hookkit import philosopher_milestone as _philosopher_milestone
from topdown_agent.service.hookkit import stage_step as _stage_step
from topdown_agent.service.models import InputError, ParamError, ToolProgress
from topdown_agent.service.stepplan import StepPlan


def _abacus_experiment_dirs(inputs: tuple[Path, ...]) -> list[Path]:
    """Deduplicated experiment directories, from the report TSVs of each parent.

    A philosopher-report parent contributes psm/peptide/protein/ion.tsv — all
    from one directory — so dedupe by parent dir while preserving edge order.
    """
    dirs: list[Path] = []
    for p in inputs:
        if not p.name.lower().endswith(".tsv"):
            continue
        parent = p.parent
        if parent not in dirs:
            dirs.append(parent)
    return dirs


def _abacus_combined_xml(inputs: tuple[Path, ...], suffix: str) -> Path | None:
    for p in inputs:
        if p.name.lower().endswith(suffix):
            return p
    return None


def build_command(
    params: dict[str, Any], inputs: tuple[Path, ...], output_dir: Path
) -> StepPlan:
    """Not declarable: positionals are the report TSVs' distinct parent dirs; the levels decide the XMLs needed."""
    binary = str(params.get("binary_path") or roots.resolve_ref_or_placeholder("fragpipe", "philosopher/philosopher"))
    exp_dirs = _abacus_experiment_dirs(inputs)
    if not exp_dirs:
        raise InputError(
            "abacus requires the report TSVs of the experiments to combine "
            f"(psm.tsv per philosopher-report step); got {[p.name for p in inputs]}"
        )
    want_protein = bool(params.get("protein", True))
    want_peptide = bool(params.get("peptide", False))
    if not (want_protein or want_peptide):
        raise ParamError(
            "abacus needs protein=True and/or peptide=True — with neither level "
            "selected it produces no combined report at all"
        )
    prot_xml = _abacus_combined_xml(inputs, ".prot.xml")
    pep_xml = _abacus_combined_xml(inputs, ".pep.xml")
    if want_protein and prot_xml is None:
        raise InputError(
            "abacus --protein requires a combined.prot.xml (ProteinProphet run "
            "over all experiments); wire a proteinprophet step into this node"
        )
    if want_peptide and pep_xml is None:
        raise InputError(
            "abacus --peptide requires a combined.pep.xml (iProphet run over "
            "all experiments); wire an iprophet step into this node"
        )

    prepare: list[stepplan.Step] = [_philosopher_init_step(binary, output_dir)]
    # abacus looks the combined XMLs up by their exact filenames in cwd.
    if prot_xml is not None:
        prepare.append(_stage_step(prot_xml, output_dir, "combined.prot.xml"))
    if pep_xml is not None:
        prepare.append(_stage_step(pep_xml, output_dir, "combined.pep.xml"))

    argv = [binary, "abacus", "--tag", str(params.get("decoy_prefix", "rev_"))]
    if want_protein:
        argv.append("--protein")
    if want_peptide:
        argv.append("--peptide")
    argv += [
        "--pepProb", str(float(params.get("pep_prob", 0.5))),
        "--prtProb", str(float(params.get("prot_prob", 0.9))),
    ]
    for key, flag in (
        ("razor",      "--razor"),
        ("picked",     "--picked"),
        ("labels",     "--labels"),
        ("uniqueonly", "--uniqueonly"),
        ("full",       "--full"),
        ("reprint",    "--reprint"),
    ):
        if params.get(key, False):
            argv.append(flag)
    if params.get("labels", False):
        argv += ["--plex", str(params.get("plex", "10"))]
    argv += _extra_argv(params.get("extra_cmdline"))
    argv += [str(d) for d in exp_dirs]
    return StepPlan((*prepare, stepplan.run(argv)))


def parse_progress(
    line: str, params: dict[str, Any], status: str, elapsed: float
) -> ToolProgress | None:
    del params, status
    return _philosopher_milestone("abacus", (
        "Abacus", "Restoring", "Processing combined file", "Converged",
        "Processing spectral counts", "Processing peptide counts",
        "Processing intensities", "collecting data", "summarizing",
        "Creating Reprint reports", "Done",
    ), line, elapsed)


def validate_inputs(
    inputs: tuple[Path, ...], params: dict[str, Any]
) -> None:
    exp_dirs = _abacus_experiment_dirs(inputs)
    if len(exp_dirs) < 2:
        raise InputError(
            "abacus is a multi-experiment combiner: philosopher requires at "
            f"least two datasets, got {len(exp_dirs)}. Wire two or more "
            "philosopher-report (or freequant/labelquant) steps into it."
        )
    for d in exp_dirs:
        if not (d / ".meta").is_dir():
            raise InputError(
                f"abacus dataset '{d}' is not a philosopher workspace "
                "(no .meta directory) — its filter results are unreadable"
            )
    if bool(params.get("protein", True)) and _abacus_combined_xml(inputs, ".prot.xml") is None:
        raise InputError(
            "abacus --protein requires a combined.prot.xml input from a "
            "proteinprophet step run over all experiments"
        )
    if bool(params.get("peptide", False)) and _abacus_combined_xml(inputs, ".pep.xml") is None:
        raise InputError(
            "abacus --peptide requires a combined.pep.xml input from an "
            "iprophet step run over all experiments"
        )
