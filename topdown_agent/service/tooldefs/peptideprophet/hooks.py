"""Hooks of the builtin tool peptideprophet (see tool.yaml `hooks:`)."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from topdown_agent.service import roots, stepplan
from topdown_agent.service.hookkit import fasta_has_decoys as _fasta_has_decoys
from topdown_agent.service.hookkit import philosopher_init_step as _philosopher_init_step
from topdown_agent.service.models import InputError, ToolProgress
from topdown_agent.service.specs import _ascii_database, _few
from topdown_agent.service.stepplan import StepPlan


def build_command(
    params: dict[str, Any], inputs: tuple[Path, ...], output_dir: Path
) -> StepPlan:
    """Not declarable: pepXMLs are linked here calibrated last, a non-ASCII FASTA is relinked, combine sets the output.

    Returns a plan: the init and the pepXML links as its preparation, then
    `database` and `peptideprophet`, each started on its own (stepplan).
    """
    binary = str(params.get("binary_path") or roots.resolve_ref_or_placeholder("fragpipe", "philosopher/philosopher"))
    # Inputs may arrive in any order ([pepXML, fasta] or [fasta, pepXML]) and
    # the search parent commonly emits both calibrated + uncalibrated pepXML.
    # Pick by extension instead of position; prefer non-calibrated for parity
    # with FragPipe baseline behaviour.
    pepxmls = sorted(
        (p for p in inputs if p.name.lower().endswith((".pepxml", ".pep.xml"))),
        key=lambda p: ("_calibrated" in p.name, p.name),
    )
    fastas = [p for p in inputs if p.suffix.lower() in (".fas", ".fasta")]
    if not pepxmls:
        raise InputError("peptideprophet requires a pepXML input")
    if not fastas:
        raise InputError("peptideprophet requires a decoy fasta input")
    fasta = Path(fastas[0])

    # PeptideProphet writes interact-*.pep.xml alongside its input, so the
    # command always names a path inside output_dir; the links are made when
    # the plan runs, never while it is built (the validation preview).
    staged_peps = [output_dir / Path(p).name for p in pepxmls]
    prepare: list[stepplan.Step] = [_philosopher_init_step(binary, output_dir)]
    prepare += [stepplan.Link(str(source), str(staged))
                for source, staged in zip(pepxmls, staged_peps)]
    fasta = _ascii_database(fasta, output_dir, prepare)

    decoy_tag = str(params.get("decoy_prefix", "rev_"))
    combine = bool(params.get("combine", True))
    # Without --combine Philosopher writes one `<output>-<run>.pep.xml` per
    # input. "interact" keeps that `interact-<run>.pep.xml`, the name FragPipe
    # and percolator-to-pepxml give a run's validated PSMs and the one
    # philosopher-report groups experiments by; the default prefix would make
    # it `interact-PXD-<run>`.
    output_prefix = (str(v if (v := params.get("output_prefix")) is not None else "interact")
                     if combine else "interact")

    db_argv = [
        binary, "database", "--custom", str(fasta),
        "--prefix", decoy_tag, "--nodecoys",
    ]
    pp_argv = [
        binary, "peptideprophet",
        "--database", str(fasta),
        "--decoy", decoy_tag,
    ]
    if params.get("ppm", True):
        pp_argv.append("--ppm")
    if params.get("accmass", True):
        pp_argv.append("--accmass")
    if params.get("nonparam", True):
        pp_argv.append("--nonparam")
    if params.get("decoyprobs", True):
        pp_argv.append("--decoyprobs")
    if combine:
        pp_argv.append("--combine")
    for key, flag, caster in (
        ("min_prob",    "--minprob",   float),
        ("min_pep_len", "--minpeplen", int),
        ("mass_width",  "--masswidth", float),
        ("clevel",      "--clevel",    int),
    ):
        value = params.get(key)
        if value is not None:
            pp_argv += [flag, str(caster(value))]
    if enzyme := str(params.get("enzyme") or "").strip():
        pp_argv += ["--enzyme", enzyme]
    if ignore_chg := str(params.get("ignore_charges") or "").strip():
        pp_argv += ["--ignorechg", ignore_chg]
    for key, flag in (
        ("phospho",       "--phospho"),
        ("glyc",          "--glyc"),
        ("expectscore",   "--expectscore"),
        ("no_mass_model", "--nomass"),
        ("no_nmc_model",  "--nonmc"),
        ("no_ntt_model",  "--nontt"),
    ):
        if params.get(key, False):
            pp_argv.append(flag)
    # Every pepXML goes to philosopher as a positional argument: with only the first,
    # `--combine` has nothing to combine.
    pp_argv.extend(["--output", output_prefix, *(str(p) for p in staged_peps)])

    return StepPlan((*prepare, stepplan.run(db_argv), stepplan.run(pp_argv)))


def parse_progress(
    line: str, params: dict[str, Any], status: str, elapsed: float
) -> ToolProgress | None:
    del params, status
    m = re.search(r'level=info msg="([^"]+)"', line)
    if not m:
        return None
    msg = m.group(1)
    milestones = ("PeptideProphet", "Reading", "Modeling", "Writing", "Done")
    if not any(needle in msg for needle in milestones):
        return None
    return ToolProgress(
        tool="peptideprophet",
        status="completed" if "Done" in msg else "running",
        message=msg,
        timestamp="",
        elapsed_seconds=elapsed,
        last_log_line=line.strip()[:200],
    )


def validate_inputs(
    inputs: tuple[Path, ...], params: dict[str, Any]
) -> None:
    # The decoy prefix is this step's own `decoy_prefix` (default rev_), never a literal:
    # a chain configured with DECOY_ (as when decoy-database builds the database) would
    # otherwise read as "no decoy sequences" and point at a missing philosopher-database.
    decoy_prefix = str(params.get("decoy_prefix") or "rev_")
    # Any number of inputs: `--combine` exists to merge several pepXML files into one
    # result ("combine the results from PeptideProphet into a single result file"), and
    # the templates' validate steps declare it. Inputs are sorted by extension below and
    # the missing kind is named.
    # Inputs arrive in parent-edge order, which varies: a
    # database→peptideprophet edge declared before msfragger→peptideprophet
    # yields [fasta, pepXML]. Select by extension (not position) to mirror
    # _build_peptideprophet_command, which already tolerates either order —
    # keeping validate and build in agreement. (Regression: a one-shot DAG
    # whose database edge preceded the search edge failed with the opaque
    # "input validation failed" because this used positional unpacking.)
    pepxmls = [p for p in inputs if p.name.lower().endswith((".pepxml", ".pep.xml"))]
    fastas = [p for p in inputs if p.suffix.lower() in (".fas", ".fasta", ".fa")]
    if not pepxmls:
        raise InputError(
            f"peptideprophet requires a .pepXML or .pep.xml input, got {[p.name for p in inputs]}"
        )
    if not fastas:
        raise InputError(
            f"peptideprophet requires a .fas/.fasta (target+decoy database) input, "
            f"got {[p.name for p in inputs]}"
        )
    pep, fa = pepxmls[0], fastas[0]
    if not pep.exists():
        raise InputError(f"pepXML does not exist: {pep}")
    if not fa.exists():
        raise InputError(f"decoy fasta does not exist: {fa}")
    if not _fasta_has_decoys(fa, decoy_prefix):
        raise InputError(
            f"database '{fa.name}' has no decoy sequences (no '>{decoy_prefix}' headers): "
            "PeptideProphet FDR needs a target+decoy database whose decoy prefix "
            f"matches this step's decoy_prefix ({decoy_prefix!r}). Wire the decoy "
            "FASTA produced upstream, or align decoy_prefix with how it was built."
        )


def verify_run(output_files: tuple[str, ...], log_file: Path) -> list[str]:
    """Why a PeptideProphet run that exited 0 still failed: it scored nothing.

    Philosopher logs "read in no data" and writes an interact file with no
    peptideprophet_result, then reports Done (e.g. a Comet pepXML with
    deltacn but no deltacnstar score), which would otherwise count zero proteins."""
    interact = [Path(f) for f in output_files
                if Path(f).name.lower().endswith(".pep.xml") and Path(f).is_file()]
    if not interact:
        return []
    for path in interact:
        try:
            with path.open("rb") as fh:
                tail = b""
                while chunk := fh.read(1 << 20):
                    if b"<peptideprophet_result" in tail + chunk:
                        return []
                    tail = chunk[-32:]
        except OSError:
            return []
    return ["PeptideProphet scored no PSMs (no peptideprophet_result in "
            + _few([p.name for p in interact])
            + "; the log reads 'read in no data'). A Comet pepXML has no deltacnstar "
            "score, which PeptideProphet needs: rescore it with Percolator "
            "(Comet's .pin output) instead, or add the score."]
