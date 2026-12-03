"""Hooks of the builtin tool philosopher-report (see tool.yaml `hooks:`)."""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

from topdown_agent.service import roots, stepplan
from topdown_agent.service.hookkit import fasta_has_decoys as _fasta_has_decoys
from topdown_agent.service.hookkit import philosopher_init_step as _philosopher_init_step
from topdown_agent.service.models import InputError, ToolProgress
from topdown_agent.service.specs import _ascii_database, _report_experiments, logger
from topdown_agent.service.stepplan import StepPlan
from topdown_agent.service.tooldefs.graph import GraphView, Issue, StepView

# `test -s` for plans: Windows has no `test`
_NONEMPTY_FILE = Path(__file__).parent / "resources" / "nonempty_file.py"


def _experiment_stage(
    binary: str, experiment: str, members: list[Path], output_dir: Path,
    fasta: Path, decoy_tag: str, filter_argv: list[str], report_argv: list[str],
) -> tuple[list[stepplan.Step], list[stepplan.Run]]:
    """One experiment's filter + report, in a Philosopher workspace of its own.

    FragPipe's multi-experiment layout (captured LFQ-MBR run): ProteinProphet
    once over every run at the top, then in `<wd>/<experiment>` a fresh
    workspace, `database --annotate`, `filter --pepxml <that dir>/pepxml --protxml
    <wd>/combined.prot.xml` and `report`. The non-empty check on psm.tsv makes a report that
    wrote nothing fail the plan, since the per-experiment tables cannot be
    declared required outputs next to the single-experiment ones.

    Returns (the directory and its links, to make before the plan's programs
    run; the programs, each run in that directory).
    """
    exp_dir = output_dir / experiment
    # Native path staging can put every node input in the command's cwd.
    # Filter must scan a separate directory containing only this experiment's members.
    pep_dir = exp_dir / "pepxml"
    local: list[stepplan.Step] = [stepplan.MakeDir(str(exp_dir)), stepplan.MakeDir(str(pep_dir))]
    local += [stepplan.Link(str(pep), str(pep_dir / pep.name)) for pep in members]
    exp_filter = list(filter_argv)
    exp_filter[exp_filter.index("--pepxml") + 1] = str(pep_dir)
    commands = (
        [binary, "workspace", "--init", "--nocheck"],
        [binary, "database", "--annotate", str(fasta), "--prefix", decoy_tag],
        exp_filter, report_argv, [sys.executable, str(_NONEMPTY_FILE), "psm.tsv"],
    )
    return local, [stepplan.run(argv, exp_dir) for argv in commands]


def build_command(
    params: dict[str, Any], inputs: tuple[Path, ...], output_dir: Path
) -> StepPlan:
    """Not declarable: proteinprophet and the protein-filter flags exist only when `inference` is on, several
    pepXMLs are linked into one directory, and each `experiments` group runs in a workspace of its own.

    Expects every interact-*.pep.xml of PeptideProphet/Percolator: one per run, and one per reported rank
    at top-N>1. The plan inits the workspace, annotates + re-registers the database, then filters + reports.
    Filter walks the workspace's `.meta/db.bin` for protein-sequence lookup
    AND `.meta/meta.bin` for the database registry. `database --custom` alone
    only writes meta.bin; **`database --annotate` is what actually populates
    db.bin**. `database --annotate` runs as the plan's preparation, after
    `workspace --init` and before `database --custom`, `filter` and `report`.
    Without the annotate step, filter exits with `Cannot read file. open
    .meta/db.bin: no such file or directory`.
    """
    binary = str(params.get("binary_path") or roots.resolve_ref_or_placeholder("fragpipe", "philosopher/philosopher"))
    # Inputs arrive in parent-edge order, which varies: a database→report edge
    # declared before the validator→report edge yields [fasta, pepXML]. Select
    # by extension (not position) so either ordering builds the right command —
    # and so build agrees with _validate_philosopher_report_inputs.
    pepxmls = [p for p in inputs if p.name.lower().endswith((".pepxml", ".pep.xml"))]
    fastas = [p for p in inputs if p.suffix.lower() in (".fas", ".fasta", ".fa")]
    if not pepxmls:
        raise InputError("philosopher-report requires an interact-*.pep.xml input")
    if not fastas:
        raise InputError("philosopher-report requires a decoy fasta input")
    pepxmls = sorted(pepxmls, key=lambda p: p.name)
    fasta = fastas[0]

    decoy_tag = str(params.get("decoy_prefix", "rev_"))

    # Populate .meta/db.bin (protein-sequence cache used by filter --inference).
    # `database --custom` alone only writes meta.bin; this `--annotate` pass
    # is what materializes db.bin. Must precede the filter step.
    prepare: list[stepplan.Step] = [_philosopher_init_step(binary, output_dir)]
    fasta = _ascii_database(fasta, output_dir, prepare)
    prepare += [
        stepplan.run([binary, "database", "--annotate", str(fasta), "--prefix", decoy_tag],
                     output_dir, prepare=True),
    ]

    # `filter --pepxml` takes a single value: a file, or a *directory* whose
    # pep.xml files are all parsed. FragPipe always passes its workdir, because
    # a run reported at top-N>1 arrives as interact-<run>_rank1..rankN.pep.xml
    # and a multi-run experiment as one interact-* per run — dropping all but
    # the first silently deletes those PSMs from psm.tsv (and from every
    # library built off it). Stage the family into one directory and hand
    # Philosopher that. Single pepXML keeps the plain-file form: the DDA
    # templates' argv must not churn.
    prefix_notes: list[str] = []
    groups = _report_experiments(pepxmls, params.get("experiments"), prefix_notes)
    if prefix_notes:
        # Visible in the run's output, not only in a log: these runs were not named by any entry.
        text = "philosopher-report: runs assigned to an experiment by name prefix only: " + "; ".join(prefix_notes)
        logger.warning(text)
        prepare.append(stepplan.run([sys.executable, "-c", "import sys; print(sys.argv[1])", text],
                                    output_dir, prepare=True))
    if groups is not None:
        filter_target = ""   # each experiment filters its own directory (below)
    elif len(pepxmls) == 1:
        filter_target = str(pepxmls[0])
    else:
        staged = output_dir / "pepxml"
        prepare.append(stepplan.MakeDir(str(staged)))
        prepare += [stepplan.Link(str(p), str(staged / p.name)) for p in pepxmls]
        filter_target = str(staged)

    db_argv = [
        binary, "database", "--custom", str(fasta),
        "--prefix", decoy_tag, "--nodecoys",
    ]
    inference = params.get("inference", True)
    filter_argv: list[str] = [
        binary, "filter",
        "--pepxml", filter_target,
        "--tag",    decoy_tag,
        "--psm",    f"{float(params.get('psm_fdr', 0.01))}",
        "--pep",    f"{float(params.get('peptide_fdr', 0.01))}",
        "--ion",    f"{float(params.get('ion_fdr', 0.01))}",
    ]
    # Protein inference: mirror FragPipe exactly. FragPipe runs ProteinProphet
    # (`proteinprophet --maxppmdiff 2000000 --output combined <pepxml>`) to
    # produce combined.prot.xml, then `filter --protxml combined.prot.xml`.
    # The alternative — `filter --inference` (Philosopher's *internal*
    # inference) — diverges from FragPipe's results and, on tiny corpora,
    # panics in AssembleProteinReport (slice bounds [:-1]) because its
    # sequential-FDR pass collapses to 0 PSMs. Run ProteinProphet instead.
    #
    # Turning it off is FragPipe's no-protXML branch, not just "one command
    # fewer": CmdPhilosopherFilter then strips `--prot <x>` and `--sequential`
    # from the filter line and appends neither `--protxml` nor `--razor`. Asking
    # Philosopher for a protein-level FDR it has no protXML to compute is how
    # the O-Pair DIA workflow would diverge from its own capture.
    protprophet_argv: list[str] | None = None
    if inference:
        filter_argv += ["--prot", f"{float(params.get('protein_fdr', 0.01))}"]
        protxml = str(output_dir / "combined.prot.xml")
        protprophet_argv = [
            binary, "proteinprophet",
            "--maxppmdiff", str(int(params.get("inference_max_ppm_diff", 2000000))),
        ]
        min_prob = params.get("inference_min_prob")
        if min_prob is not None:
            protprophet_argv += ["--minprob", f"{float(min_prob)}"]
        protprophet_argv += [
            "--output", "combined",
            # FragPipe passes a filelist here for the same reason: every
            # interact-*.pep.xml of the experiment, not just the first.
            *(str(p) for p in pepxmls),
        ]
        filter_argv += ["--protxml", protxml]
        if params.get("razor", True):
            filter_argv.append("--razor")
    if params.get("picked", False):
        filter_argv.append("--picked")
    if inference and params.get("sequential", False):
        filter_argv.append("--sequential")
    for key, flag, caster in (
        ("pep_prob",       "--pepProb",   float),
        ("prot_prob",      "--protProb",  float),
        ("min_pep_len",    "--minPepLen", int),
        ("peptide_weight", "--weight",    float),
    ):
        value = params.get(key)
        if value is not None:
            filter_argv += [flag, str(caster(value))]
    for key, flag in (
        ("two_dimensional",     "--2d"),
        ("group_filter",        "--group"),
        ("map_mods",            "--mapmods"),
        ("print_models",        "--models"),
        ("delta_mass_stratify", "--delta"),
    ):
        if params.get(key, False):
            filter_argv.append(flag)
    # `--mods` and `--delta` are absent from `philosopher filter --help` but the
    # binary accepts them (they carry the stratified-FDR help strings) and
    # FragPipe passes them straight through from `phi-report.filter`.
    if filter_mods := str(params.get("filter_mods") or "").strip():
        filter_argv += ["--mods", filter_mods]

    report_argv: list[str] = [binary, "report"]
    if params.get("report_decoys", False):
        report_argv.append("--decoys")
    if params.get("report_msstats", False):
        report_argv.append("--msstats")
    if params.get("remove_contam", False):
        report_argv.append("--removecontam")
    if params.get("report_mzid", False):
        report_argv.append("--mzid")
    if params.get("report_ionmobility", False):
        report_argv.append("--ionmobility")
    if params.get("report_prefix", False):
        report_argv.append("--prefix")

    stages = [db_argv]
    if protprophet_argv is not None:
        stages.append(protprophet_argv)
    if groups is None:
        stages += [filter_argv, report_argv]
    runs = [stepplan.run(argv) for argv in stages]
    for experiment, members in (groups or {}).items():
        local, exp_runs = _experiment_stage(
            binary, experiment, members, output_dir, fasta, decoy_tag,
            filter_argv, report_argv,
        )
        prepare += local
        runs += exp_runs
    return StepPlan((*prepare, *runs))


def parse_progress(
    line: str, params: dict[str, Any], status: str, elapsed: float
) -> ToolProgress | None:
    """Surface Philosopher's structured info-level milestones."""
    del params, status
    m = re.search(r'level=info msg="([^"]+)"', line)
    if not m:
        return None
    msg = m.group(1)
    milestones = (
        "Reading the database", "Filter", "Inference",
        "Creating reports", "Saving", "Done",
    )
    if not any(needle in msg for needle in milestones):
        return None
    return ToolProgress(
        tool="philosopher-report",
        status="completed" if "Done" in msg else "running",
        message=msg,
        timestamp="",
        elapsed_seconds=elapsed,
        last_log_line=line.strip()[:200],
    )


def validate_inputs(
    inputs: tuple[Path, ...], params: dict[str, Any]
) -> None:
    # Match by extension, not position: inputs arrive in parent-edge order, so
    # a database→report edge declared before the validator→report edge yields
    # [fasta, pepXML]. Accept both PeptideProphet (.pep.xml) and raw MSFragger
    # (.pepXML). Mirrors _build_philosopher_report_command's selection.
    pepxmls = [p for p in inputs if p.name.lower().endswith((".pepxml", ".pep.xml"))]
    fastas = [p for p in inputs if p.suffix.lower() in (".fas", ".fasta", ".fa")]
    supported = set(pepxmls) | set(fastas)
    unsupported = [p for p in inputs if p not in supported]
    if unsupported:
        raise InputError(
            "philosopher-report received unsupported input(s): "
            f"{[p.name for p in unsupported]}; expected pepXML(s) plus one decoy fasta"
        )
    if not pepxmls:
        raise InputError(
            f"philosopher-report requires a .pepXML/.pep.xml input, got {[p.name for p in inputs]}"
        )
    if len(fastas) != 1:
        raise InputError(
            "philosopher-report requires exactly one .fas/.fasta "
            f"(target+decoy database) input, got {len(fastas)}"
        )
    for pep in pepxmls:
        if not pep.exists():
            raise InputError(f"pepXML does not exist: {pep}")
    fa = fastas[0]
    if not fa.exists():
        raise InputError(f"decoy fasta does not exist: {fa}")
    decoy_prefix = str(params.get("decoy_prefix") or "rev_")   # this step's own prefix, as in peptideprophet
    if not _fasta_has_decoys(fa, decoy_prefix):
        raise InputError(
            f"database '{fa.name}' has no decoy sequences (no '>{decoy_prefix}' headers): "
            "Philosopher FDR filtering needs a target+decoy database whose decoy "
            f"prefix matches this step's decoy_prefix ({decoy_prefix!r}). Wire the decoy "
            "FASTA produced upstream, or align decoy_prefix with how it was built."
        )
    _report_experiments(pepxmls, params.get("experiments"))


def log_facts(log: Path, params: dict[str, Any]) -> dict[str, Any]:
    """The thresholds `philosopher filter` really applied, as the command line gave them. The
    report's psm.tsv is what survives all of them together (and Philosopher's PSM/protein
    synchronisation), so it is not the count at psm_fdr alone."""
    del log

    def val(name: str) -> Any:
        v = params.get(name)
        return _param_default(name) if v is None else v

    inference = bool(val("inference"))
    out: dict[str, Any] = {
        "psm_fdr": float(val("psm_fdr")), "peptide_fdr": float(val("peptide_fdr")),
        "ion_fdr": float(val("ion_fdr")),
        "protein_fdr": float(val("protein_fdr")) if inference else None,
        "sequential": bool(val("sequential")) and inference,
        "report_decoys": bool(val("report_decoys")),
    }
    note = (f"psm.tsv holds the PSMs that pass the PSM, peptide and ion thresholds ({out['psm_fdr']}, "
            f"{out['peptide_fdr']}, {out['ion_fdr']}) all at once"
            + (f", and the protein one ({out['protein_fdr']})" if out["protein_fdr"] is not None else "")
            + " (and the PSM/protein synchronisation), not the count at psm_fdr alone: loosening psm_fdr "
            "changes nothing while the peptide, ion or protein threshold is tighter")
    if out["report_decoys"]:
        note += ("; report_decoys only prints decoys that survive that filtering, so psm.tsv "
                 "may still hold no decoy rows (Philosopher drops decoy PSMs whose peptide or "
                 "protein did not pass)")
    out["note"] = note
    return {"effective_filters": out}


def _param_default(name: str) -> Any:
    from topdown_agent.service.specs import TOOL_SPECS
    return TOOL_SPECS["philosopher-report"].param_defs[name].default


def preflight(step: StepView, graph: GraphView) -> list[Issue]:
    """Not declarable: report experiments need per-run PSMs, which an upstream validator that
    combines every run into one pepXML no longer has."""
    if not step.effective.get("experiments"):
        return []
    out = []
    for ancestor in sorted(graph.ancestors(step.step_id)):
        upstream = graph.steps[ancestor]
        if graph.capable(ancestor, "psm_validation") and upstream.params.get("combine", True):
            out.append(Issue(
                "error", "EXPERIMENTS_NEED_PER_RUN_PSMS", f"steps.{ancestor}.params.combine",
                f"{step.step_id}.experiments groups runs into experiments, but "
                f"{ancestor} combine=true merges every run into "
                f"one pepXML; set {ancestor}.combine=false, or clear "
                f"{step.step_id}.experiments to report a single experiment"))
    return out
