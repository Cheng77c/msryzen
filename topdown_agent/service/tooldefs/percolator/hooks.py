"""Hooks of the builtin tool percolator (see tool.yaml `hooks:`)."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from topdown_agent.service import roots
from topdown_agent.service.hookkit import extra_argv as _extra_argv
from topdown_agent.service.models import InputError, ToolProgress


def build_command(
    params: dict[str, Any], inputs: tuple[Path, ...], output_dir: Path
) -> list[str]:
    """Not declarable: only_psms switches which flags name the result files; picked_protein_fasta gates a group.

    Percolator reads decoy labels from the pin file's Label column directly
    (1=target, -1=decoy), so decoy_prefix is only consulted when
    picked_protein_fasta is set.
    """
    binary = str(params.get("binary_path") or roots.resolve_ref_or_placeholder("fragpipe", "percolator/percolator"))
    pin = str(inputs[0])
    cmd: list[str] = [
        binary,
        "--testFDR",  f"{float(params.get('test_fdr', 0.01))}",
        "--trainFDR", f"{float(params.get('train_fdr', 0.01))}",
        "--maxiter",  f"{int(params.get('max_iter', 10))}",
        "--num-threads", f"{int(v) if (v := params.get('threads')) is not None else 8}",
        "--seed", f"{int(params.get('seed', 1))}",
        "--subset-max-train", f"{int(params.get('subset_max_train', 0))}",
        "--weights",               str(output_dir / "weights.tsv"),
    ]
    # `--only-psms` selects the *level* the result files are written at, and
    # FragPipe writes both levels to the same two filenames (CmdPercolator:
    # `--results-psms`/`--decoy-results-psms` when the flag is on,
    # `--results-peptides`/`--decoy-results-peptides` when it is off, both
    # pointing at `<run>_percolator_{target,decoy}_psms.tsv`). Emitting *both*
    # pairs, as this did, silently rescored at PSM level in the 11 official
    # workflows whose cmd-opts deliberately omits --only-psms: percolator-to-pepxml
    # consumes target_psms.tsv, so those runs never saw the peptide-level
    # aggregation their workflow asks for.
    if params.get("only_psms", False):
        cmd += [
            "--only-psms",
            "--results-psms",       str(output_dir / "target_psms.tsv"),
            "--decoy-results-psms", str(output_dir / "decoy_psms.tsv"),
        ]
    else:
        # target_psms.tsv keeps the FragPipe name but holds peptides here; the PSM-level
        # tables go to their own files (writing them does not change the peptide results).
        cmd += [
            "--results-peptides",       str(output_dir / "target_psms.tsv"),
            "--decoy-results-peptides", str(output_dir / "decoy_psms.tsv"),
            "--results-psms",           str(output_dir / "psm_level_target.tsv"),
            "--decoy-results-psms",     str(output_dir / "psm_level_decoy.tsv"),
        ]
    if params.get("post_processing_tdc", False):
        cmd.append("--post-processing-tdc")
    if params.get("post_processing_mix_max", False):
        cmd.append("--post-processing-mix-max")
    picked_fasta = params.get("picked_protein_fasta")
    if picked_fasta:
        cmd += [
            "--picked-protein", str(picked_fasta),
            "--protein-decoy-pattern", str(params.get("decoy_prefix", "rev_")),
            "--results-proteins",       str(output_dir / "target_proteins.tsv"),
            "--decoy-results-proteins", str(output_dir / "decoy_proteins.tsv"),
        ]
        if enzyme := str(params.get("protein_enzyme") or "").strip():
            cmd += ["--protein-enzyme", enzyme]
        if params.get("protein_report_fragments", False):
            cmd.append("--protein-report-fragments")
        if params.get("protein_report_duplicates", False):
            cmd.append("--protein-report-duplicates")

    for key, flag, caster in (
        ("nested_xval_bins",      "--nested-xval-bins",     int),
        ("train_fdr_initial",     "--train-fdr-initial",    float),
        ("spectral_counting_fdr", "--spectral-counting-fdr", float),
        ("verbose",               "--verbose",              int),
    ):
        value = params.get(key)
        if value is not None:
            cmd += [flag, str(caster(value))]
    if direction := str(params.get("default_direction") or "").strip():
        cmd += ["--default-direction", direction]
    if init_weights := str(params.get("init_weights") or "").strip():
        cmd += ["--init-weights", init_weights]
        if params.get("static_weights", False):
            cmd.append("--static")
    if pepxml_out := str(params.get("pepxml_output") or "").strip():
        cmd += ["--pepxml-output", pepxml_out]
    for key, flag in (
        ("quick_validation",      "--quick-validation"),
        ("train_best_positive",   "--train-best-positive"),
        ("unit_norm",             "--unitnorm"),
        ("test_each_iteration",   "--test-each-iteration"),
        ("output_retention_time", "--output-retention-time"),
        ("no_terminate",          "--no-terminate"),
    ):
        if params.get(key, False):
            cmd.append(flag)
    pep_algo = str(params.get("pep_algorithm", "default") or "default")
    if pep_algo != "default":
        cmd.append({"irls": "--irls-pep", "pava": "--pava-pep", "ip": "--ip-pep"}[pep_algo])

    cmd.extend(_extra_argv(params.get("extra_cmdline")))
    cmd.append(pin)
    return cmd


def parse_progress(
    line: str, params: dict[str, Any], status: str, elapsed: float
) -> ToolProgress | None:
    """Percolator prints `Iteration N:` while training the SVM. Surface those
    so the UI shows monotonic forward motion rather than a frozen spinner.
    """
    del params, status
    m = re.search(r"^Iteration\s+(\d+)\s*:", line)
    if not m:
        return None
    cur = int(m.group(1))
    total = 10  # default --maxiter; refined below when we see the real max
    pct = min(100.0, 100.0 * cur / total)
    return ToolProgress(
        tool="percolator",
        status="running",
        message=f"SVM iteration {cur}",
        timestamp="",
        elapsed_seconds=elapsed,
        current=cur,
        total=total,
        percent=pct,
        last_log_line=line.strip()[:200],
    )


def validate_inputs(
    inputs: tuple[Path, ...], params: dict[str, Any]
) -> None:
    del params
    if len(inputs) != 1:
        raise InputError(f"percolator takes exactly one .pin input, got {len(inputs)}")
    p = inputs[0]
    if p.suffix.lower() not in (".pin", ".tsv"):
        raise InputError(f"percolator input must be .pin (or .tsv), got {p.name}")
    if not p.exists():
        raise InputError(f"pin file does not exist: {p}")


def log_facts(log: Path, params: dict[str, Any]) -> dict[str, Any]:
    """Percolator that cannot train on what it was given resets to its default score vector and
    still exits 0 with tables written. Only the log says so."""
    try:
        text = Path(log).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}
    reset = "Resetting score vector, using default vector" in text
    if not reset:
        return {}
    fact: dict[str, Any] = {
        "training_fallback": True,
        "reason": ("After training, no PSM in the test set passed trainFDR; Percolator reset to its "
                   "default weights, so the scores and q-values were not rescored by a trained model; "
                   "with few PSMs this is common and rescoring may be unreliable"),
    }
    m = re.search(r"contains (\d+) positives and (\d+) negatives", text)
    if m:
        fact["positives"], fact["negatives"] = int(m.group(1)), int(m.group(2))
    return {"percolator": fact}
