"""Shared exceptions and CLI execution helpers for topdown-intact-mass-isoforms."""
from __future__ import annotations

import csv
import math
import multiprocessing as mp
import os
import shutil
import sys
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class IsoformScriptError(Exception):
    """Typed error raised by targeted_eic and proteoform_match before emit_error()."""

    def __init__(self, message: str, next_step: str, *, field: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.next_step = next_step
        self.field = field


class FormsInvalidError(IsoformScriptError):
    """Invalid --forms or --reference input specification."""


class AccessionNotInFastaError(IsoformScriptError):
    """Accession requested in --forms was missing from the FASTA database."""


class TargetIdDuplicateError(IsoformScriptError):
    """Duplicate target_id detected across targets."""


class NoTargetsError(IsoformScriptError):
    """No target proteoforms resolved from arguments or FASTA."""


class MzmlInvalidError(IsoformScriptError):
    """No input mzML file yielded readable MS1 spectra."""


class FeaturesInvalidError(IsoformScriptError):
    """Feature table is unreadable or lacks required mass/intensity columns."""


@dataclass(frozen=True)
class FormsCallbacks:
    """Bundled callbacks passed from targeted_eic.py into build_forms_targets."""

    fasta_accessions_fn: Callable[[str, set[str]], list[tuple[str, str, str]]]
    nterm_mods_fn: Callable[[str | None, str | None], set[str]]
    both_kinds_fn: Callable[..., list[dict[str, Any]]]
    label_fn: Callable[[dict[str, Any]], str]


def safe_read_lines(
    path: str,
    *,
    exc_cls: type[IsoformScriptError],
    next_step: str,
    field: str,
) -> list[str]:
    """Read lines from a UTF-8 file or raise a typed IsoformScriptError on OSError."""
    try:
        with open(path, encoding="utf-8", errors="replace", newline="") as fh:
            return fh.read().splitlines()
    except OSError as exc:
        raise exc_cls(f"Cannot read {field} file {path}: {exc}", next_step, field=field) from exc


def _parse_forms_num(raw: str | None, default: float, field: str, row_label: str) -> float:
    text = (raw or "").strip()
    if not text:
        return default
    try:
        val = float(text)
    except (TypeError, ValueError) as exc:
        raise FormsInvalidError(
            f"--forms: {row_label}: invalid numeric {field} '{raw}'",
            f"Provide a finite number in the '{field}' column of --forms.",
            field=field,
        ) from exc
    if not math.isfinite(val):
        raise FormsInvalidError(
            f"--forms: {row_label}: non-finite {field} '{raw}'",
            f"Provide a finite number in the '{field}' column of --forms.",
            field=field,
        )
    return val


def _build_one_forms_target(
    row: dict[str, str],
    by_acc: dict[str, tuple[str, str]],
    cb: FormsCallbacks,
) -> dict[str, Any]:
    acc = (row.get("accession") or "").strip()
    if not acc:
        raise FormsInvalidError(
            "--forms: row has empty 'accession'",
            "Fill in a non-empty accession for each row in --forms.",
            field="accession",
        )
    if acc not in by_acc:
        raise AccessionNotInFastaError(
            f"--forms: accession {acc} not in FASTA",
            "Check the accession column against your --fasta database.",
            field="accession",
        )
    gene, seq = by_acc[acc]
    row_label = row.get("label") or acc
    nph = int(_parse_forms_num(row.get("n_phospho"), 0.0, "n_phospho", row_label))
    mods = cb.nterm_mods_fn(row.get("nterm"), row.get("label"))
    want = ",".join([p for p in ("-Met", "N-acetyl") if p in mods] + ([f"{nph}xPhospho"] if nph else []))
    want = want or "unmodified"
    hit = [t for t in cb.both_kinds_fn(acc, gene, seq, nph, 0) if t["form"] == want]
    if not hit:
        raise FormsInvalidError(
            f"--forms: {row.get('label')}: cannot build '{want}' for {acc}",
            "Adjust nterm or n_phospho to match the protein sequence.",
            field="nterm",
        )
    extra = _parse_forms_num(row.get("extra_mass"), 0.0, "extra_mass", row_label)
    t = {**hit[0], "mono": hit[0]["mono"] + extra, "avg": hit[0]["avg"] + extra}
    t["label"] = row.get("label") or cb.label_fn(t)
    t["explicit"] = True
    t["source"] = "forms"
    if (row.get("rt") or "").strip():
        rt_val = _parse_forms_num(row.get("rt"), 0.0, "rt", row_label)
        tol = _parse_forms_num(row.get("rt_tol"), 1.0, "rt_tol", row_label)
        t["search"] = (rt_val - tol, rt_val + tol)
    return t


def build_forms_targets(fasta: str, forms_path: str, cb: FormsCallbacks) -> list[dict[str, Any]]:
    """Load explicit targets from a --forms TSV and resolve sequences from FASTA."""
    lines = safe_read_lines(
        forms_path,
        exc_cls=FormsInvalidError,
        next_step="Pass an existing readable TSV file to --forms.",
        field="forms",
    )
    reader = csv.DictReader(lines, delimiter="\t")
    fieldnames = reader.fieldnames or []
    if "accession" not in fieldnames:
        raise FormsInvalidError(
            "--forms: missing required 'accession' column",
            "Include an 'accession' column header in the --forms TSV.",
            field="forms",
        )
    rows = list(reader)
    accs = {(r.get("accession") or "").strip() for r in rows if (r.get("accession") or "").strip()}
    by_acc = {a: (g, s) for a, g, s in cb.fasta_accessions_fn(fasta, accs)}
    return [_build_one_forms_target(r, by_acc, cb) for r in rows]


@dataclass(frozen=True)
class EicCallbacks:
    """Bundled callbacks passed from targeted_eic.py into run_eic_execution."""

    build_targets_fn: Callable[..., list[dict[str, Any]]]
    process_file_task_fn: Callable[[Any], tuple[Any, ...]]
    merge_shards_fn: Callable[[Path, list[str], list[str]], None]
    write_outputs_fn: Callable[..., None]
    entry_key_fn: Callable[[dict[str, Any]], Any]
    nterm_tokens: dict[str, tuple[str, ...]]
    eic_cols: list[str]
    raw_cols: list[str]
    max_jobs: int


@dataclass(frozen=True)
class MatchCallbacks:
    """Bundled callbacks passed from proteoform_match.py into run_proteoform_match."""

    read_fasta_fn: Callable[[str, set[str]], list[tuple[str, str, str]]]
    proteoforms_fn: Callable[..., Any]
    read_features_fn: Callable[[str, str], Any]
    matches_for_fn: Callable[..., list[tuple[dict[str, Any], int, float]]]
    isotope: float
    shifts: tuple[int, ...]


def _resolve_eic_targets(args: Any, cb: EicCallbacks) -> list[dict[str, Any]]:
    jobs = args.jobs
    if jobs > cb.max_jobs:
        print(f"--jobs {jobs} exceeds cap {cb.max_jobs}; capping at {cb.max_jobs}", file=sys.stderr)
        jobs = cb.max_jobs
    args.jobs = jobs

    genes = {g.strip().upper() for g in args.genes.split(",") if g.strip()}
    nterm = list(cb.nterm_tokens) if args.nterm == "all" else [x.strip() for x in args.nterm.split(",")]
    if not genes and not args.forms and not args.reference:
        raise NoTargetsError(
            "give --reference, --genes and/or --forms",
            "Pass --reference, --genes, or --forms to specify target proteoforms.",
        )
    if (genes or args.forms) and not args.fasta:
        raise NoTargetsError(
            "--genes / --forms need --fasta",
            "Pass --fasta alongside --genes or --forms.",
            field="fasta",
        )
    targets = cb.build_targets_fn(
        args.fasta, genes, args.forms, args.max_phospho, args.max_oxidation,
        nterm, args.no_isoforms, args.reference, args.reference_rt_tol,
    )
    if not targets:
        raise NoTargetsError(
            "no targets built (genes not in FASTA?)",
            "Check --genes symbols against the FASTA database.",
            field="genes",
        )
    print(f"{len(targets)} target forms from {len({cb.entry_key_fn(t) for t in targets})} entries", file=sys.stderr)
    return targets


def _run_eic_workers(
    args: Any,
    targets: list[dict[str, Any]],
    shard_dir: Path | None,
    cb: EicCallbacks,
) -> tuple[list[Any], list[Any], list[dict[str, Any]], list[str], list[str]]:
    tasks = [(idx, path, targets, args, str(shard_dir) if shard_dir else None) for idx, path in enumerate(args.mzml)]
    workers = min(args.jobs, len(tasks))
    if workers > 1:
        start_methods = mp.get_all_start_methods()
        ctx = mp.get_context("fork") if "fork" in start_methods else mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
            outcomes = list(pool.map(cb.process_file_task_fn, tasks))
    else:
        outcomes = [cb.process_file_task_fn(task) for task in tasks]

    outcomes.sort(key=lambda item: item[0])
    all_results, all_rows, read_report, eic_shards, raw_shards = [], [], [], [], []
    for _idx, report_row, res, sum_rows, eic_s, raw_s, err_text in outcomes:
        if err_text:
            sys.stderr.write(err_text)
        read_report.append(report_row)
        if res is not None:
            all_results += res
            all_rows += sum_rows
            if eic_s:
                eic_shards.append(eic_s)
            if raw_s:
                raw_shards.append(raw_s)
    return all_results, all_rows, read_report, eic_shards, raw_shards


def run_eic_execution(args: Any, cb: EicCallbacks) -> dict[str, Any]:
    """Validate target args, run worker tasks, write outputs, and return receipt dict."""
    targets = _resolve_eic_targets(args, cb)
    export_dir = Path(args.export_traces) if args.export_traces else None
    shard_dir: Path | None = None
    if export_dir is not None:
        export_dir.mkdir(parents=True, exist_ok=True)
        shard_dir = export_dir / f".shards_{os.getpid()}"
        shard_dir.mkdir(parents=True, exist_ok=True)

    try:
        all_results, all_rows, read_report, eic_shards, raw_shards = _run_eic_workers(args, targets, shard_dir, cb)
        if export_dir is not None:
            cb.merge_shards_fn(export_dir / "eic_traces.tsv", cb.eic_cols, eic_shards)
            cb.merge_shards_fn(export_dir / "raw_spectra.tsv", cb.raw_cols, raw_shards)
    finally:
        if shard_dir is not None and shard_dir.exists():
            shutil.rmtree(shard_dir, ignore_errors=True)

    _emit_read_summary(read_report)
    cb.write_outputs_fn(all_results, all_rows, args.out, args.summary)
    report = str(args.out) + ".read_report.tsv"
    _write_read_report(report, read_report)
    if not all_results:
        print("no input file could be read", file=sys.stderr)
        raise MzmlInvalidError(
            "no input file could be read",
            f"Inspect {report} for truncated/unreadable mzML errors and pass valid MS1 mzML files.",
            field="mzml",
        )
    readable = sum(1 for r in read_report if r["status"] in ("ok", "partial"))
    return {
        "out": str(args.out),
        "summary": str(args.summary),
        "read_report": report,
        "export_traces": str(export_dir) if export_dir else None,
        "targets": len(targets),
        "rows": len(all_results),
        "files_total": len(read_report),
        "files_readable": readable,
    }


def _emit_read_summary(read_report: list[dict[str, Any]]) -> None:
    n_ok = sum(1 for r in read_report if r["status"] == "ok")
    n_partial = sum(1 for r in read_report if r["status"] == "partial")
    n_truncated = sum(1 for r in read_report if r["status"] == "truncated")
    n_unreadable = sum(1 for r in read_report if r["status"] == "unreadable")
    tot_read = sum(r["spectra_read"] for r in read_report)
    tot_skipped = sum(r["spectra_skipped"] for r in read_report)
    if n_partial + n_truncated + n_unreadable + tot_skipped > 0:
        print(
            f"read summary: ok={n_ok}, partial={n_partial}, truncated={n_truncated}, "
            f"unreadable={n_unreadable}, spectra_read={tot_read}, spectra_skipped={tot_skipped}",
            file=sys.stderr,
        )


def _write_read_report(report_path: str, read_report: list[dict[str, Any]]) -> None:
    with open(report_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t")
        cols = ["file", "spectra_read", "spectra_skipped", "first_error", "status"]
        w.writerow(cols)
        for row in read_report:
            w.writerow([row[c] for c in cols])


def _score_feature_tables(
    args: Any,
    cb: MatchCallbacks,
    cands: list[dict[str, Any]],
    bounds: tuple[float, float],
) -> tuple[list[dict[str, Any]], dict[tuple[str, str, str, str, int], float], int, int, int]:
    lo, hi = bounds
    rows, best_int = [], defaultdict(float)
    real_hits = decoy_hits = considered = 0
    for fpath in args.features:
        sample = Path(fpath).name
        for idx, mass, inten, rt in cb.read_features_fn(fpath, args.mass_type):
            if mass < max(args.min_mass, lo) or mass > hi:
                continue
            considered += 1
            ms = cb.matches_for_fn(mass, cands, args.mass_type, args.ppm, args.isotope_errors, args.da)
            decoy_hits += sum(
                bool(cb.matches_for_fn(mass, cands, args.mass_type, args.ppm, args.isotope_errors, args.da, shift=s))
                for s in cb.shifts
            )
            if not ms:
                continue
            real_hits += 1
            c0 = ms[0][0]
            best_int[(sample, c0["gene"], c0["accession"], c0["form"], c0["phospho"])] += inten
            for rank, (c, k, err) in enumerate(ms):
                rows.append({
                    "sample": sample,
                    "feature_row": idx,
                    "observed_mass": f"{mass:.4f}",
                    "intensity": f"{inten:.6g}",
                    "apex_rt": rt,
                    "rank": rank + 1,
                    "ambiguous_with": len(ms) - 1,
                    "gene": c["gene"],
                    "accession": c["accession"],
                    "form": c["form"],
                    "theoretical_mass": f"{c['mass'] + k * cb.isotope:.4f}",
                    "isotope_offset": k,
                    "error_ppm": f"{err:.2f}",
                })
    return rows, best_int, considered, real_hits, decoy_hits


def run_proteoform_match(args: Any, cb: MatchCallbacks) -> dict[str, Any]:
    """Run intact-mass proteoform matching and return receipt dictionary."""
    genes = {g.strip().upper() for g in args.genes.split(",") if g.strip()}
    entries = cb.read_fasta_fn(args.fasta, genes)
    if not entries:
        raise NoTargetsError(
            f"no FASTA entries for {sorted(genes)}",
            "Verify --genes symbols exist in the FASTA header annotations.",
            field="genes",
        )
    cands = [
        p
        for acc, g, s in entries
        for p in cb.proteoforms_fn(acc, g, s, args.mass_type, args.max_phospho, args.max_oxidation)
    ]
    lo = min(c["mass"] for c in cands) - 30
    hi = max(c["mass"] for c in cands) + 30
    found = sorted({g for _, g, _ in entries})
    print(f"{len(entries)} entries for {found}, {len(cands)} proteoforms, {lo:.0f}–{hi:.0f} Da", file=sys.stderr)

    rows, best_int, considered, real_hits, decoy_hits = _score_feature_tables(args, cb, cands, (lo, hi))
    _write_match_outputs(args.out, args.summary, rows, best_int)
    chance = decoy_hits / len(cb.shifts)
    print(
        f"features in range: {considered}; matched: {real_hits}; chance level (mean matched "
        f"when every candidate is shifted by one of ±7/9/11/13 Da): {chance:.1f}",
        file=sys.stderr,
    )
    return {
        "out": str(args.out),
        "summary": str(args.summary),
        "entries": len(entries),
        "proteoforms": len(cands),
        "features_in_range": considered,
        "matched": real_hits,
        "chance_level": round(chance, 2),
    }


def _write_match_outputs(
    out_path: str,
    summary_path: str,
    rows: list[dict[str, Any]],
    best_int: dict[tuple[str, str, str, str, int], float],
) -> None:
    cols = [
        "sample", "feature_row", "observed_mass", "intensity", "apex_rt", "rank",
        "ambiguous_with", "gene", "accession", "form", "theoretical_mass", "isotope_offset", "error_ppm",
    ]
    with open(out_path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t")
        w.writeheader()
        w.writerows(rows)

    gene_tot, entry_tot, entry_ph = defaultdict(float), defaultdict(float), defaultdict(float)
    for (sample, gene, acc, _form, ph), v in best_int.items():
        gene_tot[(sample, gene)] += v
        entry_tot[(sample, acc)] += v
        if ph:
            entry_ph[(sample, acc)] += v
    with open(summary_path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["sample", "gene", "accession", "form", "phospho", "intensity",
                    "share_of_gene", "phospho_share_of_entry"])
        for (sample, gene, acc, form, ph), v in sorted(best_int.items()):
            w.writerow([
                sample, gene, acc, form, ph, f"{v:.6g}",
                f"{v / gene_tot[(sample, gene)]:.4f}",
                f"{entry_ph[(sample, acc)] / entry_tot[(sample, acc)]:.4f}",
            ])
