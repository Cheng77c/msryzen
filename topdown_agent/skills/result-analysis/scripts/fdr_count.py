#!/usr/bin/env python3
"""Deterministic target-decoy FDR filtering and counting for PSM tables.

Subcommands
  inspect FILE [--rows N]   list column names (with index) and the first rows, to choose the column mapping
  count   FILE [FILE ...]   filter at a target-decoy FDR and count PSMs / peptides / proteins

Method
  1. Best hit per spectrum: rows sharing the same --spectrum-col value(s) (and the same input file) are
     one spectrum; only the best-scoring row is kept. Row count before / spectra after are reported.
     Ties keep the row that appears first in the file.
  2. Decoy rule: --decoy-col with --decoy-values, else --decoy-regex, else protein-name prefixes
     (default rev_, reverse_, decoy_, decoy, xxx_; case-insensitive). By protein name a row is a decoy
     only if ALL proteins it maps to match. A pin file with no rule given uses Label == -1.
  3. q-value (spectrum/PSM level): sort by score (best first), FDR_i = (cumulative decoys + 1) / max(cumulative
     targets, 1) ("+1" correction; --no-plus-one drops it), q_i = min over j >= i of FDR_j, capped at 1.
     Ties are not grouped: sorting is stable (first appearance first), counts accumulate row by row.
  4. A PSM passes if it is a target and q <= --fdr (default 0.01). Decoys never count.
  5. Counts: PSMs; unique peptides = distinct --peptide-col strings as given (no mod/flank normalisation);
     proteins = distinct protein entries of passing PSMs, decoy-named entries dropped, NO protein inference
     (entries, not groups). --protein-rule all (default): every protein a passing PSM maps to counts;
     first: only the first one listed. --accession reduces sp|ACC|NAME to ACC.
  6. FDR scope: --scope per-file (default) estimates q separately for each input file; pooled estimates once
     over all files. Peptide / protein totals are always the union over files.
Only pandas / numpy are used. Table formats: tsv/txt (tab), csv (comma), pin (tab; the trailing
protein column may hold several tab-separated entries, merged with ';'). pepXML / mzIdentML: convert to a table first.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from _scriptkit.envelope import OutPathError, emit_error, emit_ok, resolve_out_dir

DEFAULT_DECOY_PREFIXES = ("rev_", "reverse_", "decoy_", "decoy", "xxx_")
DEFAULT_DECOY_VALUES = ("-1", "true", "decoy")
SRC = "_source_file"


class FdrError(Exception):
    """Operator-facing error: message says what to change."""


class ColumnNotFound(FdrError):
    """A named input column does not exist."""

    def __init__(self, field: str, message: str) -> None:
        super().__init__(message)
        self.field = field


class NoDecoys(FdrError):
    """A competition scope has no surviving decoy hits."""


class UsageError(FdrError):
    """Required arguments are missing or inconsistent."""


class OutputWriteError(FdrError):
    """An optional count output could not be written."""


def _sep_for(path: str, sep: str | None) -> str:
    if sep:
        return "\t" if sep == "\\t" else sep
    return "," if path.lower().endswith(".csv") else "\t"


def read_table(path: str, sep: str | None = None) -> pd.DataFrame:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"input file not found: {path}")
    if p.suffix.lower() in {".xml", ".pepxml", ".mzid", ".mzidentml"}:
        raise FdrError(f"cannot read an XML search result as a table: {path}")
    s = _sep_for(path, sep)
    if path.lower().endswith(".pin"):
        with open(p, encoding="utf-8", errors="replace") as fh:
            first_line = fh.readline().rstrip("\r\n")
            if not first_line:
                raise FdrError(f"missing PIN table header: {path}")
            header = first_line.split("\t")
            n = len(header)
            rows = []
            for ln in fh:
                c = ln.rstrip("\r\n").split("\t")
                if len(c) < n:
                    continue
                rows.append(c[: n - 1] + [";".join(x for x in c[n - 1:] if x)])
        return pd.DataFrame(rows, columns=header, dtype=str)
    try:
        return pd.read_csv(p, sep=s, dtype=str, keep_default_na=False, quoting=3 if s == "\t" else 0,
                           encoding="utf-8", encoding_errors="replace")
    except (OSError, ValueError) as exc:
        raise FdrError(f"cannot parse {path} as a table (sep={s!r}): {exc}") from exc


def _need(df: pd.DataFrame, cols: list[str], what: str, path: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ColumnNotFound(
            missing[0], f"{what} column(s) {missing} not found in {path}. Available columns: {list(df.columns)}"
        )


def is_decoy_mask(df: pd.DataFrame, rule: dict, sep: str) -> pd.Series:
    kind = rule["kind"]
    if kind == "label":
        vals = {v.lower() for v in rule["values"]}
        return df[rule["column"]].str.strip().str.lower().isin(vals)
    if kind == "regex":
        rx = re.compile(rule["pattern"])
    else:
        rx = None
        pre = tuple(p.lower() for p in rule["prefixes"])

    def per_row(cell: str) -> bool:
        parts = [x.strip() for x in cell.split(sep) if x.strip()]
        if not parts:
            return False
        if rx is not None:
            return all(rx.search(x) for x in parts)
        return all(x.lower().startswith(pre) for x in parts)

    return df[rule["column"]].map(per_row)


def best_hit_per_spectrum(df: pd.DataFrame, spec_cols: list[str], score: pd.Series, higher_better: bool) -> pd.DataFrame:
    key = df[[SRC] + spec_cols].agg("\x1f".join, axis=1) if len(spec_cols) else df[SRC]
    work = df.assign(_key=key, _score=score, _pos=np.arange(len(df)))
    work["_first"] = work.groupby("_key", sort=False).ngroup()
    order = work.sort_values(["_key", "_score", "_pos"], ascending=[True, not higher_better, True], kind="mergesort")
    best = order.drop_duplicates("_key", keep="first")
    return best.sort_values("_first", kind="mergesort")


def add_qvalues(best: pd.DataFrame, higher_better: bool, plus_one: bool) -> pd.DataFrame:
    s = best.sort_values("_score", ascending=not higher_better, kind="mergesort").reset_index(drop=True)
    d = s["_decoy"].astype(int).cumsum().to_numpy()
    t = (~s["_decoy"]).astype(int).cumsum().to_numpy()
    fdr = (d + (1 if plus_one else 0)) / np.maximum(t, 1)
    q = np.minimum.accumulate(np.minimum(fdr, 1.0)[::-1])[::-1]
    s["q_value"] = q
    return s


def _acc(p: str, accession: bool) -> str:
    if accession and p.count("|") >= 2:
        return p.split("|")[1]
    return p


def _write_passing_psms(path: Path, passed: pd.DataFrame) -> None:
    keep = passed.drop(columns=[c for c in passed.columns if c.startswith("_") and c != SRC])
    keep = keep.rename(columns={SRC: "source_file"})
    try:
        keep.to_csv(path, sep="\t", index=False)
    except OSError as exc:
        raise OutputWriteError(f"could not write --psm-out {path}: {exc}") from exc


def run_count(args: argparse.Namespace) -> dict:
    psm_out = resolve_out_dir(args.psm_out) if args.psm_out is not None else None
    files = args.files
    spec_cols = [c for c in (args.spectrum_col or "").split(",") if c]
    if not spec_cols:
        raise UsageError("--spectrum-col is required. Run `inspect FILE` to see the columns.")
    if not args.score_col:
        raise UsageError("--score-col is required. Run `inspect FILE` to see the columns.")
    higher = args.score_direction == "higher"
    all_pin = all(f.lower().endswith(".pin") for f in files)

    if args.decoy_col:
        rule = {"kind": "label", "column": args.decoy_col,
                "values": [v for v in (args.decoy_values or ",".join(DEFAULT_DECOY_VALUES)).split(",") if v != ""]}
    elif args.decoy_regex:
        if not args.protein_col:
            raise UsageError("--decoy-regex requires --protein-col.")
        rule = {"kind": "regex", "column": args.protein_col, "pattern": args.decoy_regex}
    elif args.protein_col:
        pre = [p for p in (args.decoy_prefix or ",".join(DEFAULT_DECOY_PREFIXES)).split(",") if p]
        rule = {"kind": "prefix", "column": args.protein_col, "prefixes": pre}
    elif all_pin:
        rule = {"kind": "label", "column": "Label", "values": ["-1"], "note": "pin default"}
    else:
        raise UsageError("give --decoy-col for labels or --protein-col for a prefix or regex rule.")
    pep_col = args.peptide_col or ("Peptide" if all_pin else None)
    prot_col = args.protein_col or ("Proteins" if all_pin else None)

    frames = []
    for f in files:
        df = read_table(f, args.sep)
        needed = spec_cols + [args.score_col, rule["column"]] + [c for c in (pep_col, prot_col) if c]
        _need(df, list(dict.fromkeys(needed)), "mapped", f)
        sc = pd.to_numeric(df[args.score_col].str.strip(), errors="coerce")
        bad = ~np.isfinite(sc)
        if bad.any():
            ex = df.loc[bad, args.score_col].head(3).tolist()
            raise FdrError(f"score column {args.score_col!r} in {f} has {int(bad.sum())} non-numeric/empty value(s), "
                           f"e.g. {ex}. Choose a numeric score column (see `inspect`).")
        df[SRC] = f
        df["_decoy"] = is_decoy_mask(df, rule, args.protein_sep if rule["kind"] != "label" else ";")
        best = best_hit_per_spectrum(df, spec_cols, sc, higher)
        frames.append((f, len(df), best))

    parts = []
    if args.scope == "pooled":
        parts = [("<pooled>", pd.concat([b for _, _, b in frames], ignore_index=True))]
    else:
        parts = [(f, b) for f, _, b in frames]
    q_by_scope = {name: add_qvalues(b, higher, not args.no_plus_one) for name, b in parts}

    warnings: list[str] = []
    passed = []
    for name, q in q_by_scope.items():
        nd, nt = int(q["_decoy"].sum()), int((~q["_decoy"]).sum())
        if nd == 0:
            raise NoDecoys(f"no decoy hits found in {name} (targets={nt}). Target-decoy estimation is impossible.")
        if nd > nt:
            warnings.append(f"{name}: decoys ({nd}) outnumber targets ({nt}); the decoy rule or score direction is "
                            "probably wrong (or the search is not target-decoy concatenated).")
        elif nd < 10:
            warnings.append(f"{name}: only {nd} decoy hit(s); q-values are very coarse.")
        passed.append(q[(~q["_decoy"]) & (q["q_value"] <= args.fdr)].assign(_scope=name))
    passed_all = pd.concat(passed, ignore_index=True)

    def entries(row_cell: str) -> list[str]:
        ps = [x.strip() for x in str(row_cell).split(args.protein_sep) if x.strip()]
        if args.protein_rule == "first":
            ps = ps[:1]
        return ps

    def prefix_decoy(p: str) -> bool:
        if rule["kind"] == "regex":
            return bool(re.search(rule["pattern"], p))
        pre = tuple(x.lower() for x in (rule.get("prefixes") or DEFAULT_DECOY_PREFIXES))
        return p.lower().startswith(pre)

    def protein_set(frame: pd.DataFrame) -> set[str]:
        if not prot_col:
            return set()
        out = set()
        for cell in frame[prot_col]:
            for p in entries(cell):
                if not prefix_decoy(p):
                    out.add(_acc(p, args.accession))
        return out

    per_file = []
    for f, n_rows, b in frames:
        fp = passed_all[passed_all[SRC] == f]
        nd, nt = int(b["_decoy"].sum()), int((~b["_decoy"]).sum())
        per_file.append({
            "file": f, "rows_before_dedup": n_rows, "spectra_after_dedup": len(b),
            "targets": nt, "decoys": nd, "psm_pass": len(fp),
            "unique_peptides": int(fp[pep_col].nunique()) if pep_col else None,
            "proteins": len(protein_set(fp)) if prot_col else None,
        })
    nd_all = sum(p["decoys"] for p in per_file)
    nt_all = sum(p["targets"] for p in per_file)
    totals = {
        "rows_before_dedup": sum(p["rows_before_dedup"] for p in per_file),
        "spectra_after_dedup": sum(p["spectra_after_dedup"] for p in per_file),
        "targets": nt_all, "decoys": nd_all, "psm_pass": len(passed_all),
        "unique_peptides": int(passed_all[pep_col].nunique()) if pep_col else None,
        "proteins": len(protein_set(passed_all)) if prot_col else None,
    }
    result = {
        "inputs": files,
        "columns": {"spectrum": spec_cols, "score": args.score_col, "peptide": pep_col, "protein": prot_col,
                    "decoy_rule_column": rule["column"]},
        "score_direction": "higher is better" if higher else "lower is better",
        "decoy_rule": {k: v for k, v in rule.items()},
        "fdr_threshold": args.fdr,
        "q_value": ("q_i = min_{j>=i} (cum_decoys_j + %d) / max(cum_targets_j, 1), capped at 1, per %s"
                    % (0 if args.no_plus_one else 1, "file" if args.scope == "per-file" else "pooled input")),
        "fdr_scope": args.scope,
        "best_hit_per_spectrum": True,
        "protein_counting": ("distinct protein entries of passing target PSMs (%s mapped proteins), decoy-named entries dropped; "
                             "NO protein inference (entries, not protein groups)%s"
                             % ("all" if args.protein_rule == "all" else "first listed",
                                "; accession extracted from sp|ACC|NAME" if args.accession else "; names as given")),
        "per_file": per_file, "totals": totals, "warnings": warnings,
    }
    if psm_out is not None:
        _write_passing_psms(psm_out, passed_all)
    return result


def run_inspect(args: argparse.Namespace) -> str:
    df = read_table(args.file, args.sep)
    out = [f"{args.file}: {len(df)} rows, {len(df.columns)} columns"]
    out += [f"  [{i}] {c}" for i, c in enumerate(df.columns)]
    out.append(f"first {args.rows} rows:")
    out.append(df.head(args.rows).to_string(max_colwidth=40))
    return "\n".join(out)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="fdr_count.py", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("inspect", help="show column names and first rows")
    i.add_argument("file")
    i.add_argument("--rows", type=int, default=5)
    i.add_argument("--sep", help="column separator (default: tab; comma for .csv)")
    c = sub.add_parser("count", help="target-decoy FDR filter and counts")
    c.add_argument("files", nargs="+")
    c.add_argument("--spectrum-col", help="column(s) identifying a spectrum, comma-separated (e.g. file,scan)")
    c.add_argument("--score-col")
    c.add_argument("--score-direction", choices=["higher", "lower"], default="higher",
                   help="higher: larger score is better (default); lower: smaller is better (e.g. e-value)")
    c.add_argument("--decoy-col", help="label column; decoy rows are those whose value is in --decoy-values")
    c.add_argument("--decoy-values", help="comma-separated decoy label values (default -1,true,decoy; case-insensitive)")
    c.add_argument("--protein-col", help="protein column (several proteins separated by --protein-sep)")
    c.add_argument("--decoy-prefix", help="comma-separated decoy name prefixes (default %s)" % ",".join(DEFAULT_DECOY_PREFIXES))
    c.add_argument("--decoy-regex", help="regex searched in protein names; decoy if every protein matches")
    c.add_argument("--peptide-col")
    c.add_argument("--protein-sep", default=";")
    c.add_argument("--protein-rule", choices=["all", "first"], default="all")
    c.add_argument("--accession", action="store_true", help="reduce sp|ACC|NAME protein names to ACC")
    c.add_argument("--fdr", type=float, default=0.01)
    c.add_argument("--no-plus-one", action="store_true", help="use cum_decoys/cum_targets without the +1 correction")
    c.add_argument("--scope", choices=["per-file", "pooled"], default="per-file")
    c.add_argument("--sep", help="column separator (default: tab; comma for .csv)")
    c.add_argument("--json", help="write the machine-readable result to a workspace-relative path or /tmp")
    c.add_argument("--psm-out", help="write the passing PSM table (tsv) to a workspace-relative path or /tmp")
    return ap


def _count_with_json(args: argparse.Namespace) -> dict:
    path = resolve_out_dir(args.json) if args.json is not None else None
    result = run_count(args)
    if path is not None:
        try:
            path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        except OSError as exc:
            raise OutputWriteError(f"could not write --json {path}: {exc}") from exc
    return result


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.cmd == "inspect":
            return emit_ok({"preview": run_inspect(args)}, next="Use the displayed column names with count.")
        result = _count_with_json(args)
    except (UsageError, re.error) as exc:
        parser.error(str(exc))
    except OutPathError as exc:
        return emit_error("OUT_PATH_OUTSIDE_WORKSPACE", str(exc), "Use a workspace-relative output path or /tmp.")
    except OutputWriteError as exc:
        return emit_error("OUTPUT_WRITE_FAILED", str(exc), "Choose a writable output path with an existing parent.")
    except FileNotFoundError as exc:
        return emit_error("FILE_NOT_FOUND", str(exc), "Pass the path to an existing result table.")
    except ColumnNotFound as exc:
        return emit_error("COLUMN_NOT_FOUND", str(exc), "Run inspect and use the exact column name.", field=exc.field)
    except NoDecoys as exc:
        return emit_error("NO_DECOYS", str(exc), "Verify the search included decoys and check the decoy rule.")
    except (FdrError, OSError) as exc:
        return emit_error("UNSUPPORTED_FORMAT", str(exc), "Use a TSV, CSV or PIN table and verify the score column.")
    return emit_ok(result, next="Report the counts with the FDR threshold, scope and counting method.")


if __name__ == "__main__":
    sys.exit(main())
