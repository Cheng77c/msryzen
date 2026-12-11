#!/usr/bin/env python3
"""Compare accepted search hits in two CSV or TSV tables."""

from __future__ import annotations

import argparse
import csv
import math
import sys
import tempfile
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

script_dir = Path(__file__).resolve().parent
sys.path[:0] = [str(script_dir), str(script_dir.parents[1])]

from _scriptkit.envelope import OutPathError, emit_error, emit_ok, resolve_out_dir
from _write_table import write_table

CATEGORIES = ("direct_hit", "reinterpreted", "same_protein_close_mass", "new_no_match", "new_below_threshold")


class Hit(NamedTuple):
    key: str
    protein: str
    mass: float
    pass_value: float | None


class MissingColumn(ValueError):
    def __init__(self, path: Path, field: str) -> None:
        super().__init__(f"{path}: missing column {field!r}.")
        self.field = field


class DuplicateKey(ValueError):
    """A result table has more than one hit under the same key."""


class EmptyTable(ValueError):
    """The result table contains no data rows."""


def _finite(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{value!r} is not a finite number")
    return number


def _read_hit(row: dict[str, str], args: argparse.Namespace) -> Hit:
    key = (row.get(args.key_col) or "").strip()
    protein = (row.get(args.protein_col) or "").strip()
    if not key or not protein:
        raise ValueError("a key or protein field is empty")
    mass = _finite(row.get(args.mass_col) or "")
    pass_value = _finite(row.get(args.pass_col) or "") if args.pass_col else None
    return Hit(key, protein, mass, pass_value)


def _read_table(path: Path, args: argparse.Namespace) -> dict[str, Hit]:
    columns = [args.key_col, args.protein_col, args.mass_col]
    if args.pass_col:
        columns.append(args.pass_col)
    hits: dict[str, Hit] = {}
    delimiter = "," if path.suffix.lower() == ".csv" else "\t"
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, delimiter=delimiter, strict=True)
        if not reader.fieldnames:
            raise EmptyTable(f"{path}: no header or data rows.")
        for column in columns:
            if column not in reader.fieldnames:
                raise MissingColumn(path, column)
        for row in reader:
            try:
                hit = _read_hit(row, args)
            except ValueError as exc:
                raise ValueError(f"{path}, line {reader.line_num}: {exc}") from exc
            if hit.key in hits:
                raise DuplicateKey(f"{path}: key {hit.key!r} occurs more than once.")
            hits[hit.key] = hit
    if not hits:
        raise EmptyTable(f"{path}: no data rows.")
    return hits


def _passing(hits: dict[str, Hit], threshold: float | None) -> dict[str, Hit]:
    return {
        key: hit for key, hit in hits.items()
        if hit.pass_value is None or threshold is None or hit.pass_value <= threshold
    }


def _by_protein(hits: dict[str, Hit]) -> dict[str, list[Hit]]:
    by_protein: dict[str, list[Hit]] = defaultdict(list)
    for hit in hits.values():
        by_protein[hit.protein].append(hit)
    for matches in by_protein.values():
        matches.sort(key=lambda hit: (hit.mass, hit.key))
    return by_protein


def _close(matching_proteins: dict[str, list[Hit]], hit: Hit, tolerance: float) -> Hit | None:
    candidates = matching_proteins.get(hit.protein, [])
    index = bisect_left(candidates, hit.mass - tolerance, key=lambda candidate: candidate.mass)
    if index < len(candidates) and candidates[index].mass <= hit.mass + tolerance:
        return candidates[index]
    return None


def _compare(a: dict[str, Hit], b: dict[str, Hit], threshold: float | None, tol: float, out_dir: Path) -> dict:
    passing_a = _passing(a, threshold)
    passing_b = _passing(b, threshold)
    passing_masses = _by_protein(passing_a)
    rejected_masses = _by_protein({key: hit for key, hit in a.items() if key not in passing_a})
    classified: dict[str, list[tuple]] = {category: [] for category in CATEGORIES}
    for hit in passing_b.values():
        direct = passing_a.get(hit.key)
        if direct is not None:
            category = "direct_hit" if (direct.protein, direct.mass) == (hit.protein, hit.mass) else "reinterpreted"
            match = direct
        elif match := _close(passing_masses, hit, tol):
            category = "same_protein_close_mass"
        elif match := a.get(hit.key) or _close(rejected_masses, hit, tol):
            category = "new_below_threshold"
        else:
            category = "new_no_match"
        reference_cells = match if match is not None else (None, None, None, None)
        classified[category].append((*hit, *reference_cells))

    data = {}
    for category, rows in classified.items():
        path = out_dir / f"{category}.tsv"
        columns = ("key", "protein", "mass", "pass_value", "a_key", "a_protein", "a_mass", "a_pass_value")
        write_table(path, columns, rows)
        data[category] = {"count": len(rows), "path": str(path)}

    proteins_a = {hit.protein for hit in passing_a.values()}
    proteins_b = {hit.protein for hit in passing_b.values()}
    differences = {}
    for side, proteins in (("a_only", proteins_a - proteins_b), ("b_only", proteins_b - proteins_a)):
        path = out_dir / f"proteins_{side}.tsv"
        write_table(path, ("protein",), ((protein,) for protein in sorted(proteins)))
        differences[side] = {"count": len(proteins), "path": str(path)}
    data["protein_sym_diff"] = differences
    return data


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=Path, required=True, help="Reference result table.")
    parser.add_argument("--b", type=Path, required=True, help="Candidate result table.")
    parser.add_argument("--key-col", required=True, help="Unique feature or scan identifier.")
    parser.add_argument("--protein-col", required=True, help="Protein identity column.")
    parser.add_argument("--mass-col", required=True, help="Mass column in daltons.")
    parser.add_argument("--mass-tol-da", required=True, type=float, help="Inclusive mass tolerance in daltons.")
    parser.add_argument("--pass-col", help="Numeric threshold column. Omit when both tables are already filtered.")
    parser.add_argument("--threshold", type=float, help="Inclusive upper bound for --pass-col, such as a Q value.")
    parser.add_argument(
        "--out-dir",
        default=str(Path(tempfile.gettempdir()) / "result-analysis"),
        help="Directory for comparison TSV files.",
    )
    args = parser.parse_args(argv)
    if not math.isfinite(args.mass_tol_da) or args.mass_tol_da < 0:
        parser.error("--mass-tol-da must be finite and nonnegative")
    if bool(args.pass_col) != (args.threshold is not None):
        parser.error("--pass-col and --threshold must be given together")
    if args.threshold is not None and not math.isfinite(args.threshold):
        parser.error("--threshold must be finite")
    return args


def main(argv: list[str] | None = None) -> int:
    """Run a comparison and emit the JSON result and detail paths."""
    args = _parse_args(argv)
    try:
        out_dir = resolve_out_dir(args.out_dir)
    except OutPathError as exc:
        return emit_error("OUT_PATH_OUTSIDE_WORKSPACE", str(exc), "Use a workspace-relative directory or /tmp.")
    try:
        a = _read_table(args.a, args)
        b = _read_table(args.b, args)
    except (FileNotFoundError, NotADirectoryError) as exc:
        return emit_error("FILE_NOT_FOUND", str(exc), "Pass the paths to existing result tables.")
    except MissingColumn as exc:
        return emit_error("COLUMN_NOT_FOUND", str(exc), "Use the exact header column name.", field=exc.field)
    except DuplicateKey as exc:
        return emit_error("KEY_NOT_UNIQUE", str(exc), "Choose a unique key or select one hit per key upstream.")
    except EmptyTable as exc:
        return emit_error("EMPTY_TABLE", str(exc), "Provide a result table with data rows.")
    except (OSError, ValueError, csv.Error) as exc:
        return emit_error(
            "UNSUPPORTED_FORMAT", str(exc), "Check table readability and the numeric mass and pass columns.",
        )
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        data = _compare(a, b, args.threshold, args.mass_tol_da, out_dir)
    except OSError as exc:
        return emit_error("OUTPUT_WRITE_FAILED", str(exc), "Choose a writable output directory.")
    return emit_ok(data, next="Check category counts and both protein differences before describing the comparison.")


if __name__ == "__main__":
    raise SystemExit(main())
