#!/usr/bin/env python3
"""Count TopPIC result rows and shared proteoforms and proteins."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import TextIO

_SCRIPT_PARENTS = Path(__file__).resolve().parents
_SKILLS_ROOT = next(
    (
        cand
        for parent in _SCRIPT_PARENTS
        for cand in (parent, parent / "topdown_agent" / "skills")
        if (cand / "_scriptkit").is_dir()
    ),
    _SCRIPT_PARENTS[2],
)
sys.path.insert(0, str(_SKILLS_ROOT))

from _scriptkit.envelope import emit_error, emit_ok

ACCESSION = "Protein accession"
PROTEOFORM = "Proteoform"


class InvalidHeader(ValueError):
    """The required TopPIC columns could not be read."""


class EmptyTable(ValueError):
    """A TopPIC table has no usable proteoform rows."""


def _find_header(file: TextIO) -> list[str]:
    for line in file:
        if line.startswith("Data file name\t"):
            columns = line.rstrip("\r\n").split("\t")
            if ACCESSION in columns and PROTEOFORM in columns:
                return columns
    raise InvalidHeader("required TopPIC table header not found")


def _read_table(path: Path) -> tuple[int, set[tuple[str, str]], str]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        columns = _find_header(file)
        q_columns = [name for name in columns if name.endswith("Q-value")]
        count = 0
        forms: set[tuple[str, str]] = set()
        placeholders = bool(q_columns)
        reader = csv.DictReader(file, fieldnames=columns, delimiter="\t", quoting=csv.QUOTE_NONE)
        for row in reader:
            accession = (row.get(ACCESSION) or "").strip()
            if not accession:
                continue
            form = (row.get(PROTEOFORM) or "").strip()
            if not form:
                raise EmptyTable(f"missing {PROTEOFORM} value on data row {reader.line_num}")
            count += 1
            forms.add((accession, form))
            placeholders = placeholders and all((row.get(name) or "").strip() == "-" for name in q_columns)
    if not count:
        raise EmptyTable("no data rows with a protein accession")
    scope = "evalue_cutoff" if placeholders else "as_exported"
    return count, forms, scope


def main(argv: list[str] | None = None) -> int:
    """Read sample tables and emit row counts and two set intersections."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tables", type=Path, nargs="+", required=True, help="One or more TopPIC proteoform TSV files.",
    )
    args = parser.parse_args(argv)
    samples = []
    shared_forms = None
    shared_proteins = None
    for path in args.tables:
        try:
            count, forms, scope = _read_table(path)
        except (FileNotFoundError, NotADirectoryError) as exc:
            return emit_error("FILE_NOT_FOUND", f"{path}: {exc}", "Pass the path to an existing TopPIC table.")
        except (InvalidHeader, OSError, UnicodeError) as exc:
            return emit_error(
                "HEADER_NOT_FOUND", f"{path}: {exc}",
                "Provide a readable TopPIC proteoform table with a line starting with Data file name.",
            )
        except (EmptyTable, csv.Error) as exc:
            return emit_error("EMPTY_TABLE", f"{path}: {exc}", "Check the export for complete proteoform rows.")
        proteins = {accession for accession, _ in forms}
        samples.append({"table": str(path), "proteoforms": count, "proteins": len(proteins), "scope": scope})
        shared_forms = forms if shared_forms is None else shared_forms & forms
        shared_proteins = proteins if shared_proteins is None else shared_proteins & proteins
    return emit_ok(
        {"samples": samples, "shared_proteoforms": len(shared_forms), "shared_proteins": len(shared_proteins)},
        next="Report proteoform and protein counts with their distinct counting scopes.",
    )


if __name__ == "__main__":
    raise SystemExit(main())
