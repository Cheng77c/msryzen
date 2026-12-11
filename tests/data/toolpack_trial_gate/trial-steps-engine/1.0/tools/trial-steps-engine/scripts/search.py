"""Minimal deterministic search stub for trial-gate workflow tests."""
from __future__ import annotations

import pathlib
import sys


def main(argv: list[str]) -> int:
    if len(argv) >= 2 and argv[1] in {"--version", "-v"}:
        print("trial-steps-engine 1.0")
        return 0
    args = list(argv[1:])
    if len(args) >= 2 and args[0] == "--threads":
        args = args[2:]
    if len(args) < 3:
        print("usage: search.py [--threads N] <spectra> <database> <out.tsv>", file=sys.stderr)
        return 2
    spectra, database, out_path = pathlib.Path(args[0]), pathlib.Path(args[1]), pathlib.Path(args[2])
    if not spectra.is_file() or not database.is_file():
        print("missing staged input", file=sys.stderr)
        return 1
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("id\tscore\nmatch_1\t0.99\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
