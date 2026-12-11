#!/usr/bin/env python3
"""Assign deconvolved intact masses to proteoforms of target proteins.

    python proteoform_match.py --fasta db.fasta --genes GENE_A,GENE_B \
        --features sampleA.tsv sampleB.tsv [--ppm 20] [--isotope-errors 2] \
        [--max-phospho 3] [--max-oxidation 0] [--mass-type mono|average] \
        [--da 2.0] --out matches.tsv --summary summary.tsv

For every FASTA entry of the target genes (isoform entries included), every
proteoform is enumerated: initiator Met kept or removed, N-terminal acetyl or
not, 0..max phosphorylations (limited by S/T/Y), 0..max oxidations (limited by
M). Each feature of each feature table is matched against them — monoisotopic
masses within --ppm, allowing ±isotope-errors peaks of 1.00335 Da (Q-TOF
monoisotopic calls on large proteins are often off by one or two), or average
masses within --da. Feature tables from tool:flashdeconv (.tsv / .feature), tool:topfd
(.feature) and tool:promex (.ms1ft / _ms1ft.csv) are read by their column names.

Outputs
  --out      one row per (feature, proteoform) match, best match first
  --summary  per sample × proteoform: summed intensity of the features whose
             best match it is, with the per-sample share within its gene and
             the phosphorylated share within its entry
  stderr     a chance-match rate: the same matching against every candidate
             mass shifted by ±7/9/11/13 Da (mean over the shifts), where no
             real proteoform sits

Standard library only.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import re
import sys
from pathlib import Path

_SKILLS_ROOT = str(Path(__file__).resolve().parents[2])
if _SKILLS_ROOT not in sys.path:
    sys.path.insert(0, _SKILLS_ROOT)
_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from _isoform_helpers import (
    FeaturesInvalidError,
    MatchCallbacks,
    NoTargetsError,
    run_proteoform_match,
    safe_read_lines,
)
from _scriptkit.envelope import emit_error, emit_ok

MONO = {
    "G": 57.02146, "A": 71.03711, "S": 87.03203, "P": 97.05276, "V": 99.06841,
    "T": 101.04768, "C": 103.00919, "L": 113.08406, "I": 113.08406, "N": 114.04293,
    "D": 115.02694, "Q": 128.05858, "K": 128.09496, "E": 129.04259, "M": 131.04049,
    "H": 137.05891, "F": 147.06841, "R": 156.10111, "Y": 163.06333, "W": 186.07931,
    "U": 150.95364, "O": 237.14773,
}
AVG = {
    "G": 57.0519, "A": 71.0788, "S": 87.0782, "P": 97.1167, "V": 99.1326,
    "T": 101.1051, "C": 103.1388, "L": 113.1594, "I": 113.1594, "N": 114.1038,
    "D": 115.0886, "Q": 128.1307, "K": 128.1741, "E": 129.1155, "M": 131.1926,
    "H": 137.1411, "F": 147.1766, "R": 156.1875, "Y": 163.1760, "W": 186.2132,
    "U": 150.0379, "O": 237.2982,
}
WATER = {"mono": 18.010565, "average": 18.01528}
ACETYL = {"mono": 42.010565, "average": 42.0367}
PHOSPHO = {"mono": 79.966331, "average": 79.9799}
OXID = {"mono": 15.994915, "average": 15.9994}
MET = {"mono": MONO["M"], "average": AVG["M"]}
ISOTOPE = 1.003355
#: Shifts where no proteoform sits, for the chance-match rate.
SHIFTS = (-13.0, -11.0, -9.0, -7.0, 7.0, 9.0, 11.0, 13.0)

MASS_COLS = {"mono": ("MonoisotopicMass", "MonoMass", "Mass", "monoisotopic_mass", "mass"),
             "average": ("AverageMass", "AvgMass", "average_mass")}
INTENSITY_COLS = ("SumIntensity", "FeatureQuantity", "Abundance", "Intensity",
                  "intensity", "abundance")
RT_COLS = ("ApexRetentionTime", "Apex_time", "ApexElutionTime", "MinElutionTime", "RT")


def read_fasta(path: str, genes: set[str]) -> list[tuple[str, str, str]]:
    """(accession, gene, sequence) for the entries of ``genes``."""
    out, header, seq = [], None, []

    def flush():
        if header is None:
            return
        m = re.search(r"\bGN=(\S+)", header)
        gene = m.group(1) if m else ""
        if not gene:
            m = re.match(r">\w+\|[^|]+\|([A-Z0-9]+)_", header)
            gene = m.group(1) if m else ""
        acc = header[1:].split()[0]
        if gene.upper() in genes and not acc.lower().startswith(("rev_", "decoy", "xxx_")):
            out.append((acc, gene.upper(), "".join(seq)))

    lines = safe_read_lines(
        path,
        exc_cls=NoTargetsError,
        next_step="Provide an existing readable FASTA file to --fasta.",
        field="fasta",
    )
    for line in lines:
        line = line.strip()
        if line.startswith(">"):
            flush()
            header, seq = line, []
        elif line:
            seq.append(line)
    flush()
    return out


def proteoforms(acc, gene, seq, kind, max_phospho, max_ox):
    """Every enumerated proteoform of one entry: dicts with its mass and label."""
    table = MONO if kind == "mono" else AVG
    if any(c not in table for c in seq):
        seq = "".join(c for c in seq if c in table)
    base = sum(table[c] for c in seq) + WATER[kind]
    sty = sum(seq.count(c) for c in "STY")
    mets = seq.count("M")
    starts_m = seq.startswith("M")
    for met_off, acetyl, ph, ox in itertools.product(
            (False, True) if starts_m else (False,), (False, True),
            range(min(max_phospho, sty) + 1), range(min(max_ox, mets - (1 if starts_m else 0)) + 1)):
        mass = (base - (MET[kind] if met_off else 0) + (ACETYL[kind] if acetyl else 0)
                + ph * PHOSPHO[kind] + ox * OXID[kind])
        parts = []
        if met_off:
            parts.append("-Met")
        if acetyl:
            parts.append("N-acetyl")
        if ph:
            parts.append(f"{ph}xPhospho")
        if ox:
            parts.append(f"{ox}xOx")
        yield {"accession": acc, "gene": gene, "form": ",".join(parts) or "unmodified",
               "phospho": ph, "mass": mass, "n_mods": met_off + acetyl + ph + ox}


def pick(header: list[str], names) -> str | None:
    lower = {h.lower(): h for h in header}
    for n in names:
        if n.lower() in lower:
            return lower[n.lower()]
    return None


def read_features(path: str, kind: str):
    """(row index, mass, intensity, rt) per feature."""
    lines = safe_read_lines(
        path,
        exc_cls=FeaturesInvalidError,
        next_step="Pass existing readable TSV/CSV feature files to --features.",
        field="features",
    )
    delim = "\t" if (lines and "\t" in lines[0]) else ","
    reader = csv.DictReader(lines, delimiter=delim)
    header = reader.fieldnames or []
    mcol = pick(header, MASS_COLS[kind])
    icol = pick(header, INTENSITY_COLS)
    rcol = pick(header, RT_COLS)
    if mcol is None or icol is None:
        raise FeaturesInvalidError(
            f"{path}: no {kind} mass / intensity column in {header[:12]}",
            "Ensure --features files contain monoisotopic/average mass and intensity columns.",
            field="features",
        )
    for i, row in enumerate(reader):
        try:
            mass, inten = float(row[mcol]), float(row[icol])
        except (TypeError, ValueError):
            continue
        rt = row.get(rcol, "") if rcol else ""
        yield i, mass, inten, rt


def matches_for(mass, cands, kind, ppm, iso_errors, da, shift=0.0):
    out = []
    for c in cands:
        theo = c["mass"] + shift
        if kind == "mono":
            for k in range(-iso_errors, iso_errors + 1):
                err = (mass - (theo + k * ISOTOPE)) / theo * 1e6
                if abs(err) <= ppm:
                    out.append((c, k, err))
        else:
            err_da = mass - theo
            if abs(err_da) <= da:
                out.append((c, 0, err_da / theo * 1e6))
    # best: smallest isotope offset, then smallest error, then fewest mods
    out.sort(key=lambda t: (abs(t[1]), abs(t[2]), t[0]["n_mods"]))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--genes", required=True, help="comma-separated gene names")
    ap.add_argument("--features", nargs="+", required=True)
    ap.add_argument("--mass-type", choices=("mono", "average"), default="mono")
    ap.add_argument("--ppm", type=float, default=20.0)
    ap.add_argument("--isotope-errors", type=int, default=2)
    ap.add_argument("--da", type=float, default=2.0, help="tolerance for --mass-type average")
    ap.add_argument("--max-phospho", type=int, default=3)
    ap.add_argument("--max-oxidation", type=int, default=0)
    ap.add_argument("--min-mass", type=float, default=0.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", required=True)
    a = ap.parse_args(argv)
    cb = MatchCallbacks(
        read_fasta_fn=read_fasta,
        proteoforms_fn=proteoforms,
        read_features_fn=read_features,
        matches_for_fn=matches_for,
        isotope=ISOTOPE,
        shifts=SHIFTS,
    )
    try:
        receipt = run_proteoform_match(a, cb)
    except NoTargetsError as exc:
        return emit_error("NO_TARGETS", exc.message, exc.next_step, field=exc.field)
    except FeaturesInvalidError as exc:
        return emit_error("FEATURES_INVALID", exc.message, exc.next_step, field=exc.field)
    return emit_ok(receipt, next=f"Inspect {receipt['summary']} and {receipt['out']}.")


if __name__ == "__main__":
    raise SystemExit(main())
