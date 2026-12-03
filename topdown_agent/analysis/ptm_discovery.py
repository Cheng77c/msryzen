"""Blind PTM discovery from TopPIC proteoform output.

When TopPIC runs an unexpected-shift search (num_shift > 0, no variable-mod
list), it reports each proteoform's modifications as raw mass shifts in the
``Proteoform`` column, e.g. ``M.PE(PAK)[+42.0106]SAPA...``. This module
aggregates those shifts across a run, matches them to a table of known
modification masses, and reports which PTMs were "rediscovered" — without ever
telling TopPIC what to look for.

Used to measure whether an iterative sweep recovers the true modifications of a
PTM-rich sample (e.g. histone acetyl/methyl/phospho).
"""
from __future__ import annotations

import csv
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from topdown_agent.analysis.prsm import _parse_toppic_header, _passes_toppic_cutoff

# Monoisotopic masses (Da). Ordering matters only for tie-breaks at equal
# distance; Acetyl (42.0106) vs Trimethyl (42.0470) are 0.036 Da apart, so a
# ±0.02 Da tolerance separates them cleanly.
KNOWN_PTMS: dict[str, float] = {
    "Methyl": 14.015650,
    "Oxidation": 15.994915,
    "Formyl": 27.994915,
    "Dimethyl": 28.031300,
    "Acetyl/Trimethyl-rev": 0.0,  # placeholder removed below
    "Acetyl": 42.010565,
    "Trimethyl": 42.046950,
    "Crotonyl": 68.026215,
    "Phospho": 79.966331,
    "Succinyl": 100.016044,
    "GG-ubiquitin": 114.042927,
}
del KNOWN_PTMS["Acetyl/Trimethyl-rev"]

# TopPIC sometimes emits named mods (when a variable-mod list IS supplied, or in
# the authors' reference results). Map names → mass so the same analyzer scores
# both blind (numeric) and named output. Used for ground-truth validation.
_NAME_TO_MASS: dict[str, float] = {
    "Acetyl": 42.010565,
    "Methyl": 14.015650,
    "Dimethyl": 28.031300,
    "Trimethyl": 42.046950,
    "Phospho": 79.966331,
    "Oxidation": 15.994915,
    "Succinyl": 100.016044,
}

_BRACKET_RE = re.compile(r"\[([^\]]+)\]")


@dataclass(slots=True)
class DiscoveryReport:
    n_proteoforms: int = 0
    n_shifts: int = 0
    recovered: dict[str, int] = field(default_factory=dict)  # ptm -> support
    unmatched_peaks: list[tuple[float, int]] = field(default_factory=list)


def extract_shifts(proteoform: str) -> list[float]:
    """Pull modification masses from one ``Proteoform`` string's [...] brackets.

    Handles numeric shifts (``[+42.0106]`` / ``[-17.03]``), named mods
    (``[Acetyl]`` → mass), and multi-mod tokens (``[Methyl;Methyl]``). Named
    mods we do not recognise are ignored.
    """
    out: list[float] = []
    for token in _BRACKET_RE.findall(proteoform):
        for part in token.split(";"):
            part = part.strip()
            if not part:
                continue
            if part in _NAME_TO_MASS:
                out.append(_NAME_TO_MASS[part])
                continue
            try:
                out.append(float(part))  # "+42.0106" / "-17.0265"
            except ValueError:
                pass  # unrecognised named mod
    return out


def parse_proteoform_tsv(path: str | Path) -> tuple[int, list[float]]:
    """Return (#passing proteoforms, all shift masses) from one TopPIC TSV."""
    shifts: list[float] = []
    n_pass = 0
    with open(path, encoding="utf-8", errors="replace") as fh:
        params, header = _parse_toppic_header(fh)
        ctype = str(
            params.get("proteoform_cutoff_type")
            or params.get("spectrum_cutoff_type")
            or params.get("cutoff_type")
            or "FDR"
        ).strip().upper()
        ctype = "EVALUE" if ctype == "EVALUE" else "FDR"
        cval = params.get("proteoform_cutoff_value")
        if cval is None:
            cval = params.get("spectrum_cutoff_value", 0.01)
        try:
            cval = float(cval)
        except (TypeError, ValueError):
            cval = 0.01
        reader = csv.DictReader(fh, fieldnames=header, delimiter="\t")
        for row in reader:
            if (row.get("Protein accession", "") or "").startswith("DECOY_"):
                continue
            if not _passes_toppic_cutoff(row, ctype, cval, "Proteoform-level Q-value"):
                continue
            n_pass += 1
            shifts.extend(extract_shifts(row.get("Proteoform", "") or ""))
    return n_pass, shifts


def match_known(
    shifts: list[float], tol: float = 0.02,
) -> tuple[dict[str, int], list[tuple[float, int]]]:
    """Match each shift to the nearest known PTM within ``tol`` Da.

    Returns (recovered {ptm: support count}, unmatched peaks [(mass, count)]).
    Unmatched shifts are binned to 0.1 Da to surface candidate novel masses.
    """
    recovered: Counter[str] = Counter()
    unmatched: list[float] = []
    for s in shifts:
        best_name: str | None = None
        best_d = tol
        for name, m in KNOWN_PTMS.items():
            d = abs(s - m)
            if d <= best_d:
                best_name, best_d = name, d
        if best_name is not None:
            recovered[best_name] += 1
        else:
            unmatched.append(s)
    peaks = Counter(round(x, 1) for x in unmatched)
    return dict(recovered), peaks.most_common(10)


def analyze_proteoform_tsv(path: str | Path, tol: float = 0.02) -> DiscoveryReport:
    n, shifts = parse_proteoform_tsv(path)
    recovered, unmatched = match_known(shifts, tol)
    return DiscoveryReport(
        n_proteoforms=n, n_shifts=len(shifts),
        recovered=recovered, unmatched_peaks=unmatched,
    )


def analyze_run(
    run_dir: str | Path, tol: float = 0.02, min_support: int = 2,
) -> dict:
    """Scan every cycle's proteoform TSVs; report per-cycle + cumulative.

    ``discovered`` is the cumulative recovered set filtered to PTMs with at
    least ``min_support`` supporting proteoforms across the whole run.
    """
    run_dir = Path(run_dir)
    per_cycle: dict[int, dict] = {}
    cumulative: Counter[str] = Counter()
    first_seen: dict[str, int] = {}

    for cdir in sorted(run_dir.glob("cycle_*")):
        try:
            cid = int(cdir.name.split("_")[1])
        except (IndexError, ValueError):
            continue
        cyc_rec: Counter[str] = Counter()
        cyc_n = 0
        for tsv in cdir.glob("*/*_toppic_proteoform.tsv"):
            n, shifts = parse_proteoform_tsv(tsv)
            cyc_n += n
            rec, _ = match_known(shifts, tol)
            for k, v in rec.items():
                cyc_rec[k] += v
        for k, v in cyc_rec.items():
            cumulative[k] += v
            first_seen.setdefault(k, cid)
        per_cycle[cid] = {"n_proteoforms": cyc_n, "recovered": dict(cyc_rec)}

    discovered = {k: v for k, v in cumulative.items() if v >= min_support}
    return {
        "per_cycle": per_cycle,
        "cumulative": dict(cumulative),
        "discovered": discovered,
        "first_seen_cycle": {k: first_seen[k] for k in discovered},
    }


class UnimodTable:
    """Mass → modification lookup for open-search (FR-6).

    Defaults to the small built-in ``KNOWN_PTMS`` table; pass a fuller mapping
    (e.g. a packaged offline Unimod export — design open-question ③) to widen
    coverage without code changes.
    """

    def __init__(self, masses: dict[str, float] | None = None) -> None:
        self._masses = dict(masses) if masses is not None else dict(KNOWN_PTMS)

    def match(self, mass: float, tol: float = 0.02) -> str | None:
        best_name, best_d = None, tol
        for name, m in self._masses.items():
            d = abs(mass - m)
            if d <= best_d:
                best_name, best_d = name, d
        return best_name


class OpenSearchAccumulator:
    """Cross-cycle accumulation of blind unexpected-shift findings (FR-6).

    Lives on the Execute stage (reused across cycles within a run). Each cycle's
    DiscoveryReport is merged in; ``report()`` surfaces recovered known PTMs and
    *candidate novel* masses (high-support, unmatched by the Unimod table).
    Decoupled from the PFM@1%FDR objective — purely a discovery side-channel.
    """

    def __init__(self) -> None:
        self.cumulative_recovered: Counter = Counter()
        self.cumulative_unmatched: Counter = Counter()  # mass_bin (0.1 Da) -> support

    def add_report(self, report: "DiscoveryReport") -> None:
        for name, support in report.recovered.items():
            self.cumulative_recovered[name] += support
        for mass_bin, support in report.unmatched_peaks:
            self.cumulative_unmatched[round(mass_bin, 1)] += support

    def report(self, min_support: int = 2, unimod: "UnimodTable | None" = None) -> dict:
        unimod = unimod or UnimodTable()
        candidates = []
        for mass_bin, support in self.cumulative_unmatched.most_common():
            if support < min_support:
                continue
            if unimod.match(mass_bin) is not None:
                continue  # explained by a (possibly wider) Unimod table → not novel
            candidates.append((mass_bin, support))
        return {
            "recovered": dict(self.cumulative_recovered),
            "candidate_modifications": candidates,
        }


__all__ = [
    "KNOWN_PTMS",
    "DiscoveryReport",
    "extract_shifts",
    "parse_proteoform_tsv",
    "match_known",
    "analyze_proteoform_tsv",
    "analyze_run",
    "UnimodTable",
    "OpenSearchAccumulator",
]
