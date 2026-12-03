"""Offline 20x19 single amino acid variant (SAV) mass-shift lookup and formatting."""
from __future__ import annotations

import csv
import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from statistics import median
from typing import Any

from topdown_agent.runtime import run_io
from topdown_agent.runtime.experimentalist import ptm_evidence
from topdown_agent.runtime.experimentalist.evidence import resolve_effective_roots
from topdown_agent.runtime.experimentalist.ptm_protocol import load_dictionary
from topdown_agent.service import beneath_io

DEFAULT_TOLERANCE_DA = 0.02
UNVERIFIED_LABEL = "未经验证"

AA_MONOISOTOPIC_MASSES: dict[str, float] = {
    "G": 57.021464,
    "A": 71.037114,
    "S": 87.032028,
    "P": 97.052764,
    "V": 99.068414,
    "T": 101.047678,
    "C": 103.009185,
    "I": 113.084064,
    "L": 113.084064,
    "N": 114.042927,
    "D": 115.026943,
    "Q": 128.058578,
    "K": 128.094963,
    "E": 129.042593,
    "M": 131.040485,
    "H": 137.058912,
    "F": 147.068414,
    "R": 156.101111,
    "Y": 163.063329,
    "W": 186.079313,
}

SAV_DELTA_MASSES: dict[tuple[str, str], float] = {
    (ref, alt): round(alt_mass - ref_mass, 6)
    for ref, ref_mass in AA_MONOISOTOPIC_MASSES.items()
    for alt, alt_mass in AA_MONOISOTOPIC_MASSES.items()
    if ref != alt
}

_BRACKET_MOD_RE = re.compile(r"\[[^\]]*\]")
_INTERVAL_PARENS_RE = re.compile(r"\(((?:[^()\[\]]|\[[^\]]*\])+)\)\[([+-]?\d+(?:\.\d+)?)\]")
_SHIFT_POS_RE = re.compile(r"([+-]?\d+(?:\.\d+)?)\s*:\s*\[([^\]]+)\]")
_SPAN_RE = re.compile(r"(\d+)(?:\s*-\s*(\d+))?")
_UNEXPLAINED_RE = re.compile(r"反复出现但无法解释的质量[：:]\s*([^\n。]+)")
_MATCHED_PTM_RE = re.compile(r"其中可由词典修饰解释的[：:]\s*([^\n。]+)")
_MASS_COUNT_RE = re.compile(r"([+-]?\d+(?:\.\d+)?)\s*×\s*(\d+)")
_PTM_COUNT_RE = re.compile(r"([A-Za-z0-9_]+)\s*×\s*(\d+)")


@dataclass(frozen=True, slots=True)
class AASubstitutionMatch:
    """Candidate single-amino-acid substitution matching a mass shift."""

    ref: str
    alt: str
    delta_mass: float
    mass_error_da: float

    @property
    def label(self) -> str:
        return f"{self.ref}→{self.alt}"


@dataclass(frozen=True, slots=True)
class PtmAmbiguity:
    """Dictionary PTM whose monoisotopic delta mass overlaps a mass shift."""

    ptm_id: str
    name: str
    mass: float
    residues: tuple[str, ...]
    mass_error_da: float


@dataclass(frozen=True, slots=True)
class SavAnnotation:
    """Offline candidate SAV annotation paired with overlapping PTM ambiguities."""

    observed_mass: float
    count: int
    interval_residues: tuple[str, ...]
    substitutions: tuple[AASubstitutionMatch, ...]
    ptm_ambiguities: tuple[PtmAmbiguity, ...]
    status: str = UNVERIFIED_LABEL


def _strip_bracket_mods(text: str) -> str:
    return _BRACKET_MOD_RE.sub("", text)


def _normalize_residues(residues: str | Iterable[str] | None) -> set[str] | None:
    if residues is None:
        return None
    if isinstance(residues, str):
        if not residues:
            return None
        cleaned = _strip_bracket_mods(residues).upper()
        return {ch for ch in cleaned if ch in AA_MONOISOTOPIC_MASSES}
    return {
        ch
        for item in residues
        for ch in _strip_bracket_mods(str(item)).upper()
        if ch in AA_MONOISOTOPIC_MASSES
    }


def match_substitutions(
    delta_mass: float,
    tolerance_da: float = DEFAULT_TOLERANCE_DA,
    residues: str | Iterable[str] | None = None,
) -> tuple[AASubstitutionMatch, ...]:
    """Return candidate SAV substitutions matching *delta_mass* within *tolerance_da*."""
    allowed_refs = _normalize_residues(residues)
    hits: list[AASubstitutionMatch] = []
    for (ref, alt), sav_delta in SAV_DELTA_MASSES.items():
        if allowed_refs is not None and ref not in allowed_refs:
            continue
        err = round(delta_mass - sav_delta, 6)
        if abs(err) <= tolerance_da:
            hits.append(AASubstitutionMatch(ref=ref, alt=alt, delta_mass=sav_delta, mass_error_da=err))
    hits.sort(key=lambda m: (abs(m.mass_error_da), m.ref, m.alt))
    return tuple(hits)


@lru_cache(maxsize=1)
def _atomic_ptms() -> tuple[tuple[str, str, float, tuple[str, ...]], ...]:
    atomic = load_dictionary().get("atomic_ptms", {})
    rows = [
        (
            str(pid),
            str(spec.get("name", pid)),
            float(spec["mass"]),
            tuple(str(r) for r in spec.get("residues", ())),
        )
        for pid, spec in atomic.items()
    ]
    rows.sort(key=lambda item: item[0])
    return tuple(rows)


def match_ptm_ambiguities(
    delta_mass: float,
    tolerance_da: float = DEFAULT_TOLERANCE_DA,
) -> tuple[PtmAmbiguity, ...]:
    """Return known dictionary PTMs whose delta mass falls within *tolerance_da*."""
    hits = [
        PtmAmbiguity(
            ptm_id=pid,
            name=name,
            mass=mass,
            residues=residues,
            mass_error_da=round(delta_mass - mass, 6),
        )
        for pid, name, mass, residues in _atomic_ptms()
        if abs(delta_mass - mass) <= tolerance_da
    ]
    hits.sort(key=lambda p: (abs(p.mass_error_da), p.ptm_id))
    return tuple(hits)


def annotate_mass_shift(
    observed_mass: float,
    tolerance_da: float = DEFAULT_TOLERANCE_DA,
    residues: str | Iterable[str] | None = None,
    count: int = 1,
) -> SavAnnotation:
    """Build an explicitly unverified SAV annotation with PTM ambiguities."""
    allowed = _normalize_residues(residues)
    interval = tuple(sorted(allowed)) if allowed else ()
    return SavAnnotation(
        observed_mass=observed_mass,
        count=count,
        interval_residues=interval,
        substitutions=match_substitutions(observed_mass, tolerance_da=tolerance_da, residues=allowed),
        ptm_ambiguities=match_ptm_ambiguities(observed_mass, tolerance_da=tolerance_da),
        status=UNVERIFIED_LABEL,
    )


def _residues_from_positions(pos_expr: str, seq: str) -> set[str]:
    clean_seq = re.sub(r"[^A-Za-z]", "", _strip_bracket_mods(seq)).upper()
    out: set[str] = set()
    if not clean_seq:
        return out
    for match in _SPAN_RE.finditer(pos_expr):
        start = int(match.group(1))
        end = int(match.group(2) or start)
        if start <= 0 or end < start or end > len(clean_seq):
            continue
        out.update(ch for ch in clean_seq[start - 1 : end] if ch in AA_MONOISOTOPIC_MASSES)
    return out


def _row_interval_observations(row: dict[str, str]) -> list[tuple[float, frozenset[str]]]:
    by_mass: list[tuple[float, frozenset[str]]] = []
    pf_text = row.get("Proteoform") or ""
    paren_masses: list[float] = []
    for match in _INTERVAL_PARENS_RE.finditer(pf_text):
        mass = float(match.group(2))
        stripped = _strip_bracket_mods(match.group(1)).upper()
        res = frozenset(ch for ch in stripped if ch in AA_MONOISOTOPIC_MASSES)
        if res or any(ch.isalpha() for ch in stripped):
            by_mass.append((mass, res))
            paren_masses.append(mass)
    seq = row.get("Database protein sequence") or ""
    for match in _SHIFT_POS_RE.finditer(row.get("Unexpected modifications") or ""):
        mass = float(match.group(1))
        if any(abs(mass - seen) <= DEFAULT_TOLERANCE_DA for seen in paren_masses):
            continue
        res = frozenset(_residues_from_positions(match.group(2), seq))
        if res:
            by_mass.append((mass, res))
    return by_mass


def extract_shift_intervals_from_tsv(
    tsv_path: str | Path,
    *,
    roots: tuple[Path, ...] = (),
) -> tuple[tuple[float, frozenset[str]], ...]:
    """Read shift localization interval residues from one proteoform TSV safely."""
    effective_roots = resolve_effective_roots(roots)
    try:
        fh = run_io.open_read_path(tsv_path, roots=effective_roots, errors="replace")
    except (beneath_io.BeneathPathError, FileNotFoundError, OSError):
        return ()
    observations: list[tuple[float, frozenset[str]]] = []
    with fh:
        cols: list[str] = []
        for line in fh:
            if line.startswith("Data file name\t"):
                cols = line.rstrip("\n").split("\t")
                break
        if not cols:
            return ()
        for row in csv.DictReader(fh, fieldnames=cols, delimiter="\t"):
            acc = (row.get("Protein accession") or "").strip()
            if not acc or acc.startswith("DECOY_"):
                continue
            observations.extend(_row_interval_observations(row))
    return tuple(observations)


def residues_for_mass(
    observations: Iterable[tuple[float, frozenset[str]]],
    target_mass: float,
    tolerance_da: float = DEFAULT_TOLERANCE_DA,
) -> tuple[str, ...] | None:
    """Aggregate candidate reference residues observed near *target_mass*."""
    collected: set[str] = set()
    matched = False
    for obs_mass, res in observations:
        if abs(obs_mass - target_mass) <= tolerance_da:
            matched = True
            collected.update(res)
    return tuple(sorted(collected)) if matched else None


def extract_unexplained_from_text(text: str) -> tuple[tuple[float, int], ...]:
    """Parse recurring unexplained mass clusters from a formatted shift-evidence string."""
    match = _UNEXPLAINED_RE.search(text or "")
    if not match:
        return ()
    return tuple(
        (float(m.group(1)), int(m.group(2)))
        for m in _MASS_COUNT_RE.finditer(match.group(1))
    )


def _extract_matched_ptm_shifts(
    text: str,
    bin_width: float,
    min_occurrences: int | None = None,
) -> dict[int, tuple[float, int]]:
    match = _MATCHED_PTM_RE.search(text or "")
    if not match:
        return {}
    min_occ = ptm_evidence.resolve_min_occurrences(min_occurrences)
    atomic = load_dictionary().get("atomic_ptms", {})
    by_bin: dict[int, tuple[float, int]] = {}
    for m in _PTM_COUNT_RE.finditer(match.group(1)):
        spec = atomic.get(m.group(1))
        cnt = int(m.group(2))
        if spec is None or cnt < min_occ:
            continue
        mass = float(spec["mass"])
        if abs(mass) <= ptm_evidence.CALIBRATION_BAND_DA:
            continue
        key = round(mass / bin_width)
        prev = by_bin.get(key)
        if prev is None or cnt > prev[1]:
            by_bin[key] = (mass, cnt)
    return by_bin


def extract_recurring_shifts_from_text(
    text: str,
    min_occurrences: int | None = None,
) -> tuple[tuple[float, int], ...]:
    """Parse recurring unexplained and dictionary-matched shifts from *text*."""
    min_occ = ptm_evidence.resolve_min_occurrences(min_occurrences)
    bin_width = 2 * ptm_evidence.MATCH_TOLERANCE_DA
    by_bin = _extract_matched_ptm_shifts(text, bin_width, min_occurrences=min_occ)
    for mass, cnt in extract_unexplained_from_text(text):
        # The base never filtered unexplained clusters by count; only an explicit threshold does.
        if min_occurrences is not None and cnt < min_occ:
            continue
        if abs(mass) <= ptm_evidence.CALIBRATION_BAND_DA or ptm_evidence.is_isotope_shift(mass):
            continue
        key = round(mass / bin_width)
        prev = by_bin.get(key)
        if prev is None or cnt > prev[1]:
            by_bin[key] = (mass, cnt)
    return tuple(sorted(by_bin.values(), key=lambda kv: -kv[1]))


def unexplained_clusters(
    state: Any,
    min_occurrences: int | None = None,
) -> tuple[tuple[float, int], ...]:
    """Return recurring shift clusters recorded on *state* for offline SAV lookup."""
    mh = getattr(state, "metric_history", None) or {}
    raw_min = mh.get("_ptm_min_occurrences") if min_occurrences is None else min_occurrences
    min_occ = ptm_evidence.resolve_min_occurrences(raw_min)
    masses = mh.get("_shift_masses")
    if masses:
        bin_width = 2 * ptm_evidence.MATCH_TOLERANCE_DA
        grouped: dict[int, list[float]] = {}
        for raw_m in masses:
            m = float(raw_m)
            if abs(m) <= ptm_evidence.CALIBRATION_BAND_DA or ptm_evidence.is_isotope_shift(m):
                continue
            grouped.setdefault(round(m / bin_width), []).append(m)
        ranked = sorted(
            ((round(median(vals), 4), len(vals)) for vals in grouped.values() if len(vals) >= min_occ),
            key=lambda kv: -kv[1],
        )
        return tuple(ranked)
    return extract_recurring_shifts_from_text(
        str(mh.get("_shift_evidence") or ""), min_occurrences=None if raw_min is None else min_occ,
    )


def _format_one_annotation(ann: SavAnnotation, max_subs: int) -> str:
    subs = ", ".join(m.label for m in ann.substitutions[:max_subs])
    if len(ann.substitutions) > max_subs:
        subs += f" 等共 {len(ann.substitutions)} 项"
    res_note = f", 区间残基 {''.join(ann.interval_residues)}" if ann.interval_residues else ", 无位置信息"
    amb_note = ""
    if ann.ptm_ambiguities:
        ptm_labels = "/".join(
            f"{p.name}[{','.join(p.residues)}]" if p.residues else p.name
            for p in ann.ptm_ambiguities
        )
        amb_note = f"（注意与修饰 {ptm_labels} 同质量歧义）"
    return f"{ann.observed_mass:+.4f} Da (×{ann.count}{res_note}) → {subs}{amb_note}"


def format_sav_annotations(
    unexplained_shifts: Iterable[tuple[float, int]],
    *,
    observations: Iterable[tuple[float, frozenset[str]]] = (),
    tolerance_da: float = DEFAULT_TOLERANCE_DA,
    max_subs: int = 6,
) -> str:
    """Render candidate SAV clues for recurring unexplained shifts, labeled unverified."""
    obs_list = tuple(observations)
    items: list[str] = []
    for mass, count in unexplained_shifts:
        residues = residues_for_mass(obs_list, mass, tolerance_da=tolerance_da) if obs_list else None
        ann = annotate_mass_shift(mass, tolerance_da=tolerance_da, residues=residues, count=count)
        if ann.substitutions:
            items.append(_format_one_annotation(ann, max_subs))
    if not items:
        return ""
    header = f"- 候选 SAV 线索（{UNVERIFIED_LABEL}，仅作离线参考，不可当作确诊，勿据此扩大搜索空间）："
    return header + "；".join(items)


__all__ = [
    "AA_MONOISOTOPIC_MASSES",
    "AASubstitutionMatch",
    "DEFAULT_TOLERANCE_DA",
    "PtmAmbiguity",
    "SAV_DELTA_MASSES",
    "SavAnnotation",
    "UNVERIFIED_LABEL",
    "annotate_mass_shift",
    "extract_recurring_shifts_from_text",
    "extract_shift_intervals_from_tsv",
    "extract_unexplained_from_text",
    "format_sav_annotations",
    "match_ptm_ambiguities",
    "match_substitutions",
    "residues_for_mass",
    "unexplained_clusters",
]
