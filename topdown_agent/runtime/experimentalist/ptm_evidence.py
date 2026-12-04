"""Read the mass shifts a search reported and say which PTMs would explain them.

An unknown-shift search (`--num-shift >= 1`) already answers the question the PTM
axis is asking: TopPIC writes every unexplained mass difference it accepted into
the proteoform table. Composing a variable-modification set from those masses
turns a 2**17 subset space into a short, falsifiable list, and — where nothing
recurs — says so instead of guessing a scenario.

Measured on the 43-sample benchmark: the SW480 histone sample reported 574 shifts
of which the methylation family (methyl 17, dimethyl 19) and oxidation (23) stood
out, matching the biology; the chicken-sperm samples reported 282 shifts that
matched no dictionary entry at all, and must yield no recommendation.
"""
from __future__ import annotations

import csv
import logging
import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

from topdown_agent.analysis.prsm import _safe_float
from topdown_agent.runtime import run_io
from topdown_agent.runtime.experimentalist.domain_priors import count_named_ptm_ids, count_named_ptm_ids_stream
from topdown_agent.runtime.experimentalist.ptm_protocol import load_dictionary
from topdown_agent.runtime.ptm_format import format_modifications, modifications_for_sites
from topdown_agent.service import beneath_io

logger = logging.getLogger(__name__)

#: Shifts this close to zero are precursor-mass calibration residue, not chemistry.
CALIBRATION_BAND_DA = 0.1
#: Fixed window (Da) preserved for isotope-shift exclusion and SAV matching/clustering.
MATCH_TOLERANCE_DA = 0.02
#: Proteoform-mass-scaled PTM dictionary matching tolerance bounds (Da).
PTM_TOLERANCE_PPM = 10.0
DEFAULT_PTM_TOLERANCE_DA = 0.05
MAX_PTM_TOLERANCE_DA = 0.15
#: 13C monoisotopic spacing (Da) for filtering precursor isotope-picking errors.
ISOTOPE_SPACING_DA = 1.00235
_ISOTOPE_MAX_MULTIPLE = 3
_PROTEOFORM_Q_COL = "Proteoform-level Q-value"
_PROTEOFORM_MASS_COL = "Proteoform mass"
_FIXED_FDR_CUTOFF = 0.01
#: A single occurrence is noise; a recommendation needs this many.
MIN_OCCURRENCES = 3
#: Named-PTM proteoforms a trial must add over the incumbent before selection switches on that alone.
#: Selection-stage only. It does not touch final adoption: execute.py's `i_n > b_n` (with PFM unchanged)
#: only picks the "annotation gain: " reason prefix in the validation=none branch, and the U-092
#: McNemar/B-half criteria are evaluated separately; neither is loosened by this value.
MIN_NAMED_PTM_GAIN = 2
#: Cap auto-composed variable PTMs to avoid combinatorial blow-up.
MAX_RECOMMENDED_PTMS = 3


class ShiftMass(float):
    """Observed shift mass (Da) carrying optional parent proteoform mass (Da)."""

    __slots__ = ("proteoform_mass",)
    proteoform_mass: float | None

    def __new__(cls, value: float, proteoform_mass: float | None = None) -> ShiftMass:
        obj = super().__new__(cls, value)
        obj.proteoform_mass = proteoform_mass
        return obj

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), (float(self), self.proteoform_mass))

    def __deepcopy__(self, _memo: dict[int, Any] | None = None) -> ShiftMass:
        return type(self)(float(self), self.proteoform_mass)

    def to_dict(self) -> dict[str, float | None]:
        """Serialize this shift mass and its optional proteoform mass to a JSON dict."""
        return {"mass": float(self), "proteoform_mass": self.proteoform_mass}

    @classmethod
    def from_raw(cls, raw: Any) -> ShiftMass:
        """Reconstruct a ``ShiftMass`` from a record mapping or legacy float."""
        if isinstance(raw, cls):
            return raw
        if isinstance(raw, Mapping):
            mass = float(raw["mass"])
            pm_raw = raw.get("proteoform_mass")
            pm = float(pm_raw) if pm_raw is not None else None
            if pm is not None and (not math.isfinite(pm) or pm <= 0.0):
                pm = None
            return cls(mass, proteoform_mass=pm)
        return cls(float(raw), proteoform_mass=None)


def serialize_shift_masses(masses: Sequence[Any]) -> list[dict[str, float | None]]:
    """Encode shift masses as JSON-safe dicts preserving ``proteoform_mass``."""
    return [ShiftMass.from_raw(m).to_dict() for m in masses]


def deserialize_shift_masses(raw_masses: Sequence[Any]) -> list[ShiftMass]:
    """Decode persisted shift dicts or legacy floats into ``ShiftMass`` instances."""
    return [ShiftMass.from_raw(m) for m in raw_masses]

_SHIFT_RE = re.compile(r"([+-]?\d+\.\d+)\s*:\s*\[")
_MISCORE_GROUP_RE = re.compile(r"([^;,\[\]\n]+?)\s*:?\s*\[([^\]]+)\]")
_HAS_PCT_RE = re.compile(r":\s*\d+(?:\.\d+)?%")


def resolve_min_occurrences(min_occurrences: int | None = None) -> int:
    """Return validated PTM evidence occurrence threshold, defaulting to ``MIN_OCCURRENCES``."""
    if min_occurrences is None:
        return MIN_OCCURRENCES
    if isinstance(min_occurrences, bool) or not isinstance(min_occurrences, int):
        raise ValueError(f"ptm_min_occurrences must be an integer >= 1, got {min_occurrences!r}")
    if min_occurrences < 1:
        raise ValueError(f"ptm_min_occurrences must be >= 1, got {min_occurrences}")
    return min_occurrences


@dataclass(frozen=True, slots=True)
class ShiftEvidence:
    total: int = 0
    #: Shifts explained by at least one dictionary entry. Distinct from
    #: sum(matched.values()): equal masses are degenerate — a +42.0106 shift is
    #: both `acetyl` and `nterm_acetyl` until its position is known — so one
    #: shift can raise several PTM counts.
    explained: int = 0
    #: PTM id → how many observed shifts it could explain.
    matched: Counter = field(default_factory=Counter)
    #: Shifts inside the calibration band, which speak to tolerance, not PTMs.
    near_zero: int = 0
    #: Recurring masses no dictionary entry explains, most frequent first.
    unexplained_top: tuple[tuple[float, int], ...] = ()
    #: Minimum occurrence threshold carried by this readout.
    min_occurrences: int = MIN_OCCURRENCES
    #: PTM id -> count of shifts where this entry shares the minimum distance among hits.
    primary_matched: Counter = field(default_factory=Counter)
    #: PTM id -> mean mass residual (Da) for nearest-neighbor tie breaking.
    match_distances: dict[str, float] = field(default_factory=dict)

    def as_prompt_block(self, min_occurrences: int | None = None) -> str:
        """Human-readable readout for the reasoning stages.

        States the conclusion, not just the tallies. Shown only the raw counts, a
        run composed a variable-modification set out of two one-hit matches and
        scored below its own best; a single occurrence is noise, and the readout
        has to say so where the numbers are.
        """
        if not self.total:
            return "(no unknown-shift search has run yet)"
        eff_min = resolve_min_occurrences(self.min_occurrences if min_occurrences is None else min_occurrences)
        parts = [f"累计搜索报告 {self.total} 个未知质量偏移。"]
        if self.matched:
            named = "、".join(f"{k}×{n}" for k, n in self.matched.most_common(6))
            parts.append(f"其中可由词典修饰解释的：{named}。")
            rec = recommend(self, min_occurrences=eff_min)
            if rec:
                parts.append(f"**建议组合：{'+'.join(rec)}**（各自出现 ≥{eff_min} 次）。")
            else:
                parts.append(
                    f"**但没有任何一项达到 {eff_min} 次的最低证据量——证据不足，"
                    "不要据此组合变量修饰**；出现一两次属噪声，据此加修饰只会放大搜索空间、"
                    "抬高 decoy 竞争，在固定 FDR 下反而丢鉴定。")
        else:
            parts.append("没有一个能被词典中的修饰解释——该样本的化学不在当前词典覆盖范围内，"
                         "组合变量修饰在此样本上不会有收益。")
        if self.near_zero:
            parts.append(
                f"另有 {self.near_zero} 个偏移落在 ±{CALIBRATION_BAND_DA} Da 内，"
                "属前体质量校准残差而非修饰，它指向 mass_error_tolerance 而非 PTM 轴。")
        if self.unexplained_top:
            top = "、".join(f"{m:+.4f}×{n}" for m, n in self.unexplained_top[:4])
            parts.append(f"反复出现但无法解释的质量：{top}。")
        return "".join(parts)


def is_isotope_shift(delta_da: float, tol: float = MATCH_TOLERANCE_DA) -> bool:
    """Return True when *delta_da* falls within *tol* of a small 13C isotope multiple (±1..3)."""
    k = round(delta_da / ISOTOPE_SPACING_DA)
    return 0 < abs(k) <= _ISOTOPE_MAX_MULTIPLE and abs(delta_da - k * ISOTOPE_SPACING_DA) <= tol


def parse_shift_column(value: str) -> list[float]:
    """Parse TopPIC's `Unexpected modifications` cell, e.g. `+42.0106:[3];-1.0:[9]`."""
    return [float(m.group(1)) for m in _SHIFT_RE.finditer(value or "")]


def ptm_match_tolerance(proteoform_mass: float | None = None) -> float:
    """Compute PTM dictionary tolerance as clamp(mass * 10e-6, 0.05, 0.15) Da."""
    if proteoform_mass is None or isinstance(proteoform_mass, bool):
        return DEFAULT_PTM_TOLERANCE_DA
    try:
        mass = float(proteoform_mass)
    except (TypeError, ValueError):
        return DEFAULT_PTM_TOLERANCE_DA
    if not math.isfinite(mass) or mass <= 0.0:
        return DEFAULT_PTM_TOLERANCE_DA
    return min(MAX_PTM_TOLERANCE_DA, max(DEFAULT_PTM_TOLERANCE_DA, mass * (PTM_TOLERANCE_PPM * 1e-6)))


def _matched_entries(
    delta_da: float,
    atomic: Mapping[str, Mapping[str, Any]],
    proteoform_mass: float | None = None,
) -> list[tuple[float, str]]:
    tol = ptm_match_tolerance(proteoform_mass)
    hits = [
        (abs(delta_da - float(v["mass"])), k)
        for k, v in atomic.items()
        if abs(delta_da - float(v["mass"])) <= tol
    ]
    hits.sort(key=lambda item: (round(item[0], 9), item[1]))
    return hits


def match_dictionary(delta_da: float, proteoform_mass: float | None = None) -> list[str]:
    """Return all dictionary PTM ids within tolerance, ordered by nearest-neighbor distance."""
    atomic = load_dictionary()["atomic_ptms"]
    return [k for _dist, k in _matched_entries(delta_da, atomic, proteoform_mass)]


def _parse_proteoform_mass(raw: str | None) -> float | None:
    if not raw:
        return None
    try:
        mass = float(raw)
    except (TypeError, ValueError):
        return None
    return mass if math.isfinite(mass) and mass > 0.0 else None


def _parse_miscore_flag(stripped: str, current: bool | None) -> bool | None:
    val = stripped.split(":", 1)[1].strip().upper()
    if val in ("TRUE", "YES", "1"):
        return True
    if val in ("FALSE", "NO", "0"):
        return False
    return current


def _parse_local_mod_entry(line: str) -> tuple[str, float] | None:
    parts = line.split("\t")
    if len(parts) < 2:
        return None
    name = parts[0].strip().casefold()
    if not name:
        return None
    try:
        mass = float(parts[1].strip())
    except ValueError:
        return None
    return (name, mass) if math.isfinite(mass) else None


_LOCAL_MODS_BEGIN = "Localization modifications BEGIN"
_LOCAL_MODS_END = "Localization modifications END"


def _read_tsv_header_meta(fh: Iterable[str]) -> tuple[list[str], bool | None, dict[str, float]]:
    """Advance past TSV metadata preamble, returning columns, MIScore flag, and local-PTM masses."""
    cols: list[str] = []
    miscore_enabled: bool | None = None
    local_mods: dict[str, float] = {}
    in_local = False
    for line in fh:
        if line.startswith("Data file name\t"):
            cols = line.rstrip("\n").split("\t")
            break
        stripped = line.strip().lstrip("#").strip()
        if stripped in (_LOCAL_MODS_BEGIN, _LOCAL_MODS_END):
            in_local = stripped == _LOCAL_MODS_BEGIN
        elif in_local:
            if (entry := _parse_local_mod_entry(line)) is not None:
                local_mods[entry[0]] = entry[1]
        elif stripped.startswith("Localization with MIScore:"):
            miscore_enabled = _parse_miscore_flag(stripped, miscore_enabled)
    return cols, miscore_enabled, local_mods


def _parse_var_ptm_tokens(cell: str) -> list[str]:
    if not cell or cell.strip() in ("-", ""):
        return []
    out: list[str] = []
    for raw in re.split(r"[;,]", cell):
        tok = raw.strip()
        if not tok or tok == "-" or _HAS_PCT_RE.search(tok):
            continue
        base = re.split(r"[\[:]", tok, maxsplit=1)[0].strip().casefold()
        if base:
            out.append(base)
    return out


def _iter_atomic_ptm_aliases() -> Iterable[tuple[str, float, str]]:
    """Yield (casefolded_name, mass_da, ptm_id) across dictionary and site-split forms."""
    atomic = load_dictionary()["atomic_ptms"]
    for ptm_id, entry in atomic.items():
        mass = float(entry["mass"])
        yield ptm_id.casefold(), mass, ptm_id
        yield str(entry["name"]).casefold(), mass, ptm_id
        for mod in modifications_for_sites(
            entry["name"], mass, entry["residues"], unimod_id=int(entry.get("unimod_id", -1)),
        ):
            yield str(mod["name"]).casefold(), float(mod["mass"]), ptm_id


def _ptm_name_mass_map(header_local_mods: Mapping[str, float]) -> dict[str, float]:
    """Map casefolded TopPIC PTM names (dictionary, site-split, and header) to mass (Da)."""
    mapping = {name: mass for name, mass, _ in _iter_atomic_ptm_aliases()}
    mapping.update(header_local_mods)
    return mapping


def _localized_ptm_name_counts(cell: str) -> Counter[str]:
    counts: Counter[str] = Counter()
    if not cell or cell.strip() in ("-", ""):
        return counts
    for match in _MISCORE_GROUP_RE.finditer(cell):
        if _HAS_PCT_RE.search(match.group(2)):
            name = match.group(1).strip().casefold()
            if name:
                counts[name] += 1
    return counts


def _localized_ptm_masses(row: Mapping[str, str], name_map: Mapping[str, float]) -> list[float]:
    var_counts = _localized_ptm_name_counts(row.get("Variable PTMs") or "")
    mis_counts = _localized_ptm_name_counts(row.get("MIScore") or "")
    if not var_counts and not mis_counts:
        return []
    masses: list[float] = []
    for name in dict.fromkeys((*var_counts, *mis_counts)):
        if (mass := name_map.get(name)) is None:
            continue
        masses.extend([mass] * max(var_counts[name], mis_counts[name]))
    return masses


def parse_proteoform_tsv(
    path: Path | str,
    *,
    roots: tuple[Path, ...] = (),
) -> list[float]:
    """Every unknown shift or -B localized PTM mass in passing target rows (<= 1% FDR)."""
    from topdown_agent.runtime.experimentalist.evidence import resolve_effective_roots

    masses: list[float] = []
    effective_roots = resolve_effective_roots(roots)
    try:
        fh = run_io.open_read_path(path, roots=effective_roots, errors="replace")
    except beneath_io.BeneathPathError as exc:
        logger.warning("Refusing out-of-run PTM TSV %s outside %s: %s", path, effective_roots, exc)
        raise
    with fh:
        cols, miscore_enabled, header_local_mods = _read_tsv_header_meta(fh)
        if not cols or "Unexpected modifications" not in cols or _PROTEOFORM_Q_COL not in cols:
            return masses
        name_map = _ptm_name_mass_map(header_local_mods) if miscore_enabled is not False else {}
        for row in csv.DictReader(fh, fieldnames=cols, delimiter="\t"):
            if _safe_float(row.get(_PROTEOFORM_Q_COL), 1.0) > _FIXED_FDR_CUTOFF:
                continue
            acc = (row.get("Protein accession") or "").strip()
            if not acc or acc.startswith("DECOY_"):
                continue
            pmass = _parse_proteoform_mass(row.get(_PROTEOFORM_MASS_COL))
            row_shifts = list(parse_shift_column(row.get("Unexpected modifications") or ""))
            if name_map:
                row_shifts.extend(_localized_ptm_masses(row, name_map))
            masses.extend(ShiftMass(shift, proteoform_mass=pmass) for shift in row_shifts)
    return masses


def _resolve_proteoform_mass(
    shift: float,
    proteoform_masses: Sequence[float | None] | None,
    idx: int,
) -> float | None:
    if proteoform_masses is not None and idx < len(proteoform_masses):
        return proteoform_masses[idx]
    return getattr(shift, "proteoform_mass", None)


def _accumulate_hits(
    hits: list[tuple[float, str]],
    matched: Counter,
    primary_matched: Counter,
    dist_sum: dict[str, float],
) -> None:
    best_dist = hits[0][0]
    for dist, k in hits:
        matched[k] += 1
        dist_sum[k] = dist_sum.get(k, 0.0) + dist
        if dist <= best_dist + 1e-6:
            primary_matched[k] += 1


def summarize(
    masses: Sequence[float],
    min_occurrences: int | None = None,
    proteoform_masses: Sequence[float | None] | None = None,
) -> ShiftEvidence:
    """Group observed shifts into dictionary matches, calibration, and the rest."""
    eff_min = resolve_min_occurrences(min_occurrences)
    atomic = load_dictionary()["atomic_ptms"]
    matched: Counter = Counter()
    primary_matched: Counter = Counter()
    dist_sum: dict[str, float] = {}
    near_zero = explained = 0
    unexplained: list[float] = []
    for idx, raw in enumerate(masses):
        item = ShiftMass.from_raw(raw)
        m = float(item)
        if abs(m) <= CALIBRATION_BAND_DA:
            near_zero += 1
            continue
        if is_isotope_shift(m):
            continue
        hits = _matched_entries(m, atomic, _resolve_proteoform_mass(item, proteoform_masses, idx))
        if hits:
            explained += 1
            _accumulate_hits(hits, matched, primary_matched, dist_sum)
        else:
            unexplained.append(item)
    match_distances = {k: dist_sum[k] / matched[k] for k in matched}
    # Cluster unexplained shifts on the 2 * MATCH_TOLERANCE_DA (0.04 Da) grid used by SAV matching.
    clusters: Counter = Counter(round(m / (2 * MATCH_TOLERANCE_DA)) for m in unexplained)
    top = tuple(sorted(
        ((k * 2 * MATCH_TOLERANCE_DA, n) for k, n in clusters.items() if n >= eff_min),
        key=lambda kv: -kv[1],
    ))
    return ShiftEvidence(
        total=len(masses), explained=explained, matched=matched,
        near_zero=near_zero, unexplained_top=top, min_occurrences=eff_min,
        primary_matched=primary_matched, match_distances=match_distances,
    )


def merge(*evidences: ShiftEvidence) -> ShiftEvidence:
    """Pool evidence across cycles.

    Counting per cycle keeps every tally far below the recommendation bar — one
    cycle of one sample yielded 52 shifts where the run as a whole had ten times
    that — so the layer could never recommend anything and the model was left
    composing from single occurrences.
    """
    total = explained = near_zero = 0
    matched: Counter = Counter()
    primary_matched: Counter = Counter()
    dist_sum: dict[str, float] = {}
    unexplained: Counter = Counter()
    for ev in evidences:
        total += ev.total
        explained += ev.explained
        near_zero += ev.near_zero
        matched.update(ev.matched)
        primary_matched.update(ev.primary_matched or ev.matched)
        for k, count in ev.matched.items():
            dist_sum[k] = dist_sum.get(k, 0.0) + ev.match_distances.get(k, 0.0) * count
        for m, n in ev.unexplained_top:
            unexplained[round(m / (2 * MATCH_TOLERANCE_DA))] += n
    match_distances = {k: dist_sum[k] / matched[k] for k in matched if matched[k] > 0}
    top = tuple(sorted(
        ((k * 2 * MATCH_TOLERANCE_DA, n) for k, n in unexplained.items()),
        key=lambda kv: -kv[1]))
    eff_min = min((ev.min_occurrences for ev in evidences), default=MIN_OCCURRENCES)
    return ShiftEvidence(
        total=total, explained=explained, matched=matched,
        near_zero=near_zero, unexplained_top=top, min_occurrences=eff_min,
        primary_matched=primary_matched, match_distances=match_distances,
    )


def _is_site_subset(atomic: dict[str, Any], chosen: list[str], candidate_id: str) -> bool:
    """Return True when an equal-mass entry only repeats a subset of an already selected entry's sites."""
    cand = atomic.get(candidate_id)
    if not cand:
        return False
    cand_mass = float(cand["mass"])
    cand_sites = set(cand["residues"])
    for prev_id in chosen:
        prev = atomic.get(prev_id)
        if prev and abs(float(prev["mass"]) - cand_mass) <= 1e-6 and cand_sites <= set(prev["residues"]):
            return True
    return False


def _fold_trial_matches(
    ev: ShiftEvidence,
    matched: Counter,
    primary_matched: Counter,
    match_distances: dict[str, float],
) -> None:
    use_prim = bool(ev.primary_matched)
    for k, n in ev.matched.items():
        prim = ev.primary_matched.get(k, 0) if use_prim else n
        primary_matched[k] = max(primary_matched[k], prim)
        dist = ev.match_distances.get(k, 0.0)
        if n > matched[k] or (n == matched[k] and dist < match_distances.get(k, math.inf)):
            matched[k] = n
            match_distances[k] = dist


def summarize_by_trial(
    by_trial: Mapping[str, Sequence[float]],
    min_occurrences: int | None = None,
) -> ShiftEvidence:
    """Aggregate shift evidence keyed by unique trial_id without cross-trial count stacking."""
    eff_min = resolve_min_occurrences(min_occurrences)
    if not by_trial:
        return ShiftEvidence(min_occurrences=eff_min)
    per_trial = [summarize(list(masses), min_occurrences=eff_min) for masses in by_trial.values()]
    matched: Counter = Counter()
    primary_matched: Counter = Counter()
    match_distances: dict[str, float] = {}
    bins: dict[int, int] = {}
    for ev in per_trial:
        _fold_trial_matches(ev, matched, primary_matched, match_distances)
        for m, n in ev.unexplained_top:
            key = round(m / (2 * MATCH_TOLERANCE_DA))
            bins[key] = max(bins.get(key, 0), n)
    top = tuple(sorted(((b * 2 * MATCH_TOLERANCE_DA, n) for b, n in bins.items()), key=lambda kv: -kv[1]))
    return ShiftEvidence(
        total=max(ev.total for ev in per_trial),
        explained=max(ev.explained for ev in per_trial),
        matched=matched,
        near_zero=max(ev.near_zero for ev in per_trial),
        unexplained_top=top,
        min_occurrences=eff_min,
        primary_matched=primary_matched,
        match_distances=match_distances,
    )


def recommend(
    evidence: ShiftEvidence,
    min_occurrences: int | None = None,
    max_candidates: int = MAX_RECOMMENDED_PTMS,
) -> list[str]:
    """PTM ids worth composing into a variable-modification set.

    Empty when nothing recurs — a sample whose shifts the dictionary cannot
    explain gets no recommendation rather than a scenario guess.
    """
    if max_candidates <= 0:
        return []
    eff_min = resolve_min_occurrences(evidence.min_occurrences if min_occurrences is None else min_occurrences)
    atomic = load_dictionary()["atomic_ptms"]
    use_primary = bool(evidence.primary_matched)
    ranked = sorted(
        (kv for kv in evidence.matched.items() if kv[1] >= eff_min),
        key=lambda kv: (
            -(evidence.primary_matched.get(kv[0], 0) if use_primary else kv[1]),
            -kv[1],
            round(evidence.match_distances.get(kv[0], 0.0), 9),
            kv[0],
        ),
    )
    selected: list[str] = []
    for ptm_id, _count in ranked:
        if _is_site_subset(atomic, selected, ptm_id):
            continue
        selected.append(ptm_id)
        if len(selected) >= max_candidates:
            break
    return selected


def _tsv_paths_in_cycle(cycle_dir: Path) -> list[Path]:
    paths: list[Path] = []
    try:
        subs = beneath_io.listdir(cycle_dir, ".")
    except FileNotFoundError:
        return paths
    for sub in sorted(subs, key=lambda e: e.name):
        if sub.is_symlink() or not sub.is_dir(follow_symlinks=False):
            continue
        for entry in sorted(beneath_io.listdir(cycle_dir, sub.name), key=lambda e: e.name):
            if not entry.is_symlink() and fnmatchcase(entry.name, "*_toppic_proteoform.tsv"):
                paths.append(cycle_dir / sub.name / entry.name)
    return paths


def evidence_from_run(cycle_dirs: list[Path], min_occurrences: int | None = None) -> ShiftEvidence:
    """Summarize shifts per trial directory without stacking counts across trials."""
    by_trial: dict[str, list[float]] = {}
    for d in cycle_dirs:
        root = Path(d)
        for tsv in _tsv_paths_in_cycle(root):
            by_trial.setdefault(str(tsv.parent), []).extend(parse_proteoform_tsv(tsv, roots=(root,)))
    return summarize_by_trial(by_trial, min_occurrences=min_occurrences)


def _collect_local_mods(atomic: Mapping[str, Mapping[str, Any]], ptm_ids: Iterable[str]) -> list[dict[str, Any]]:
    mods: list[dict[str, Any]] = []
    seen: set[tuple[float, str, str]] = set()
    for ptm_id in ptm_ids:
        entry = atomic[ptm_id]
        site_mods = modifications_for_sites(
            entry["name"], entry["mass"], entry["residues"], unimod_id=int(entry.get("unimod_id", -1)),
        )
        for mod in site_mods:
            residues = str(mod.get("residues", ""))
            key = (round(float(mod["mass"]), 6), residues, str(mod.get("position", "")))
            if "-" in residues or key in seen:
                continue
            seen.add(key)
            mods.append(mod)
    return mods


def local_ptm_mod_text(ptm_ids: Iterable[str] | None = None) -> str:
    """Render a valid TopPIC 5-column local-PTM table for MIScore localization."""
    atomic = load_dictionary()["atomic_ptms"]
    ids = [p for p in ptm_ids if p in atomic] if ptm_ids is not None else list(atomic)
    if not ids:
        ids = list(atomic)
    return "# Local modifications for MIScore\n" + format_modifications(_collect_local_mods(atomic, ids))


@dataclass(frozen=True, slots=True)
class ProteoformAnnotationCounts:
    """Target 1% FDR proteoform counts partitioned by dictionary named PTMs vs unknown shifts."""

    named_ptm_proteoform_count: int = 0
    unknown_shift_proteoform_count: int = 0
    named_ptm_keys: tuple[tuple[str, float | None], ...] = ()
    unknown_shift_keys: tuple[tuple[str, float | None], ...] = ()


def _var_ptm_dict_tokens(cell: str, name_map: Mapping[str, float]) -> bool:
    return any(base in name_map for base in _parse_var_ptm_tokens(cell))


def _row_annotation_flags(
    low: Mapping[str, str], name_map: Mapping[str, float], miscore_allowed: bool,
) -> tuple[bool, bool]:
    var_cell, misc_cell = low.get("variable ptms", ""), low.get("miscore", "")
    unexp_cell = low.get("unexpected modifications", "").strip()
    n_unexp = max(int(_safe_float(low.get("# unexpected modifications", ""), 0.0)), 0)
    loc_dict = var_loc = 0
    if miscore_allowed:
        loc_dict = sum(c for nm, c in _localized_ptm_name_counts(misc_cell).items() if nm in name_map)
        var_loc = sum(c for nm, c in _localized_ptm_name_counts(var_cell).items() if nm in name_map)
    has_named = loc_dict > 0 or var_loc > 0 or _var_ptm_dict_tokens(var_cell, name_map)
    has_unknown = n_unexp > loc_dict or (n_unexp == 0 and unexp_cell not in ("", "-", "0") and loc_dict == 0)
    return has_named, has_unknown


def summarize_proteoform_annotations_stream(
    fh: Iterable[str], *, max_qvalue: float = 0.01,
) -> ProteoformAnnotationCounts:
    """Count 1% FDR target proteoforms carrying dictionary named PTMs vs unknown shifts."""
    from topdown_agent.runtime.experimentalist.evidence import identity

    cols, miscore_enabled, _local_mods = _read_tsv_header_meta(fh)
    miscore_allowed = miscore_enabled is not False
    if not cols:
        return ProteoformAnnotationCounts()
    name_map, named_count, unknown_count = _ptm_name_mass_map({}), 0, 0
    named_keys: set[tuple[str, float | None]] = set()
    unknown_keys: set[tuple[str, float | None]] = set()
    for row in csv.DictReader(fh, fieldnames=cols, delimiter="\t", restval=""):
        low = {k.casefold(): (v or "") for k, v in row.items() if k is not None}
        acc = low.get("protein accession", "").strip()
        qval = _safe_float(low.get("proteoform-level q-value", "").strip())
        if not acc or acc.upper().startswith("DECOY_") or qval is None or not math.isfinite(qval) or qval > max_qvalue:
            continue
        has_named, has_unknown = _row_annotation_flags(low, name_map, miscore_allowed)
        key = identity({
            "Protein accession": acc, "Proteoform mass": low.get("proteoform mass", ""),
            "Adjusted precursor mass": low.get("adjusted precursor mass", ""),
            "Precursor mass": low.get("precursor mass", ""),
        })
        if has_named:
            named_count += 1
            named_keys.add(key)
        if has_unknown:
            unknown_count += 1
            unknown_keys.add(key)
    return ProteoformAnnotationCounts(
        named_ptm_proteoform_count=named_count, unknown_shift_proteoform_count=unknown_count,
        named_ptm_keys=tuple(sorted(named_keys, key=_ann_key_order)),
        unknown_shift_keys=tuple(sorted(unknown_keys, key=_ann_key_order)),
    )


def _ann_key_order(k: tuple[str, float | None]) -> tuple[str, float]:
    return (k[0], -1.0 if k[1] is None else k[1])


def summarize_proteoform_annotations(
    tsv_path: str | Path,
    *,
    roots: Sequence[str | Path] = (),
    max_qvalue: float = 0.01,
) -> ProteoformAnnotationCounts:
    """Read ``tsv_path`` within confined roots and summarize named-PTM vs unknown-shift counts."""
    from topdown_agent.runtime.experimentalist.evidence import resolve_effective_roots

    path = Path(tsv_path)
    eff_roots = resolve_effective_roots(roots) or (path.resolve().parent,)
    with run_io.open_read_path(path, roots=eff_roots) as fh:
        return summarize_proteoform_annotations_stream(fh, max_qvalue=max_qvalue)


def _resolved_trial_counts(trial: Any, *, roots: Sequence[str | Path] = ()) -> tuple[int | None, int | None]:
    from topdown_agent.runtime.experimentalist import trials as T

    named, unknown = T.resolved_named_ptm_count(trial), T.resolved_unknown_shift_count(trial)
    result_tsv = getattr(trial, "result_tsv", None)
    if (named is not None and unknown is not None) or not result_tsv:
        return named, unknown
    try:
        counts = summarize_proteoform_annotations(result_tsv, roots=roots)
    except (beneath_io.BeneathPathError, FileNotFoundError, OSError):
        return named, unknown
    return (
        counts.named_ptm_proteoform_count if named is None else named,
        counts.unknown_shift_proteoform_count if unknown is None else unknown,
    )


def populate_trial_annotations(trial: Any, tsv: Path | None, *, roots: Sequence[str | Path] = ()) -> None:
    """Populate named-PTM and unknown-shift counts on ``trial`` and ``trial.diagnostics``."""
    if tsv is not None and trial.status == "ok" and "named_ptm_proteoform_count" not in trial.diagnostics:
        counts = summarize_proteoform_annotations(tsv, roots=roots)
        trial.diagnostics["named_ptm_proteoform_count"] = float(counts.named_ptm_proteoform_count)
        trial.diagnostics["unknown_shift_proteoform_count"] = float(counts.unknown_shift_proteoform_count)
    if "named_ptm_proteoform_count" in trial.diagnostics:
        trial.named_ptm_count = int(trial.diagnostics["named_ptm_proteoform_count"])
    if "unknown_shift_proteoform_count" in trial.diagnostics:
        trial.unknown_shift_count = int(trial.diagnostics["unknown_shift_proteoform_count"])


def selection_annotation_fields(base: Any, inc: Any, *, roots: Sequence[str | Path] = ()) -> dict[str, int | None]:
    """Selection-split named-PTM and unknown-shift fields for verification records."""
    b_named, b_unk = _resolved_trial_counts(base, roots=roots)
    i_named, i_unk = _resolved_trial_counts(inc, roots=roots)
    return {
        "baseline_selection_named_ptm": b_named, "incumbent_selection_named_ptm": i_named,
        "baseline_selection_unknown_shift": b_unk, "incumbent_selection_unknown_shift": i_unk,
    }


def gains_named_ptms(inc: Any, trial: Any, *, roots: Sequence[str | Path] = ()) -> bool:
    """True when ``trial`` has at least ``MIN_NAMED_PTM_GAIN`` more named-PTM proteoforms than ``inc``."""
    inc_named = _resolved_trial_counts(inc, roots=roots)[0] or 0
    return (_resolved_trial_counts(trial, roots=roots)[0] or 0) - inc_named >= MIN_NAMED_PTM_GAIN


def replaces_on_tie(inc: Any, trial: Any, *, roots: Sequence[str | Path] = ()) -> bool:
    """Select by higher dictionary named-PTM count at tied PFM, then fewer changed knobs."""
    from topdown_agent.runtime.experimentalist import trials as T

    inc_named = _resolved_trial_counts(inc, roots=roots)[0] or 0
    trial_named = _resolved_trial_counts(trial, roots=roots)[0] or 0
    if trial_named != inc_named:
        return trial_named > inc_named
    return T.n_changes(trial.config) < T.n_changes(inc.config)


def heldout_annotation_verdict(
    vb: Any, vi: Any, hp: Mapping[str, Any] | None, *, roots: Sequence[str | Path] = (), adopt_p: float = 0.05,
) -> tuple[dict[str, Any], bool, dict[str, Any] | None]:
    """Compare holdout B named-PTM explanations and return ``(fields, adopt_on_annotation_gain, paired)``."""
    from topdown_agent.runtime.experimentalist import evidence as E

    if not getattr(vb, "result_tsv", None) or not getattr(vi, "result_tsv", None):
        return {}, False, None
    vb_ann = summarize_proteoform_annotations(vb.result_tsv, roots=roots)
    vi_ann = summarize_proteoform_annotations(vi.result_tsv, roots=roots)
    ann_hp = E.mcnemar(vb_ann.named_ptm_keys, vi_ann.named_ptm_keys)
    fields: dict[str, Any] = {
        "baseline_heldout_named_ptm": vb_ann.named_ptm_proteoform_count,
        "incumbent_heldout_named_ptm": vi_ann.named_ptm_proteoform_count,
        "baseline_heldout_unknown_shift": vb_ann.unknown_shift_proteoform_count,
        "incumbent_heldout_unknown_shift": vi_ann.unknown_shift_proteoform_count,
        "heldout_annotation_paired": ann_hp,
    }
    adopt = bool(
        vb.pfm is not None and vi.pfm is not None and vi.pfm > 0 and vi.pfm >= vb.pfm
        and hp is not None and hp["delta"] >= 0 and ann_hp["delta"] > 0 and ann_hp["p_gain"] <= adopt_p
    )
    return fields, adopt, ann_hp


__all__ = [
    "ProteoformAnnotationCounts",
    "ShiftEvidence", "ShiftMass", "serialize_shift_masses", "deserialize_shift_masses",
    "is_isotope_shift", "parse_shift_column", "parse_proteoform_tsv",
    "summarize_proteoform_annotations", "summarize_proteoform_annotations_stream",
    "count_named_ptm_ids", "count_named_ptm_ids_stream",
    "ptm_match_tolerance", "match_dictionary", "summarize", "summarize_by_trial", "merge", "recommend",
    "evidence_from_run", "local_ptm_mod_text", "resolve_min_occurrences",
    "CALIBRATION_BAND_DA", "ISOTOPE_SPACING_DA", "MATCH_TOLERANCE_DA",
    "PTM_TOLERANCE_PPM", "DEFAULT_PTM_TOLERANCE_DA", "MAX_PTM_TOLERANCE_DA",
    "MIN_NAMED_PTM_GAIN", "MIN_OCCURRENCES", "MAX_RECOMMENDED_PTMS",
]
