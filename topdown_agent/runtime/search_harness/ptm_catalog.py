"""Unified PTM catalog, open mass-shift clustering, and five-field table rendering."""
from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from topdown_agent.runtime.ptm_format import (
    AMINO_ACIDS,
    PTM_POSITIONS,
    PTMFormatError,
    format_modifications,
    modifications_for_sites,
)

_DICT_PATH = Path(__file__).resolve().parents[1] / "experimentalist" / "ptm_dictionary.json"

# Canonical short names, Unimod IDs, and extra aliases unifying ptm_dictionary.json and KNOWN_PTMS.
_CANONICAL_META: dict[str, tuple[str, int, tuple[str, ...]]] = {
    "acetyl": ("Acetyl", 1, ("Acetyl", "Acetylation")),
    "methyl": ("Methyl", 34, ("Methyl", "Methylation")),
    "dimethyl": ("Dimethyl", 36, ("Dimethyl", "Dimethylation")),
    "trimethyl": ("Trimethyl", 37, ("Trimethyl", "Trimethylation")),
    "phospho": ("Phospho", 21, ("Phospho", "Phosphorylation")),
    "ubiquitin": ("GG-ubiquitin", 121, ("GG-ubiquitin", "GG remnant", "GlyGly", "Ubiquitination")),
    "sumo": ("SUMO", -1, ("SUMO", "SUMO remnant")),
    "oxidation": ("Oxidation", 35, ("Oxidation",)),
    "deamidation": ("Deamidation", 7, ("Deamidation", "Deamidated")),
    "carbamidomethyl": ("Carbamidomethyl", 4, ("Carbamidomethyl", "Carbamidomethylation")),
    "nterm_acetyl": ("N-term Acetyl", 1, ("N-term Acetyl",)),
    "nterm_methionine_loss": ("Met-loss", 765, ("Met-loss",)),
    "pyroglu_e": ("PyroGlu-E", 27, ("PyroGlu from E", "PyroGlu-E")),
    "pyroglu_q": ("PyroGlu-Q", 28, ("PyroGlu from Q", "PyroGlu-Q")),
    "formyl": ("Formyl", 122, ("Formyl", "Formylation")),
    "glycation": ("Glycation", 41, ("Glycation", "Glycation (Hex)")),
    "succinyl": ("Succinyl", 64, ("Succinyl", "Succinylation")),
}

_EXTRA_ENTRIES: tuple[dict[str, Any], ...] = (
    {
        "ptm_id": "crotonyl",
        "name": "Crotonylation",
        "short_name": "Crotonyl",
        "mass_da": 68.026215,
        "sites": ("K",),
        "unimod_id": 1363,
        "aliases": ("Crotonyl", "Crotonylation"),
    },
)


@dataclass(frozen=True, slots=True)
class PtmEntry:
    """Single canonical post-translational modification entry."""

    ptm_id: str
    name: str
    mass_da: float
    sites: tuple[str, ...]
    unimod_id: int = -1
    short_name: str = ""
    aliases: tuple[str, ...] = ()

    @property
    def label(self) -> str:
        """Short canonical display name used for mass-discovery reporting."""
        return self.short_name or self.name


@dataclass(frozen=True, slots=True)
class PtmScenario:
    """Preset biological modification scenario loaded from the PTM dictionary."""

    scenario_id: str
    description: str
    variable_ptm_ids: tuple[str, ...]
    num_shift_hybrid: int = 1

    def to_dict(self) -> dict[str, Any]:
        """Serialize scenario fields to a JSON-safe mapping."""
        return {
            "scenario_id": self.scenario_id,
            "description": self.description,
            "variable_ptm_ids": list(self.variable_ptm_ids),
            "num_shift_hybrid": self.num_shift_hybrid,
        }


@dataclass(frozen=True, slots=True)
class ShiftObservation:
    """One observed modification mass shift with optional sequence context."""

    mass_da: float
    residue: str = ""
    position: str = "any"
    protein: str = ""
    proteoform: str = ""
    miscore: float | None = None
    start_residue: int | None = None
    end_residue: int | None = None


@dataclass(frozen=True, slots=True)
class CatalogMatch:
    """One catalog entry matching a queried mass shift within tolerance."""

    entry: PtmEntry
    delta_da: float


@dataclass(frozen=True, slots=True)
class CatalogMatchResult:
    """All catalog matches for a mass shift plus ambiguity flag."""

    query_mass_da: float
    matches: tuple[CatalogMatch, ...]
    ambiguous: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize catalog match results to a JSON-safe mapping."""
        return {
            "query_mass_da": self.query_mass_da,
            "matches": [{"ptm_id": m.entry.ptm_id, "delta_da": m.delta_da} for m in self.matches],
            "ambiguous": self.ambiguous,
        }


@dataclass(frozen=True, slots=True)
class ShiftCluster:
    """Deterministic cluster of observed mass shifts with inferred site context."""

    center_mass_da: float
    support: int
    min_mass_da: float
    max_mass_da: float
    candidate_residues: tuple[str, ...]
    positions: tuple[str, ...]
    catalog_matches: tuple[str, ...] = ()
    ambiguous: bool = False
    proteins: tuple[str, ...] = ()
    intervals: tuple[tuple[str, int, int], ...] = ()


@dataclass(frozen=True, slots=True)
class CustomShiftSpec:
    """Specification for promoting an uncataloged mass shift into a custom mod row."""

    name: str
    mass_da: float
    residues: str
    position: str = "any"
    unimod_id: int = -1


_MAX_SHIFT_DA = 10000.0
_PRECURSOR_RESIDUAL_DA = 0.1
_ISOTOPE_STEP_DA = 1.00235
_ISOTOPE_TOL_DA = 0.03


def is_artifact_mass_shift(mass_da: float) -> bool:
    """Return True for non-finite, extreme, precursor-residual, or 13C isotope peak-picking shifts."""
    if not math.isfinite(mass_da):
        return True
    mag = abs(mass_da)
    if mag > _MAX_SHIFT_DA or mag <= _PRECURSOR_RESIDUAL_DA:
        return True
    return any(abs(mag - k * _ISOTOPE_STEP_DA) <= _ISOTOPE_TOL_DA for k in (1, 2, 3))


def _entry_site_names(entry: PtmEntry) -> tuple[str, ...]:
    try:
        rows = modifications_for_sites(entry.name, entry.mass_da, entry.sites, unimod_id=entry.unimod_id)
    except PTMFormatError:
        return ()
    return tuple(str(r["name"]) for r in rows if r.get("name"))


class PtmCatalog:
    """Immutable single-source PTM catalog unifying dictionary and discovery tables."""

    def __init__(self, entries: Sequence[PtmEntry], scenarios: Mapping[str, PtmScenario]) -> None:
        self._entries = tuple(entries)
        self._by_id: dict[str, PtmEntry] = {e.ptm_id: e for e in self._entries}
        self._scenarios: dict[str, PtmScenario] = dict(scenarios)
        by_name: dict[str, PtmEntry] = {}
        for entry in self._entries:
            keys = (entry.ptm_id, entry.name, entry.short_name, *entry.aliases, *_entry_site_names(entry))
            for key in keys:
                norm = key.strip().lower()
                if norm and norm not in by_name:
                    by_name[norm] = entry
        self._by_name = by_name

    @property
    def entries(self) -> tuple[PtmEntry, ...]:
        return self._entries

    @property
    def scenarios(self) -> dict[str, PtmScenario]:
        return dict(self._scenarios)

    def get(self, ptm_id: str) -> PtmEntry | None:
        return self._by_id.get(ptm_id)

    def get_by_name(self, name: str) -> PtmEntry | None:
        return self._by_name.get(name.strip().lower())

    def scenario(self, scenario_id: str) -> PtmScenario | None:
        return self._scenarios.get(scenario_id)

    def match_catalog(self, mass_da: float, *, tolerance_da: float = 0.02) -> CatalogMatchResult:
        """Return all catalog entries within *tolerance_da* Da and whether the match is ambiguous."""
        if not math.isfinite(mass_da):
            raise ValueError(f"mass_da must be finite, got {mass_da!r}")
        if not math.isfinite(tolerance_da) or tolerance_da < 0.0:
            raise ValueError(f"tolerance_da must be finite and >= 0, got {tolerance_da!r}")
        hits: list[CatalogMatch] = []
        for entry in self._entries:
            delta = mass_da - entry.mass_da
            if abs(delta) <= tolerance_da:
                hits.append(CatalogMatch(entry=entry, delta_da=round(delta, 6)))
        hits.sort(key=lambda m: (abs(m.delta_da), m.entry.ptm_id))
        return CatalogMatchResult(query_mass_da=round(mass_da, 6), matches=tuple(hits), ambiguous=len(hits) > 1)

    def short_name_mass_map(self, *, blind_safe: bool = False) -> dict[str, float]:
        """Derive a deduplicated canonical short-name -> mass map preserving primary entries."""
        out: dict[str, float] = {}
        seen_masses: set[float] = set()
        for entry in self._entries:
            if blind_safe and is_artifact_mass_shift(entry.mass_da):
                continue
            mass_key = round(entry.mass_da, 6)
            if mass_key in seen_masses:
                continue
            seen_masses.add(mass_key)
            out[entry.label] = entry.mass_da
        return out

    def alias_mass_map(self) -> dict[str, float]:
        """Derive a name/alias -> mass map covering canonical short names, dictionary names, and site-split rows."""
        out: dict[str, float] = {}
        for entry in self._entries:
            for key in (entry.label, entry.name, *entry.aliases, *_entry_site_names(entry)):
                if key and key not in out:
                    out[key] = entry.mass_da
        return out


def _load_catalog_from_path(dict_path: Path) -> PtmCatalog:
    raw = json.loads(dict_path.read_text(encoding="utf-8"))
    entries: list[PtmEntry] = []
    seen_ids: set[str] = set()
    for ptm_id, info in (raw.get("atomic_ptms") or {}).items():
        short_name, default_unimod, aliases = _CANONICAL_META.get(ptm_id, (info["name"], -1, ()))
        entry = PtmEntry(
            ptm_id=ptm_id,
            name=str(info["name"]),
            mass_da=float(info["mass"]),
            sites=tuple(str(s) for s in (info.get("residues") or ())),
            unimod_id=int(info.get("unimod_id", default_unimod)),
            short_name=short_name,
            aliases=aliases,
        )
        entries.append(entry)
        seen_ids.add(ptm_id)
    for extra in _EXTRA_ENTRIES:
        if extra["ptm_id"] not in seen_ids:
            entries.append(PtmEntry(**extra))
            seen_ids.add(extra["ptm_id"])
    scenarios: dict[str, PtmScenario] = {}
    for sid, sdata in (raw.get("scenarios") or {}).items():
        scenarios[sid] = PtmScenario(
            scenario_id=sid,
            description=str(sdata.get("description") or ""),
            variable_ptm_ids=tuple(str(x) for x in (sdata.get("variable_ptm_ids") or ())),
            num_shift_hybrid=int(sdata.get("num_shift_hybrid", 1)),
        )
    return PtmCatalog(entries=entries, scenarios=scenarios)


@lru_cache(maxsize=1)
def default_ptm_catalog() -> PtmCatalog:
    """Return the cached singleton PtmCatalog loaded from the canonical PTM dictionary."""
    return _load_catalog_from_path(_DICT_PATH)


def match_catalog(
    mass_da: float,
    *,
    tolerance_da: float = 0.02,
    catalog: PtmCatalog | None = None,
) -> CatalogMatchResult:
    """Match *mass_da* against *catalog* (or the default unified PTM catalog)."""
    cat = catalog if catalog is not None else default_ptm_catalog()
    return cat.match_catalog(mass_da, tolerance_da=tolerance_da)


def _normalize_observation(item: ShiftObservation | float, *, filter_artifacts: bool = True) -> ShiftObservation | None:
    if isinstance(item, ShiftObservation):
        mass_val = item.mass_da
        obs = item
    else:
        if isinstance(item, bool):
            return None
        mass_val = float(item)
        obs = ShiftObservation(mass_da=mass_val)
    if not math.isfinite(mass_val) or abs(mass_val) > _MAX_SHIFT_DA:
        return None
    if filter_artifacts and is_artifact_mass_shift(mass_val):
        return None
    return obs


def _finalize_cluster(
    bucket: list[ShiftObservation],
    catalog: PtmCatalog,
    match_tol_da: float,
) -> ShiftCluster:
    masses = [o.mass_da for o in bucket]
    center = round(sum(masses) / len(masses), 6)
    res_counts: Counter[str] = Counter()
    pos_counts: Counter[str] = Counter()
    prot_counts: Counter[str] = Counter()
    interval_set: set[tuple[str, int, int]] = set()
    for obs in bucket:
        for ch in obs.residue.upper():
            if ch in AMINO_ACIDS:
                res_counts[ch] += 1
        pos = obs.position if obs.position in PTM_POSITIONS else "any"
        pos_counts[pos] += 1
        if obs.protein:
            prot_counts[obs.protein] += 1
            if (
                obs.start_residue is not None
                and obs.end_residue is not None
                and 1 <= obs.start_residue <= obs.end_residue
            ):
                interval_set.add((obs.protein, obs.start_residue, obs.end_residue))
    ordered_res = tuple(r for r, _ in sorted(res_counts.items(), key=lambda kv: (-kv[1], kv[0])))
    ordered_pos = tuple(p for p, _ in sorted(pos_counts.items(), key=lambda kv: (-kv[1], kv[0])))
    ordered_prots = tuple(p for p, _ in sorted(prot_counts.items(), key=lambda kv: (-kv[1], kv[0])))
    matched = catalog.match_catalog(center, tolerance_da=match_tol_da)
    return ShiftCluster(
        center_mass_da=center,
        support=len(bucket),
        min_mass_da=round(min(masses), 6),
        max_mass_da=round(max(masses), 6),
        candidate_residues=ordered_res,
        positions=ordered_pos,
        catalog_matches=tuple(m.entry.ptm_id for m in matched.matches),
        ambiguous=matched.ambiguous,
        proteins=ordered_prots,
        intervals=tuple(sorted(interval_set)),
    )


def cluster_mass_shifts(
    observations: Iterable[ShiftObservation | float],
    *,
    tolerance_da: float = 0.05,
    min_support: int = 2,
    catalog: PtmCatalog | None = None,
    match_tol_da: float = 0.02,
    filter_artifacts: bool = True,
) -> tuple[ShiftCluster, ...]:
    """Deterministically cluster finite mass shifts within *tolerance_da* Da."""
    if not math.isfinite(tolerance_da) or tolerance_da < 0.0:
        raise ValueError(f"tolerance_da must be finite and >= 0, got {tolerance_da!r}")
    if min_support < 1:
        raise ValueError(f"min_support must be >= 1, got {min_support}")
    cleaned = [
        o for raw in observations
        if (o := _normalize_observation(raw, filter_artifacts=filter_artifacts)) is not None
    ]
    if not cleaned:
        return ()
    cleaned.sort(key=lambda o: o.mass_da)
    groups: list[list[ShiftObservation]] = [[cleaned[0]]]
    running_sum = cleaned[0].mass_da
    for obs in cleaned[1:]:
        cur = groups[-1]
        mean_mass = running_sum / len(cur)
        if abs(obs.mass_da - mean_mass) <= tolerance_da:
            cur.append(obs)
            running_sum += obs.mass_da
        else:
            groups.append([obs])
            running_sum = obs.mass_da
    cat = catalog if catalog is not None else default_ptm_catalog()
    clusters = [_finalize_cluster(g, cat, match_tol_da) for g in groups if len(g) >= min_support]
    clusters.sort(key=lambda c: (-c.support, c.center_mass_da))
    return tuple(clusters)


def _custom_shift_to_row(spec: CustomShiftSpec | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(spec, CustomShiftSpec):
        raw_name, raw_mass, residues, position, raw_unimod = (
            spec.name, spec.mass_da, spec.residues, spec.position, spec.unimod_id,
        )
    else:
        raw_name = spec.get("name") or ""
        raw_mass = spec["mass_da"] if "mass_da" in spec else spec["mass"]
        residues = str(spec.get("residues") or "")
        position = str(spec.get("position") or "any")
        raw_unimod = spec.get("unimod_id", -1)
    if not isinstance(raw_name, str) or any(ord(c) < 32 for c in raw_name):
        raise PTMFormatError(f"custom shift name contains forbidden control characters: {raw_name!r}")
    if isinstance(raw_mass, bool) or not isinstance(raw_mass, (int, float)):
        raise PTMFormatError(f"custom shift {raw_name!r} mass must be numeric, got {raw_mass!r}")
    if isinstance(raw_unimod, bool) or not isinstance(raw_unimod, int):
        raise PTMFormatError(f"custom shift {raw_name!r} unimod_id must be int, got {raw_unimod!r}")
    mass = float(raw_mass)
    if not math.isfinite(mass) or mass == 0.0:
        raise PTMFormatError(f"custom shift {raw_name!r} mass must be finite and non-zero, got {mass!r}")
    if position not in PTM_POSITIONS:
        raise PTMFormatError(f"custom shift {raw_name!r} invalid position {position!r}")
    clean_res = residues.strip()
    if clean_res == "*" and position == "any":
        raise PTMFormatError("wildcard '*' residues cannot be combined with Position=any")
    if not clean_res or (clean_res != "*" and any(c not in AMINO_ACIDS for c in clean_res)):
        raise PTMFormatError(f"custom shift {raw_name!r} has invalid residues {residues!r}")
    clean_name = raw_name.replace(",", " ").replace("#", " ").strip()
    if not clean_name:
        raise PTMFormatError("custom shift must have a non-empty name")
    return {
        "name": clean_name,
        "mass": round(mass, 6),
        "residues": clean_res,
        "position": position,
        "unimod_id": raw_unimod,
    }


def render_ptm_table(
    entries: Sequence[PtmEntry | str],
    *,
    custom_shifts: Sequence[CustomShiftSpec | Mapping[str, Any]] = (),
    catalog: PtmCatalog | None = None,
) -> str:
    """Render a validated five-field modification table reusing runtime.ptm_format."""
    cat = catalog if catalog is not None else default_ptm_catalog()
    rows: list[dict[str, Any]] = []
    for item in entries:
        if isinstance(item, PtmEntry):
            entry = item
        else:
            resolved = cat.get(item) or cat.get_by_name(item)
            if resolved is None:
                raise PTMFormatError(f"unknown PTM catalog entry: {item!r}")
            entry = resolved
        rows.extend(modifications_for_sites(entry.name, entry.mass_da, entry.sites, unimod_id=entry.unimod_id))
    for custom in custom_shifts:
        rows.append(_custom_shift_to_row(custom))
    if not rows:
        raise PTMFormatError("cannot render empty modification table")
    return format_modifications(rows)
