"""PTM dictionary loader, mass-shift lookup, and protocol suggester.

Two pure-data primitives backed by a single vendored JSON file
(``topdown_agent/skills/ptm/dictionary.json``):

- :func:`lookup_by_mass` — given an observed Δmass (Da), return ranked
  candidate PTM hypotheses within a ppm tolerance window.
- :func:`suggest_protocol` — given a scenario name, return the recommended
  top-down search-protocol bundle (``num_shift`` / ``fixed_mod`` /
  ``variable_ptm_*``) plus rationale and caveats.

The dictionary file is cached on (path, mtime_ns) like the knowledge-card
loader. Lookups are pure CPU; no I/O on the hot path after first load.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Lock

from .ptm_format import format_modifications, modifications_for_sites, parse_modifications

logger = logging.getLogger(__name__)

_DEFAULT_DICT_PATH = (
    Path(__file__).resolve().parent.parent / "skills" / "ptm" / "dictionary.json"
)

_cache: dict[Path, tuple[int, dict]] = {}
_cache_lock = Lock()


# ── Errors ────────────────────────────────────────────────────────────────────

class PTMLoaderError(Exception):
    """Base for PTM loader failures."""


class DictionaryBroken(PTMLoaderError):
    """Raised when the dictionary file is missing or unparseable."""


class UnknownScenarioError(PTMLoaderError):
    """Raised when ``suggest_protocol`` is called with an unknown scenario."""


class InvalidToleranceError(PTMLoaderError):
    """Raised when ``lookup_by_mass`` is called with a non-positive tolerance."""


# ── Public dataclasses (envelope-friendly) ────────────────────────────────────

@dataclass
class PTMHypothesis:
    """One candidate PTM matched to a query mass."""

    id: str
    name_en: str
    name_cn: str
    delta_mass: float
    ppm_offset: float                # signed ppm distance from query to candidate
    residue_match: bool              # True if query residue filter is in spec
    residue_specificity: list[str]
    n_term_only: bool
    ambiguity_with: list[str]
    ambiguity_note: str
    ms_role: str
    description_cn: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PTMProtocolRecommendation:
    """Recommended top-down PTM search protocol for one scenario."""

    scenario: str
    name_cn: str
    num_shift: int
    fixed_mod: str | None
    variable_ptm_num: int
    variable_ptm_ids: list[str]
    variable_ptm_file_content: str
    variable_modifications: list[dict]
    unrepresented_modifications: list[dict]
    rationale_cn: str
    caveats: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


# ── Dictionary loading ────────────────────────────────────────────────────────

def load_dictionary(*, path: Path | None = None) -> dict:
    """Return parsed dictionary as a dict, caching on file mtime."""
    p = path if path is not None else _DEFAULT_DICT_PATH
    try:
        st = p.stat()
    except FileNotFoundError as exc:
        raise DictionaryBroken(f"PTM dictionary not found at {p}") from exc
    except OSError as exc:
        raise DictionaryBroken(f"PTM dictionary stat failed: {exc}") from exc

    with _cache_lock:
        cached = _cache.get(p)
        if cached and cached[0] == st.st_mtime_ns:
            return cached[1]

    try:
        text = p.read_text(encoding="utf-8")
    except OSError as exc:
        raise DictionaryBroken(f"PTM dictionary read failed: {exc}") from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise DictionaryBroken(f"PTM dictionary JSON parse failed: {exc}") from exc
    if not isinstance(data, dict) or "ptms" not in data or "scenarios" not in data:
        raise DictionaryBroken("PTM dictionary missing 'ptms' or 'scenarios' key")

    with _cache_lock:
        _cache[p] = (st.st_mtime_ns, data)
    return data


def reset_cache_for_tests() -> None:
    with _cache_lock:
        _cache.clear()


# ── Mass-shift reverse lookup ─────────────────────────────────────────────────

def _matches_residue(spec: list[str], residue: str | None, n_term: bool) -> bool:
    """Return True if the candidate's residue spec can match the filter.

    - If ``residue`` is None and ``n_term`` is False → no filter (always matches).
    - If ``n_term`` is True → only candidates with ``N-term-any`` in spec or
      whose ``n_term_only`` flag is set are kept (handled by caller).
    - If ``residue`` is a single-letter code → the spec must contain that
      letter directly, OR contain ``N-term-any`` if the query is also N-term.
    """
    if residue is None and not n_term:
        return True
    if n_term and not residue:
        return any(s == "N-term-any" or s == "C-C" for s in spec) or any(
            len(s) == 1 for s in spec
        )
    # specific residue requested
    if residue in spec:
        return True
    # disulfide is "C-C" not "C"
    if residue == "C" and "C-C" in spec:
        return True
    return False


def lookup_by_mass(
    delta_mass: float,
    tolerance_ppm: float = 5.0,
    residue: str | None = None,
    n_term: bool = False,
    *,
    dictionary: dict | None = None,
) -> list[PTMHypothesis]:
    """Return candidate PTMs within ``tolerance_ppm`` of ``delta_mass``.

    Sorted by (1) absolute ppm distance ascending, (2) residue match
    preferred. Empty list means no candidate within the window.
    """
    if tolerance_ppm <= 0:
        raise InvalidToleranceError(
            f"tolerance_ppm must be positive, got {tolerance_ppm}"
        )

    data = dictionary if dictionary is not None else load_dictionary()
    out: list[PTMHypothesis] = []

    for entry in data.get("ptms", []):
        cand_mass = float(entry["delta_mass"])
        if cand_mass == 0:
            continue
        # ppm distance is computed against the candidate's absolute mass.
        ppm = (delta_mass - cand_mass) / abs(cand_mass) * 1e6
        if abs(ppm) > tolerance_ppm:
            continue

        spec = list(entry.get("residue_specificity") or [])
        if n_term and not (entry.get("n_term_only") or "N-term-any" in spec):
            continue
        residue_match = _matches_residue(spec, residue, n_term)
        if residue is not None and not residue_match:
            # caller specified a residue but candidate doesn't allow it
            continue

        out.append(
            PTMHypothesis(
                id=entry["id"],
                name_en=entry["name_en"],
                name_cn=entry["name_cn"],
                delta_mass=cand_mass,
                ppm_offset=round(ppm, 3),
                residue_match=residue_match,
                residue_specificity=spec,
                n_term_only=bool(entry.get("n_term_only")),
                ambiguity_with=list(entry.get("ambiguity_with") or []),
                ambiguity_note=str(entry.get("ambiguity_note") or ""),
                ms_role=str(entry.get("ms_role") or ""),
                description_cn=str(entry.get("description_cn") or ""),
            )
        )

    out.sort(key=lambda h: (abs(h.ppm_offset), not h.residue_match))
    return out


# ── Scenario → protocol recommendation ────────────────────────────────────────

def _compose_mod_file(variable_ptm_ids: list[str], ptms_by_id: dict) -> str:
    """Render the same versioned rows used by the experimentalist route."""
    modifications: list[dict] = []
    for pid in variable_ptm_ids:
        entry = ptms_by_id.get(pid)
        if entry is None:
            raise DictionaryBroken(f"Scenario references unknown PTM {pid!r}")
        sites = [site for site in entry.get("residue_specificity") or [] if site != "C-C"]
        modifications.extend(modifications_for_sites(
            entry["name_en"], entry["delta_mass"], sites,
            n_term_only=bool(entry.get("n_term_only")), unimod_id=int(entry.get("unimod_id", -1))))
    return format_modifications(modifications)


def suggest_protocol(
    scenario: str, *, dictionary: dict | None = None
) -> PTMProtocolRecommendation:
    """Return the recommended PTM search protocol for ``scenario``."""
    data = dictionary if dictionary is not None else load_dictionary()
    scenarios = data.get("scenarios", {})
    if scenario not in scenarios:
        allowed = sorted(scenarios.keys())
        raise UnknownScenarioError(
            f"unknown scenario {scenario!r}; allowed: {allowed}"
        )

    spec = scenarios[scenario]
    ptms_by_id = {p["id"]: p for p in data.get("ptms", [])}

    variable_ptm_ids = list(spec.get("variable_ptm_ids") or [])
    mod_file = _compose_mod_file(variable_ptm_ids, ptms_by_id)
    unrepresented = [{"id": pid, "reason": "成对残基修饰不能表示为独立位点修饰表，未纳入可变修饰枚举"}
                     for pid in variable_ptm_ids
                     if "C-C" in (ptms_by_id[pid].get("residue_specificity") or [])]

    return PTMProtocolRecommendation(
        scenario=scenario,
        name_cn=str(spec.get("name_cn") or scenario),
        num_shift=int(spec["num_shift"]),
        fixed_mod=spec.get("fixed_mod"),
        variable_ptm_num=int(spec.get("variable_ptm_num") or 0),
        variable_ptm_ids=variable_ptm_ids,
        variable_ptm_file_content=mod_file,
        variable_modifications=parse_modifications(mod_file) if mod_file else [],
        unrepresented_modifications=unrepresented,
        rationale_cn=str(spec.get("rationale_cn") or ""),
        caveats=[*list(spec.get("caveats") or []), *(item["reason"] for item in unrepresented)],
    )


__all__ = [
    "DictionaryBroken",
    "InvalidToleranceError",
    "PTMHypothesis",
    "PTMLoaderError",
    "PTMProtocolRecommendation",
    "UnknownScenarioError",
    "load_dictionary",
    "lookup_by_mass",
    "reset_cache_for_tests",
    "suggest_protocol",
]
