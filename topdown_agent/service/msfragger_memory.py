"""Memory plan for an MSFragger closed search: heap ceiling, database split, preflight text.

Why this exists: the templates hard-code ``ram_gb`` (32/48/64/96) while the
runner's memory watchdog ends a job at ``rss_percent`` (80 %) of the machine. On a 48 GiB machine the cap is 38.37 GiB,
so ``-Xmx48G``/``-Xmx96G`` lets the JVM grow past it and the watchdog kills the
run mid-search; and a database whose modified-peptide index cannot fit in any
heap below the cap fails the same way (or MSFragger exits 1 with its own
"Not enough memory allocated"). Three pure pieces fix that:

* ``heap_ceiling_gb``   -Xmx never goes above what the job may use, minus JVM
                        off-heap room;
* ``estimate_index``    peptide / modified-peptide counts from a sampled digest
                        of the rendered ``fragger.params`` (the same file the
                        tool reads, so the estimate follows what will really run);
* ``plan_memory``       heap, number of database slices (FragPipe's "split
                        database", ``msfragger_pep_split.py``) or a written
                        refusal that says how much memory is needed.

Every estimator failure means "no estimate, no gate": sizing must never be what
stops a search that would have run.
"""
from __future__ import annotations

import logging
import math
import re
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any


log = logging.getLogger(__name__)

GIB = 1024**3

#: Room the JVM needs outside -Xmx (metaspace, thread stacks, direct buffers,
#: GC structures, the python wrapper of a split run): the larger of this much
#: and OVERHEAD_FRACTION of the budget.
OVERHEAD_MIN_GIB = 3.0
OVERHEAD_FRACTION = 0.10

#: Heap MSFragger needs per modified peptide of one database part (the
#: fragment index itself is sliced internally to whatever heap is left).
#: Calibrated on Linux, see evidence/CALIBRATION.txt.
HEAP_BYTES_PER_MODIFIED_PEPTIDE = 40.0
#: ... and per unmodified peptide (peptide strings and mass table).
HEAP_BYTES_PER_PEPTIDE = 60.0
#: Fixed cost: JVM, spectra, scoring tables.
HEAP_BASE_GIB = 2.0
#: The estimate comes from a sample; ask for this much more than it says.
ESTIMATE_SAFETY = 1.25

#: FragPipe's own ceiling for "Split database" is 99; past this a database is a
#: different problem.
MAX_SLICES = 64

DEFAULT_RSS_PERCENT = 80.0

_MONO = {
    "G": 57.02146, "A": 71.03711, "S": 87.03203, "P": 97.05276, "V": 99.06841,
    "T": 101.04768, "C": 103.00919, "L": 113.08406, "I": 113.08406, "N": 114.04293,
    "D": 115.02694, "Q": 128.05858, "K": 128.09496, "E": 129.04259, "M": 131.04049,
    "H": 137.05891, "F": 147.06841, "R": 156.10111, "Y": 163.06333, "W": 186.07931,
}
_WATER = 18.010565


def job_budget_bytes(tool: str = "msfragger-closed", *, total_mem_bytes: int | None = None) -> int:
    """What the runner will let one job of ``tool`` use before the watchdog ends it.

    Computed by the runner's own ``limits.resolve_limits`` from the same
    tool_service.toml tables (``[process.limits]`` then ``[tools.<tool>.limits]``:
    ``rss_percent`` of usable memory, or the absolute ``rss_bytes_abs``, whichever
    is lower), so heap sizing and the watchdog cannot disagree. Unlimited = all
    of the memory.
    """
    from topdown_agent.service import limits as _limits

    total = int(total_mem_bytes) if total_mem_bytes else int(_limits.safe_usable_mem_bytes())
    default: dict[str, Any] = {"rss_percent": DEFAULT_RSS_PERCENT}
    per_tool: dict[str, dict[str, Any]] = {}
    path = _limits.discover_config_path()
    if path is not None:
        with suppress(OSError, ValueError):
            import tomllib

            data = tomllib.loads(path.read_text(encoding="utf-8"))
            proc = data.get("process") if isinstance(data.get("process"), dict) else {}
            if isinstance(proc.get("limits"), dict):
                default = dict(proc["limits"])
            tools = data.get("tools") if isinstance(data.get("tools"), dict) else {}
            section = tools.get(tool) if isinstance(tools.get(tool), dict) else {}
            if isinstance(section.get("limits"), dict):
                per_tool[tool] = dict(section["limits"])
    try:
        rss = _limits.resolve_limits(tool, default, per_tool, total_mem_bytes=total).rss_bytes
    except (TypeError, ValueError):
        rss = None
    # None / 0 spell "no memory limit" to the watchdog (proc: `if limits.rss_bytes`)
    return int(rss) if rss else total


def heap_ceiling_gb(budget_bytes: int) -> int:
    """Largest -Xmx (GB) that still leaves the JVM its off-heap room under the budget."""
    budget_gib = budget_bytes / GIB
    overhead = max(OVERHEAD_MIN_GIB, OVERHEAD_FRACTION * budget_gib)
    return max(1, int(math.floor(budget_gib - overhead)))


# ----------------------------------------------------------------------------
# fragger.params -> digest/mod settings
# ----------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class DigestSettings:
    database: str
    cut: str
    nocut: str
    sense: str          # "C" or "N"
    termini: int
    missed: int
    min_len: int
    max_len: int
    min_mass: float
    max_mass: float
    clip_n_met: bool
    max_var_mods: int
    max_combinations: int
    #: (residues, max per peptide); residues like "KM", "[^" protein N-term,
    #: "n^" peptide N-term, "c^" peptide C-term, "]^" protein C-term.
    var_mods: tuple[tuple[str, int], ...]


def _kv(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if "=" in line:
            key, _, value = line.partition("=")
            out[key.strip()] = value.strip()
    return out


def parse_params(text: str) -> DigestSettings | None:
    """Digest settings out of rendered fragger.params text; None if it is not usable."""
    kv = _kv(text)
    try:
        mass_range = [float(x) for x in kv.get("digest_mass_range", "500.0 5000.0").split()[:2]]
        mods: list[tuple[str, int]] = []
        for key in sorted(k for k in kv if re.fullmatch(r"variable_mod_\d+", k)):
            parts = kv[key].split()
            if len(parts) >= 3 and abs(float(parts[0])) > 0:
                mods.append((parts[1], int(parts[2])))
        return DigestSettings(
            database=kv["database_name"],
            cut=kv.get("search_enzyme_cut_1", "KR"),
            nocut=kv.get("search_enzyme_nocut_1", ""),
            sense=(kv.get("search_enzyme_sense_1") or "C").upper(),
            termini=int(kv.get("num_enzyme_termini", 2)),
            missed=int(kv.get("allowed_missed_cleavage_1", 2)),
            min_len=int(kv.get("digest_min_length", 7)),
            max_len=int(kv.get("digest_max_length", 50)),
            min_mass=mass_range[0],
            max_mass=mass_range[1],
            clip_n_met=kv.get("clip_nTerm_M", "1") == "1",
            max_var_mods=int(kv.get("max_variable_mods_per_peptide", 3)),
            max_combinations=int(kv.get("max_variable_mods_combinations", 5000)),
            var_mods=tuple(mods),
        )
    except (KeyError, ValueError, IndexError, TypeError):
        return None


# ----------------------------------------------------------------------------
# sampled digest
# ----------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class IndexEstimate:
    peptides: int
    modified_peptides: int
    sampled_peptides: int

    @property
    def multiplier(self) -> float:
        return self.modified_peptides / self.peptides if self.peptides else 1.0


#: Candidate peptides examined per estimate. Enough for a stable mean of the
#: modification multiplier, small enough to run in about a second.
SAMPLE_CANDIDATES = 40_000


def _iter_fasta(path: Path):
    header = None
    chunks: list[str] = []
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(chunks)
                header, chunks = line[1:].strip(), []
            else:
                chunks.append(line.strip().upper())
    if header is not None:
        yield header, "".join(chunks)


def _mod_spec(res: str) -> tuple[str, frozenset[str]]:
    """MSFragger residue spec -> (terminus kind, residues). Kind is "" for a plain
    residue list, "n"/"c" for a peptide terminus, "["/"]" for a protein terminus;
    "^" (any residue) is the empty set."""
    if res and res[0] in "nc[]":
        return res[0], frozenset(res[1:]) - {"^"}
    return "", frozenset(res)


def _poly_count(groups: tuple[tuple[int, tuple[int, ...]], ...], total_cap: int) -> int:
    """Modification patterns of one peptide.

    ``groups`` is ``(sites, caps)`` per set of mods that compete for the same
    residues (MSFragger lets a residue carry one variable mod unless told
    otherwise): within a group each mod takes up to its cap of the sites left;
    groups are independent; at most ``total_cap`` placements in all.
    """
    poly = [1] + [0] * total_cap
    for sites, caps in groups:
        if sites <= 0:
            continue
        gp = [1] + [0] * total_cap           # ways by placements used inside the group
        for cap in caps:
            nxt = [0] * (total_cap + 1)
            for used, ways in enumerate(gp):
                if not ways:
                    continue
                for k in range(0, min(cap, sites - used, total_cap - used) + 1):
                    nxt[used + k] += ways * math.comb(sites - used, k)
            gp = nxt
        out = [0] * (total_cap + 1)
        for i, a in enumerate(poly):
            if a:
                for j, b in enumerate(gp):
                    if b and i + j <= total_cap:
                        out[i + j] += a * b
        poly = out
    return sum(poly)


def _enzyme_sites(seq: str, cut: str, nocut: str, sense: str) -> list[int]:
    """Peptide boundaries (cut after index i-1 for C-sense) incl. 0 and len(seq)."""
    sites = [0]
    n = len(seq)
    cutset, nocutset = set(cut), set(nocut)
    for i, aa in enumerate(seq):
        if aa not in cutset:
            continue
        if sense == "N":
            pos = i
            blocker = seq[i - 1] if i > 0 else ""
        else:
            pos = i + 1
            blocker = seq[i + 1] if i + 1 < n else ""
        if blocker and blocker in nocutset:
            continue
        if 0 < pos < n:
            sites.append(pos)
    sites.append(n)
    return sorted(set(sites))


def _candidates(seq: str, s: DigestSettings):
    """(start, end) of every candidate peptide of ``seq`` under the enzyme settings."""
    n = len(seq)
    lo, hi = s.min_len, s.max_len
    if s.termini == 0 or not s.cut or s.cut == "@":
        for start in range(n):
            for end in range(start + lo, min(n, start + hi) + 1):
                yield start, end
        return
    sites = _enzyme_sites(seq, s.cut, s.nocut, s.sense)
    site_set = set(sites)
    if s.termini >= 2:
        for a, start in enumerate(sites[:-1]):
            for end in sites[a + 1: a + 2 + s.missed]:
                if lo <= end - start <= hi:
                    yield start, end
        return
    # semi-specific: one end on a site, the other anywhere. A peptide whose two
    # ends are both on sites is reached from both loops (and from several missed-
    # cleavage windows), so each interval is yielded once.
    seen: set[tuple[int, int]] = set()
    for a, start in enumerate(sites[:-1]):
        for end in sites[a + 1: a + 2 + s.missed]:
            for e2 in range(start + lo, min(end, start + hi) + 1):
                if (start, e2) not in seen:
                    seen.add((start, e2))
                    yield start, e2
    for b, end in enumerate(sites[1:], start=1):
        for start in sites[max(0, b - 1 - s.missed): b]:
            for s2 in range(max(start, end - hi), end - lo + 1):
                if (s2, end) not in seen:
                    seen.add((s2, end))
                    yield s2, end


def estimate_index(s: DigestSettings, fasta: Path) -> IndexEstimate | None:
    """Peptide and modified-peptide counts of ``fasta`` under ``s``, from a sampled digest."""
    try:
        total_res = 0
        count = 0
        with open(fasta, "rb") as handle:
            for line in handle:
                if line.startswith(b">"):
                    count += 1
                else:
                    total_res += len(line.strip())
        if total_res == 0 or count == 0:
            return None
        # candidates per residue under these settings, to size the sample
        if s.termini == 0 or not s.cut or s.cut == "@":
            rate = float(s.max_len - s.min_len + 1)
        elif s.termini == 1:
            rate = 0.2 * (s.missed + 1) * (s.max_len - s.min_len + 1) * 0.5
        else:
            rate = 0.12 * (s.missed + 1)
        sample_res = max(3_000, int(SAMPLE_CANDIDATES / max(rate, 0.01)))
        stride = max(1, total_res // sample_res)

        by_residues: dict[str, list[int]] = {}
        for res, cap in s.var_mods:
            by_residues.setdefault(res, []).append(cap)
        group_specs = [_mod_spec(r) for r in by_residues]
        group_caps = [tuple(c) for c in by_residues.values()]
        letters = sorted(set().union(*(l for k, l in group_specs if k == ""))) if group_specs else []
        memo: dict[tuple[int, ...], int] = {}

        seen_res = 0
        cand_total = 0
        passed = 0
        mod_sum = 0
        mod_n = 0
        for idx, (_, seq) in enumerate(_iter_fasta(fasta)):
            if idx % stride:
                continue
            seen_res += len(seq)
            if not seq:
                continue
            prefix_mass = [0.0]
            for aa in seq:
                prefix_mass.append(prefix_mass[-1] + _MONO.get(aa, 111.1))
            prefix_cnt = {L: [0] for L in letters}
            for aa in seq:
                for L, arr in prefix_cnt.items():
                    arr.append(arr[-1] + (aa == L))
            for start, end in _candidates(seq, s):
                cand_total += 1
                mass = prefix_mass[end] - prefix_mass[start] + _WATER
                if not (s.min_mass <= mass <= s.max_mass):
                    continue
                passed += 1
                if not s.var_mods:
                    continue
                sites = []
                for kind, letters_ in group_specs:
                    if kind == "":
                        k = sum(prefix_cnt[L][end] - prefix_cnt[L][start] for L in letters_)
                    elif kind in "n[":
                        at_end = start == 0 if kind == "[" else True
                        k = int(at_end and (not letters_ or seq[start] in letters_))
                    else:                               # "c" peptide C-term, "]" protein C-term
                        at_end = end == len(seq) if kind == "]" else True
                        k = int(at_end and (not letters_ or seq[end - 1] in letters_))
                    sites.append(k)
                key = tuple(sites)
                val = memo.get(key)
                if val is None:
                    val = min(_poly_count(tuple(zip(key, group_caps)), s.max_var_mods),
                              s.max_combinations)
                    memo[key] = val
                mod_sum += val
                mod_n += 1
        if seen_res == 0 or passed == 0:
            return None
        scale = total_res / seen_res
        peptides = int(passed * scale)
        mean_mod = (mod_sum / mod_n) if mod_n else 1.0
        return IndexEstimate(peptides=peptides, modified_peptides=int(peptides * mean_mod),
                             sampled_peptides=passed)
    except Exception:       # noqa: BLE001 - an estimate may never stop a search
        log.info("msfragger memory estimate unavailable for %s", fasta, exc_info=True)
        return None


# ----------------------------------------------------------------------------
# the plan
# ----------------------------------------------------------------------------

def heap_needed_gb(peptides: int, modified_peptides: int) -> float:
    """Heap for one database part holding this many (modified) peptides."""
    raw = (modified_peptides * HEAP_BYTES_PER_MODIFIED_PEPTIDE
           + peptides * HEAP_BYTES_PER_PEPTIDE) / GIB
    return HEAP_BASE_GIB + raw * ESTIMATE_SAFETY


@dataclass(frozen=True, slots=True)
class MemoryPlan:
    heap_gb: int
    slices: int                  # 1 = no split
    feasible: bool
    needed_gb: float | None      # one-part need at slices=1, None = no estimate
    ceiling_gb: int
    message: str                 # non-empty when something changed or was refused
    #: least heap the planned search can run with (one part's need at the planned split,
    #: before the estimate's own safety margin); None = no estimate
    min_gb: int | None = None


def plan_memory(*, requested_gb: int | None, floor_gb: int, budget_bytes: int,
                estimate: IndexEstimate | None, split_available: bool, split_missing: str = "",
                requested_slices: int = 1) -> MemoryPlan:
    """Decide -Xmx and the number of database slices.

    * ``requested_gb`` (what the template/agent asked for) is honoured up to the
      ceiling; above it, it is lowered to the ceiling (a heap the job may not
      use only makes the JVM grow into the watchdog).
    * With an estimate the heap is raised to what one part needs (never past the
      ceiling) - a template's number is a floor, not a promise; if the need exceeds the ceiling the database is cut into the
      smallest number of equal parts that fit; if no number up to MAX_SLICES
      fits, or splitting is not available here, the plan is infeasible and says
      how much memory the search needs.
    """
    ceiling = heap_ceiling_gb(budget_bytes)
    ask = int(requested_gb) if requested_gb else None
    heap = ask if ask else floor_gb
    notes: list[str] = []
    if heap > ceiling:
        notes.append(f"heap lowered from {heap} GB to {ceiling} GB (this machine lets a "
                     f"search use {budget_bytes / GIB:.1f} GiB in all)")
        heap = ceiling

    slices = max(1, int(requested_slices))
    need = None
    feasible = True
    if estimate is not None:
        need = heap_needed_gb(estimate.peptides, estimate.modified_peptides)
        if slices == 1:
            if need <= ceiling:
                if need > heap:
                    heap = min(ceiling, int(math.ceil(need)))
            else:
                parts = next((n for n in range(2, MAX_SLICES + 1)
                              if heap_needed_gb(estimate.peptides // n,
                                                estimate.modified_peptides // n) <= ceiling), None)
                if parts is None:
                    feasible = False
                    notes = [
                        f"needs about {need / ESTIMATE_SAFETY:.0f} GB of heap against at most "
                        f"{ceiling} GB here; even {MAX_SLICES} database parts do not fit - use a "
                        "machine with more memory, a shorter peptide length range, or fewer "
                        "variable modifications"]
                elif not split_available:
                    if need / ESTIMATE_SAFETY > ceiling:
                        feasible = False
                        notes = [
                            f"needs about {need / ESTIMATE_SAFETY:.0f} GB of heap against at most "
                            f"{ceiling} GB here; cut the database into {parts} parts (FragPipe "
                            f"'Split database' = {parts}), which needs "
                            f"{split_missing or 'python with numpy and pandas and msfragger_pep_split.py'}"
                            ", not available here"]
                    else:   # within the estimate's own margin of fitting: try, with all the heap there is
                        heap = ceiling
                        notes.append(f"may need up to {need:.0f} GB of heap against {ceiling} GB "
                                     "here and a database split is not available; running with "
                                     f"{ceiling} GB")
                else:
                    slices = parts
                    heap = ceiling
                    notes.append("mass calibration is switched off for split searches (the splitter would calibrate "
                                 "on the whole database, which needs the unsplit heap); some identifications "
                                 "may be lost")
                    notes.append(f"database split into {slices} parts: one part needs about "
                                 f"{heap_needed_gb(estimate.peptides // slices, estimate.modified_peptides // slices):.0f} "
                                 f"GB of heap, the whole database {need:.0f} GB, at most {ceiling} GB here")
    min_gb = None
    if estimate is not None and need is not None:
        per = (heap_needed_gb(estimate.peptides // slices, estimate.modified_peptides // slices)
               if slices > 1 else need)
        min_gb = max(1, int(math.ceil(per / ESTIMATE_SAFETY)))
    return MemoryPlan(heap_gb=heap, slices=slices, feasible=feasible, needed_gb=need,
                      ceiling_gb=ceiling, message="; ".join(notes), min_gb=min_gb)
