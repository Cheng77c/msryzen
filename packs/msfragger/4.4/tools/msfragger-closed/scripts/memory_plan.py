"""Standalone peptide-index memory estimator and leased-heap split planner for MSFragger."""
from __future__ import annotations

import math
import os
import re
import stat
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

GIB = 1024**3
HEAP_BYTES_PER_MODIFIED_PEPTIDE = 40.0
HEAP_BYTES_PER_PEPTIDE = 60.0
HEAP_BASE_GIB = 2.0
ESTIMATE_SAFETY = 1.25
MAX_SLICES = 64
SAMPLE_CANDIDATES = 40_000

_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_BINARY = getattr(os, "O_BINARY", 0)

_MONO = {
    "G": 57.02146, "A": 71.03711, "S": 87.03203, "P": 97.05276, "V": 99.06841,
    "T": 101.04768, "C": 103.00919, "L": 113.08406, "I": 113.08406, "N": 114.04293,
    "D": 115.02694, "Q": 128.05858, "K": 128.09496, "E": 129.04259, "M": 131.04049,
    "H": 137.05891, "F": 147.06841, "R": 156.10111, "Y": 163.06333, "W": 186.07931,
}
_WATER = 18.010565


@dataclass(frozen=True, slots=True)
class DigestSettings:
    """Digest and variable-modification settings parsed from rendered fragger.params."""

    database: str
    cut: str
    nocut: str
    sense: str
    termini: int
    missed: int
    min_len: int
    max_len: int
    min_mass: float
    max_mass: float
    max_var_mods: int
    max_combinations: int
    var_mods: tuple[tuple[str, int], ...]


@dataclass(frozen=True, slots=True)
class IndexEstimate:
    """Sampled peptide and modified-peptide counts for one FASTA database."""

    peptides: int
    modified_peptides: int
    sampled_peptides: int


@dataclass(frozen=True, slots=True)
class MemoryPlan:
    """Heap and database-split decision bounded by the host-leased heap."""

    heap_gb: int
    slices: int
    feasible: bool
    message: str


def _open_regular(path: Path, mode: str, *, encoding: str | None = None, errors: str | None = None):
    """Open a regular file without following leaf symlinks or blocking on FIFOs."""
    flags = os.O_RDONLY | _O_NOFOLLOW | _O_NONBLOCK | _O_BINARY
    fd = os.open(os.fspath(path), flags)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(f"{path.name} is not a regular file")
    except BaseException:
        os.close(fd)
        raise
    if "b" in mode:
        return os.fdopen(fd, mode)
    return os.fdopen(fd, mode, encoding=encoding, errors=errors)


def _kv(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        clean = line.split("#", 1)[0].strip()
        if "=" in clean:
            key, _, value = clean.partition("=")
            out[key.strip()] = value.strip()
    return out


def parse_params(text: str) -> DigestSettings | None:
    """Extract digest settings from rendered ``fragger.params`` text, or None if unusable."""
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
            max_var_mods=int(kv.get("max_variable_mods_per_peptide", 3)),
            max_combinations=int(kv.get("max_variable_mods_combinations", 5000)),
            var_mods=tuple(mods),
        )
    except (KeyError, ValueError, IndexError, TypeError):
        return None


def _iter_fasta(path: Path) -> Iterator[tuple[str, str]]:
    header: str | None = None
    chunks: list[str] = []
    with _open_regular(path, "r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.startswith(">"):
                chunks.append(line.strip().upper())
                continue
            if header is not None:
                yield header, "".join(chunks)
            header, chunks = line[1:].strip(), []
    if header is not None:
        yield header, "".join(chunks)


def _fasta_stats(path: Path) -> tuple[int, int]:
    total_res = 0
    count = 0
    with _open_regular(path, "rb") as handle:
        for line in handle:
            if line.startswith(b">"):
                count += 1
            else:
                total_res += len(line.strip())
    return total_res, count


def _mod_spec(res: str) -> tuple[str, frozenset[str]]:
    if res and res[0] in "nc[]":
        return res[0], frozenset(res[1:]) - {"^"}
    return "", frozenset(res)


def _group_poly(sites: int, caps: tuple[int, ...], total_cap: int) -> list[int]:
    gp = [1] + [0] * total_cap
    for cap in caps:
        nxt = [0] * (total_cap + 1)
        for used, ways in enumerate(gp):
            if not ways:
                continue
            limit = min(cap, sites - used, total_cap - used)
            for k in range(limit + 1):
                nxt[used + k] += ways * math.comb(sites - used, k)
        gp = nxt
    return gp


def _convolve(poly: list[int], gp: list[int], total_cap: int) -> list[int]:
    out = [0] * (total_cap + 1)
    for i, a in enumerate(poly):
        if not a:
            continue
        for j, b in enumerate(gp):
            if b and i + j <= total_cap:
                out[i + j] += a * b
    return out


def _poly_count(groups: tuple[tuple[int, tuple[int, ...]], ...], total_cap: int) -> int:
    poly = [1] + [0] * total_cap
    for sites, caps in groups:
        if sites <= 0:
            continue
        poly = _convolve(poly, _group_poly(sites, caps, total_cap), total_cap)
    return sum(poly)


def _enzyme_sites(seq: str, cut: str, nocut: str, sense: str) -> list[int]:
    sites = [0]
    n = len(seq)
    cutset, nocutset = set(cut), set(nocut)
    for i, aa in enumerate(seq):
        if aa not in cutset:
            continue
        pos = i if sense == "N" else i + 1
        blocker = (seq[i - 1] if i > 0 else "") if sense == "N" else (seq[i + 1] if i + 1 < n else "")
        if blocker and blocker in nocutset:
            continue
        if 0 < pos < n:
            sites.append(pos)
    sites.append(n)
    return sorted(set(sites))


def _emit_unique(pairs: Iterator[tuple[int, int]], seen: set[tuple[int, int]]) -> Iterator[tuple[int, int]]:
    for pair in pairs:
        if pair not in seen:
            seen.add(pair)
            yield pair


def _semi_candidates(sites: list[int], s: DigestSettings) -> Iterator[tuple[int, int]]:
    seen: set[tuple[int, int]] = set()
    lo, hi = s.min_len, s.max_len
    for a, start in enumerate(sites[:-1]):
        for end in sites[a + 1 : a + 2 + s.missed]:
            yield from _emit_unique(((start, e2) for e2 in range(start + lo, min(end, start + hi) + 1)), seen)
    for b, end in enumerate(sites[1:], start=1):
        for start in sites[max(0, b - 1 - s.missed) : b]:
            yield from _emit_unique(((s2, end) for s2 in range(max(start, end - hi), end - lo + 1)), seen)


def _full_candidates(sites: list[int], missed: int, lo: int, hi: int) -> Iterator[tuple[int, int]]:
    for a, start in enumerate(sites[:-1]):
        for end in sites[a + 1 : a + 2 + missed]:
            if lo <= end - start <= hi:
                yield start, end


def _candidates(seq: str, s: DigestSettings) -> Iterator[tuple[int, int]]:
    n, lo, hi = len(seq), s.min_len, s.max_len
    if s.termini == 0 or not s.cut or s.cut == "@":
        for start in range(n):
            for end in range(start + lo, min(n, start + hi) + 1):
                yield start, end
        return
    sites = _enzyme_sites(seq, s.cut, s.nocut, s.sense)
    if s.termini >= 2:
        yield from _full_candidates(sites, s.missed, lo, hi)
        return
    yield from _semi_candidates(sites, s)


def _site_counts(
    seq: str,
    start: int,
    end: int,
    group_specs: list[tuple[str, frozenset[str]]],
    prefix_cnt: dict[str, list[int]],
) -> tuple[int, ...]:
    sites: list[int] = []
    for kind, letters_ in group_specs:
        if kind == "":
            k = sum(prefix_cnt[letter][end] - prefix_cnt[letter][start] for letter in letters_)
        elif kind in "n[":
            at_end = start == 0 if kind == "[" else True
            k = int(at_end and (not letters_ or seq[start] in letters_))
        else:
            at_end = end == len(seq) if kind == "]" else True
            k = int(at_end and (not letters_ or seq[end - 1] in letters_))
        sites.append(k)
    return tuple(sites)


def _sample_sequence(
    seq: str,
    s: DigestSettings,
    mod_ctx: tuple[list[tuple[str, frozenset[str]]], list[tuple[int, ...]], list[str], dict[tuple[int, ...], int]],
) -> tuple[int, int, int]:
    group_specs, group_caps, letters, memo = mod_ctx
    prefix_mass = [0.0]
    for aa in seq:
        prefix_mass.append(prefix_mass[-1] + _MONO.get(aa, 111.1))
    prefix_cnt = {letter: [0] for letter in letters}
    for aa in seq:
        for letter, arr in prefix_cnt.items():
            arr.append(arr[-1] + (aa == letter))
    passed = mod_sum = mod_n = 0
    for start, end in _candidates(seq, s):
        mass = prefix_mass[end] - prefix_mass[start] + _WATER
        if not (s.min_mass <= mass <= s.max_mass):
            continue
        passed += 1
        if not s.var_mods:
            continue
        key = _site_counts(seq, start, end, group_specs, prefix_cnt)
        val = memo.get(key)
        if val is None:
            val = min(_poly_count(tuple(zip(key, group_caps, strict=True)), s.max_var_mods), s.max_combinations)
            memo[key] = val
        mod_sum += val
        mod_n += 1
    return passed, mod_sum, mod_n


def _sample_stride(s: DigestSettings, total_res: int) -> int:
    if s.termini == 0 or not s.cut or s.cut == "@":
        rate = float(s.max_len - s.min_len + 1)
    elif s.termini == 1:
        rate = 0.2 * (s.missed + 1) * (s.max_len - s.min_len + 1) * 0.5
    else:
        rate = 0.12 * (s.missed + 1)
    sample_res = max(3_000, int(SAMPLE_CANDIDATES / max(rate, 0.01)))
    return max(1, total_res // sample_res)


def estimate_index(s: DigestSettings, fasta: Path) -> IndexEstimate | None:
    """Estimate peptide and modified-peptide counts of ``fasta`` under ``s`` via sampled digest."""
    try:
        total_res, count = _fasta_stats(fasta)
        if total_res == 0 or count == 0:
            return None
        stride = _sample_stride(s, total_res)
        by_residues: dict[str, list[int]] = {}
        for res, cap in s.var_mods:
            by_residues.setdefault(res, []).append(cap)
        group_specs = [_mod_spec(r) for r in by_residues]
        group_caps = [tuple(c) for c in by_residues.values()]
        letters = sorted(set().union(*(ls for k, ls in group_specs if k == ""))) if group_specs else []
        mod_ctx = (group_specs, group_caps, letters, {})
        seen_res = passed = mod_sum = mod_n = 0
        for idx, (_, seq) in enumerate(_iter_fasta(fasta)):
            if idx % stride or not seq:
                continue
            seen_res += len(seq)
            p_n, m_sum, m_n = _sample_sequence(seq, s, mod_ctx)
            passed += p_n
            mod_sum += m_sum
            mod_n += m_n
        if seen_res == 0 or passed == 0:
            return None
        peptides = int(passed * (total_res / seen_res))
        mean_mod = (mod_sum / mod_n) if mod_n else 1.0
        return IndexEstimate(peptides=peptides, modified_peptides=int(peptides * mean_mod), sampled_peptides=passed)
    except Exception:  # noqa: BLE001  reason: sizing failure must never stop a search
        return None


def heap_needed_gb(peptides: int, modified_peptides: int) -> float:
    """Estimated heap (GiB) needed for one database part holding these peptide counts."""
    weighted = modified_peptides * HEAP_BYTES_PER_MODIFIED_PEPTIDE + peptides * HEAP_BYTES_PER_PEPTIDE
    return HEAP_BASE_GIB + (weighted / GIB) * ESTIMATE_SAFETY


def _plan_split_or_refuse(
    ceiling: int,
    need: float,
    estimate: IndexEstimate,
    *,
    split_available: bool,
    split_missing: str,
) -> MemoryPlan:
    parts = next(
        (
            n for n in range(2, MAX_SLICES + 1)
            if heap_needed_gb(estimate.peptides // n, estimate.modified_peptides // n) <= ceiling
        ),
        None,
    )
    if parts is None:
        return MemoryPlan(
            heap_gb=ceiling, slices=1, feasible=False,
            message=(
                f"needs about {need / ESTIMATE_SAFETY:.0f} GB of heap against at most "
                f"{ceiling} GB here; even {MAX_SLICES} database parts do not fit - use a "
                "machine with more memory, a shorter peptide length range, or fewer "
                "variable modifications"
            ),
        )
    if not split_available:
        if need / ESTIMATE_SAFETY > ceiling:
            missing_note = split_missing or "python with numpy and pandas and msfragger_pep_split.py"
            return MemoryPlan(
                heap_gb=ceiling, slices=1, feasible=False,
                message=(
                    f"needs about {need / ESTIMATE_SAFETY:.0f} GB of heap against at most "
                    f"{ceiling} GB here; cut the database into {parts} parts (FragPipe "
                    f"'Split database' = {parts}), which needs {missing_note}, not available here"
                ),
            )
        return MemoryPlan(
            heap_gb=ceiling, slices=1, feasible=True,
            message=(
                f"may need up to {need:.0f} GB of heap against {ceiling} GB "
                f"here and a database split is not available; running with {ceiling} GB"
            ),
        )
    per_part = heap_needed_gb(estimate.peptides // parts, estimate.modified_peptides // parts)
    return MemoryPlan(
        heap_gb=ceiling, slices=parts, feasible=True,
        message=(
            "mass calibration is switched off for split searches (the splitter would calibrate "
            "on the whole database, which needs the unsplit heap); some identifications "
            f"may be lost; database split into {parts} parts: one part needs about "
            f"{per_part:.0f} GB of heap, the whole database {need:.0f} GB, at most {ceiling} GB here"
        ),
    )


def plan_from_elastic_heap(
    base_gb: int,
    max_gb: int,
    estimate: IndexEstimate | None,
    *,
    split_available: bool,
    split_missing: str = "",
) -> MemoryPlan:
    """Plan heap expansion and database splitting within the host-granted ``[base_gb, max_gb]`` lease."""
    ceiling = max(1, int(max_gb))
    base = max(1, min(int(base_gb), ceiling))
    if estimate is None:
        return MemoryPlan(heap_gb=base, slices=1, feasible=True, message="")
    need = heap_needed_gb(estimate.peptides, estimate.modified_peptides)
    if need <= base:
        return MemoryPlan(heap_gb=base, slices=1, feasible=True, message="")
    if need <= ceiling:
        chosen = min(ceiling, max(base, int(math.ceil(need))))
        return MemoryPlan(
            heap_gb=chosen,
            slices=1,
            feasible=True,
            message=f"raised heap from {base} GB to {chosen} GB for estimated index (~{need:.0f} GB)",
        )
    return _plan_split_or_refuse(
        ceiling, need, estimate, split_available=split_available, split_missing=split_missing,
    )
