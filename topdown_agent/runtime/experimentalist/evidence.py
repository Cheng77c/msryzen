"""Statistical evidence computed from proteoform search result tables — never by a model.

Three readings the reasoning stages used to be left to infer:

- **Paired comparison.** Two configurations searched on the same spectra share
  most of their identifications; what separates them is the few each finds and
  the other does not. With b = found only by the challenger and c = found only
  by the reference, McNemar's z = (b − c)/√(b + c) says whether a count
  difference is resolvable. At the 14–60 proteoform counts these runs produce, a
  ±1–2 change is usually not, and the decoy support at a 1% cutoff is below one
  decoy — a raw difference is not evidence.
- **Precursor mass error.** Instrument calibration sets the right tolerance;
  estimating it from the baseline's unmodified identifications (Param-Medic's
  approach, and MSFragger's calibrate-then-search) replaces a blind sweep over
  2–20 ppm with a measured centre. Identifications carrying an unexpected shift
  are excluded: the shift absorbs the precursor error.
- **Isotope-error shifts.** A passing identification whose unexpected shift is
  a multiple of the 13C spacing is a precursor mass off by an isotope — a
  deconvolution error the target-decoy FDR does not see. A deconvolution change
  that raises the count while raising this fraction is suspect.
"""
from __future__ import annotations

import csv
import logging
import math
import os
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from statistics import median
from typing import Any

from topdown_agent.analysis.prsm import _parse_toppic_header, _safe_float
from topdown_agent.runtime import run_io
from topdown_agent.runtime.experimentalist.ptm_evidence import parse_shift_column
from topdown_agent.service import beneath_io

logger = logging.getLogger(__name__)
_RUN_ROOTS: ContextVar[tuple[Path, ...]] = ContextVar("msryzen_run_roots", default=())

FDR = 0.01
_QCOL = "Proteoform-level Q-value"
ISOTOPE_SPACING = 1.00235
MIN_TOLERANCE_PPM = 2
#: A deconvolution change whose gain comes with this much more isotope-shift share is
#: suspect: precursors assigned one isotope off pass target-decoy FDR unseen.
SUSPECT_ISOTOPE_RISE = 0.05


def _is_configured_path(root: os.PathLike[str] | str | None) -> bool:
    return root is not None and os.fspath(root).strip() not in ("", ".")


def _normalize_roots(roots: tuple[Path, ...] | list[Path] | None) -> tuple[Path, ...]:
    if not roots:
        return ()
    seen: list[Path] = []
    for root in roots:
        if not _is_configured_path(root):
            continue
        if root not in seen:
            seen.append(root)
    return tuple(seen)


def active_run_roots() -> tuple[Path, ...]:
    """Return the active run-confinement roots for the current execution scope."""
    return _RUN_ROOTS.get()


@contextmanager
def run_roots_scope(roots: tuple[Path, ...] | list[Path] | None) -> Iterator[None]:
    """Bind run-confinement roots alongside any outer run roots."""
    valid = _normalize_roots(roots)
    if not valid:
        yield
        return
    merged = _normalize_roots((*_RUN_ROOTS.get(), *valid))
    token = _RUN_ROOTS.set(merged)
    try:
        yield
    finally:
        _RUN_ROOTS.reset(token)


def resolve_effective_roots(roots: tuple[Path, ...] | list[Path] | None = ()) -> tuple[Path, ...]:
    """Resolve effective confinement roots: explicit roots, active run roots, or active anchor."""
    return _normalize_roots(roots) or active_run_roots() or beneath_io._ACTIVE_ANCHOR.get()


@lru_cache(maxsize=256)
def _passing_rows_cached(root_str: str, rel: str, mtime: float, size: int) -> tuple[dict[str, str], ...]:
    rows: list[dict[str, str]] = []
    with run_io.open_read_stream(Path(root_str), rel, errors="replace") as fh:
        _params, header = _parse_toppic_header(fh)
        for row in csv.DictReader(fh, fieldnames=header, delimiter="\t"):
            if _safe_float(row.get(_QCOL), 1.0) > FDR:
                continue                       # includes continuation rows (no Q)
            if (row.get("Protein accession") or "").startswith("DECOY_"):
                continue
            rows.append({k: (v or "") for k, v in row.items() if k})
    return tuple(rows)


def passing_rows(tsv: str | Path, *, roots: tuple[Path, ...] = ()) -> tuple[dict[str, str], ...]:
    """Target proteoform rows passing the fixed 1% FDR (the rows PFM counts)."""
    p = Path(tsv)
    if not p.name:
        return ()
    effective_roots = resolve_effective_roots(roots)
    try:
        root, rel = run_io.beneath_loc(p, effective_roots)
        st = beneath_io.stat_beneath(root, rel)
    except beneath_io.BeneathPathError as exc:
        logger.warning("Refusing out-of-run TSV read %s outside %s: %s", p, effective_roots, exc)
        raise
    except FileNotFoundError:
        return ()
    return _passing_rows_cached(str(root), rel, st.st_mtime, st.st_size)


#: Two identifications of one protein within this many daltons are the same
#: proteoform — the search engine's default for clustering PrSMs into proteoforms.
MASS_MATCH_DA = 1.2


#: The rule above, as the model reads it in a run's results (identity() and mcnemar()).
IDENTITY_RULE = (
    "Two identifications are the same proteoform when they have the same protein accession and "
    "their masses in the result table's 'Proteoform mass' column differ by at most "
    f"{MASS_MATCH_DA} Da, matched one to one; when a row has no readable mass, it matches only "
    "another row of that protein without one. "
    "(identity() and mcnemar() in evidence.py); the proteoform string, its residue span and "
    "its modification annotation are not part of the identity. The gained/lost counts of "
    "a held-out comparison use this rule."
)


def identity(row: dict[str, str]) -> tuple[str, float | None]:
    """A proteoform's identity across configurations: protein and observed mass.

    Not the proteoform string — the same modified form is written with a
    different shift mass under a different tolerance. Not the span either: on
    real data (PXD017382) a tolerance change moved the search engine's reading of an
    N-terminal truncation by two or three residues while the precursor mass
    stayed within a dalton, and a span key counted each such case as one lost
    and one gained identification — 7 of 13 "losses" in one comparison. The
    mass is what was observed; the span is its interpretation. Mass still
    separates modification states of one span.
    """
    mass = _safe_float(row.get("Proteoform mass"), float("nan"))
    return (row.get("Protein accession", ""), mass if mass == mass else None)


def passing_keys(
    tsv: str | Path | None,
    *,
    roots: tuple[Path, ...] = (),
) -> tuple[tuple[str, float | None], ...]:
    """Identities of the target proteoforms passing the fixed 1% FDR."""
    if not tsv:
        return ()
    return tuple(identity(r) for r in passing_rows(tsv, roots=roots))


def _matched(ref: list[float | None], new: list[float | None], tol: float) -> int:
    """Greedy one-to-one matching of two mass lists within `tol` (None matches None)."""
    none_ref = sum(1 for m in ref if m is None)
    none_new = sum(1 for m in new if m is None)
    a = sorted(m for m in ref if m is not None)
    b = sorted(m for m in new if m is not None)
    i = j = hits = 0
    while i < len(a) and j < len(b):
        if abs(a[i] - b[j]) <= tol:
            hits += 1
            i += 1
            j += 1
        elif a[i] < b[j]:
            i += 1
        else:
            j += 1
    return hits + min(none_ref, none_new)


#: Public name of the greedy 1:1 mass matching (``/dag-compare`` counts shared proteoforms
#: with it); the function and its behaviour are unchanged.
matched = _matched


def mcnemar(reference, challenger, tol: float = MASS_MATCH_DA) -> dict[str, Any]:
    """Paired comparison of two identification sets on the same spectra.

    Items are `identity()` tuples (or plain hashables, matched exactly).
    b = found only by the challenger, c = found only by the reference.
    """
    def group(items) -> dict[Any, list[float | None]]:
        out: dict[Any, list[float | None]] = {}
        for it in items:
            acc, mass = it if isinstance(it, tuple) else (it, None)
            out.setdefault(acc, []).append(mass)
        return out

    gr, gn = group(reference), group(challenger)
    matched = sum(_matched(gr[k], gn[k], tol) for k in gr.keys() & gn.keys())
    b = sum(len(v) for v in gn.values()) - matched      # gained
    c = sum(len(v) for v in gr.values()) - matched      # lost
    z = (b - c) / math.sqrt(b + c) if b + c else 0.0
    return {"gained": b, "lost": c, "delta": b - c, "z": round(z, 2),
            "p_gain": round(binom_tail(b, b + c), 4),
            "p_loss": round(binom_tail(c, b + c), 4),
            "p_two_sided": round(min(1.0, 2 * binom_tail(max(b, c), b + c)), 4)}


def binom_tail(k: int, n: int) -> float:
    """P(X ≥ k) for X ~ Binomial(n, 1/2): the exact one-sided McNemar p-value.

    At the discordant counts these runs produce the normal approximation is
    badly off — +4/−0 has z = 2 but an exact two-sided p of 0.125.
    """
    if n <= 0:
        return 1.0
    return sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n


#: Two-sided exact p at or below which a paired difference is called resolved.
RESOLVED_P = 0.05


def resolvable(paired: dict[str, Any] | float, threshold: float = RESOLVED_P) -> bool:
    """Whether a paired comparison is resolved (exact two-sided p ≤ threshold).
    A bare z is accepted for callers that only have one (|z| ≥ 2)."""
    if isinstance(paired, dict):
        return float(paired.get("p_two_sided", 1.0)) <= threshold
    return abs(float(paired)) >= 2.0


def _isotope_multiple(delta_da: float, tol: float = 0.02) -> int:
    """k ≠ 0 when delta is k isotope spacings (|k| ≤ 3), else 0."""
    k = round(delta_da / ISOTOPE_SPACING)
    if k == 0 or abs(k) > 3:
        return 0
    return k if abs(delta_da - k * ISOTOPE_SPACING) <= tol else 0


def mass_error_evidence(
    tsv: str | Path | None,
    tolerance_ppm: float = 10.0,
    *,
    roots: tuple[Path, ...] = (),
) -> dict[str, Any] | None:
    """Precursor mass error of unmodified passing identifications, in ppm.

    Returns None without a usable table. `suggested_tolerance_ppm` is
    |median| + 3·σ (σ from the MAD), rounded up — unless the errors crowd the
    current tolerance, which means the tolerance is truncating the distribution
    and the honest suggestion is to widen it.
    """
    if not tsv:
        return None
    errors: list[float] = []
    for r in passing_rows(tsv, roots=roots):
        if (r.get("# Unexpected modifications") or "0").strip() not in ("0", ""):
            continue
        if (r.get("# Variable PTMs") or "0").strip() not in ("0", ""):
            continue
        prec = _safe_float(r.get("Precursor mass"), float("nan"))
        adj = _safe_float(r.get("Adjusted precursor mass"), float("nan"))
        if not (prec > 0 and adj > 0):
            continue
        d = prec - adj
        d -= round(d / ISOTOPE_SPACING) * ISOTOPE_SPACING      # isotope-corrected
        errors.append(d / adj * 1e6)
    if not errors:
        return {"n": 0}
    med = median(errors)
    mad = median(abs(e - med) for e in errors)
    sigma = 1.4826 * mad
    abs_sorted = sorted(abs(e) for e in errors)
    p95 = abs_sorted[min(len(abs_sorted) - 1, int(0.95 * len(abs_sorted)))]
    out: dict[str, Any] = {
        "n": len(errors), "median_ppm": round(med, 2), "sigma_ppm": round(sigma, 2),
        "p95_abs_ppm": round(p95, 2), "tolerance_ppm": tolerance_ppm,
    }
    if len(errors) < 5:
        out["note"] = "too few unmodified identifications to estimate"
        return out
    if p95 >= 0.8 * tolerance_ppm:
        out["suggested_tolerance_ppm"] = int(min(50, math.ceil(tolerance_ppm * 1.5)))
        out["note"] = "errors crowd the current tolerance: it is truncating the distribution"
    else:
        # The search engine's -e also governs fragment matching, whose errors run wider than
        # the precursor's; 2 ppm is the tightest per-sample optimum the benchmark saw.
        spread = abs(med) + 3 * sigma
        out["suggested_tolerance_ppm"] = int(max(MIN_TOLERANCE_PPM, min(50, math.ceil(spread - 1e-6))))
    return out


def isotope_error_fraction(
    tsv: str | Path | None,
    *,
    roots: tuple[Path, ...] = (),
) -> float | None:
    """Share of passing identifications whose unexpected shift is an isotope multiple."""
    rows = passing_rows(tsv, roots=roots) if tsv else ()
    if not rows:
        return None
    hits = 0
    for r in rows:
        shifts = parse_shift_column(r.get("Unexpected modifications") or "")
        if any(_isotope_multiple(s) for s in shifts):
            hits += 1
    return round(hits / len(rows), 4)


def spearman(xs: list[float], ys: list[float]) -> float | None:
    """Rank correlation (average ranks for ties); None below 4 points."""
    if len(xs) != len(ys) or len(xs) < 4:
        return None

    def ranks(v: list[float]) -> list[float]:
        order = sorted(range(len(v)), key=lambda i: v[i])
        out = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                out[order[k]] = (i + j) / 2.0
            i = j + 1
        return out

    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return round(num / den, 3) if den else None


__all__ = [
    "active_run_roots", "passing_rows", "passing_keys", "identity", "mcnemar", "binom_tail", "resolvable",
    "resolve_effective_roots", "run_roots_scope",
    "RESOLVED_P", "SUSPECT_ISOTOPE_RISE",
    "mass_error_evidence", "isotope_error_fraction", "spearman", "ISOTOPE_SPACING",
]
