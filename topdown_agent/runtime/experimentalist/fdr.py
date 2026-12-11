"""Fixed 1% target-decoy FDR policy + scorer (FR-1 / FR-2 / FR-8).

The search engine ships built-in shuffled-decoy FDR. We force it on, lock the
cutoff/decoy flags out of the agent's search space, and always count proteoforms
at a FIXED 1% target-decoy FDR — decoupled from whatever cutoff a run happened
to use. This kills the reward-hacking path of "relax the cutoff to inflate the
count".

The scoring here parses an existing proteoform TSV. Actually running the search
tool with these forced flags is the Execute stage's job (P3).
"""
from __future__ import annotations

import csv
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

from topdown_agent.analysis.prsm import _parse_toppic_header, _safe_float
from topdown_agent.runtime import run_io
from topdown_agent.runtime.experimentalist import knobs
from topdown_agent.runtime.experimentalist.evidence import resolve_effective_roots
from topdown_agent.runtime.experimentalist.tool_roles import SEARCH_TOOL, pack_tuning, spec_for
from topdown_agent.service import beneath_io

logger = logging.getLogger(__name__)

FIXED_FDR: float = 0.01


def _forced_flags_from_tuning() -> dict[str, Any]:
    from topdown_agent.service.packs import schema as pack_schema

    comp = pack_tuning(SEARCH_TOOL).get("comparability_locks")
    if not isinstance(comp, Mapping) or not comp.get("locked"):
        raise RuntimeError(f"search tool {SEARCH_TOOL!r} must declare non-empty comparability_locks in tuning.yml")
    locked = tuple(comp["locked"])
    _, req_locked = pack_schema.infer_required_comparability_locks(getattr(spec_for(SEARCH_TOOL), "param_defs", {}))
    if missing := sorted(set(req_locked) - set(locked)):
        raise RuntimeError(f"search tool {SEARCH_TOOL!r} comparability_locks missing required params: {missing}")
    defaults = dict(comp.get("defaults") or {})
    out: dict[str, Any] = {}
    for pname in locked:
        if pname in defaults:
            out[pname] = defaults[pname]
        elif (knob := knobs.get(SEARCH_TOOL, pname)) is not None and knob.default is not None:
            out[pname] = knob.default
    if not out:
        raise RuntimeError(f"search tool {SEARCH_TOOL!r} comparability_locks resolved to no forced FDR flags")
    return out


# Forced at scoring time; agent params for these are stripped (apply_fdr_policy).
FORCED_TOPPIC_FLAGS: dict[str, Any] = _forced_flags_from_tuning()

# Params the agent must never tune (FDR infrastructure).
LOCKED_PARAMS: frozenset[str] = frozenset(FORCED_TOPPIC_FLAGS)

_QCOL = "Proteoform-level Q-value"


@dataclass(frozen=True, slots=True)
class FdrScore:
    pfm_at_1pct: int          # target proteoforms passing the fixed 1% FDR
    decoy_hits: int           # decoy proteoforms passing the same threshold
    effective_fdr: float      # decoy_hits / pfm_at_1pct (L2 sanity check)
    near_zero_id: bool        # True when pfm_at_1pct == 0 (top-down decoy failure mode)


def apply_fdr_policy(toppic_params: dict[str, Any]) -> dict[str, Any]:
    """Strip any agent-supplied FDR/cutoff/decoy keys and force the fixed policy.

    This is the hard guarantee for FR-2: cutoff/decoy can never be changed by a
    plan, even if the LLM emits them.
    """
    cleaned = {k: v for k, v in toppic_params.items() if k not in LOCKED_PARAMS}
    cleaned.update(FORCED_TOPPIC_FLAGS)
    return cleaned


def score_fdr_stream(fh: IO[str], fdr: float = FIXED_FDR) -> FdrScore:
    """Count target proteoforms at *fdr* from an already-open proteoform TSV stream."""
    pf_targets = 0
    decoy_hits = 0
    _params, header_cols = _parse_toppic_header(fh)
    reader = csv.DictReader(fh, fieldnames=header_cols, delimiter="\t")
    for row in reader:
        if _safe_float(row.get(_QCOL), 1.0) > fdr:
            continue
        acc = row.get("Protein accession", "") or ""
        if acc.startswith("DECOY_"):
            decoy_hits += 1
        else:
            pf_targets += 1
    effective = (decoy_hits / pf_targets) if pf_targets else 0.0
    return FdrScore(
        pfm_at_1pct=pf_targets,
        decoy_hits=decoy_hits,
        effective_fdr=effective,
        near_zero_id=(pf_targets == 0),
    )


def score_at_fixed_fdr(
    tsv_path: str | Path,
    fdr: float = FIXED_FDR,
    *,
    roots: tuple[Path, ...] = (),
) -> FdrScore:
    """Count target proteoforms at a FIXED target-decoy FDR (FR-1).

    Ignores the run's own header cutoff — the count is decoupled from how the
    run was configured. Decoy hits at the same threshold give an effective-FDR
    sanity check (L2).
    """
    effective_roots = resolve_effective_roots(roots)
    try:
        with run_io.open_read_path(tsv_path, roots=effective_roots, errors="replace") as fh:
            return score_fdr_stream(fh, fdr=fdr)
    except beneath_io.BeneathPathError as exc:
        logger.warning("Refusing out-of-run FDR TSV %s outside %s: %s", tsv_path, effective_roots, exc)
        raise


__all__ = [
    "FIXED_FDR", "FORCED_TOPPIC_FLAGS", "LOCKED_PARAMS",
    "FdrScore", "apply_fdr_policy", "score_at_fixed_fdr", "score_fdr_stream",
]
