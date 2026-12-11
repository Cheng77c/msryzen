"""Domain-prior heuristics for deconvolution diagnostic gating, FASTA stats, and PTM counting."""
from __future__ import annotations

import csv
import math
import statistics
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from topdown_agent.analysis.prsm import _safe_float
from topdown_agent.runtime import run_io
from topdown_agent.service import beneath_io

from . import tool_roles

_AVG_RESIDUE_DA = 111.125
_WATER_DA = 18.015
_MIN_CYS_PROTEIN_FRACTION = 0.15
_HEALTHY_DECONV_COVERAGE = 0.85
_LOW_PEAKS_PER_SPECTRUM = 40.0
_HIGH_PEAKS_PER_SPECTRUM = 200.0
_DEFAULT_TOPFD_MASS_CEILING_DA = 45000.0
_SEVERE_DECONV_COVERAGE = 0.50
_HEAVY_MEDIAN_MASS_DA = 50000.0


def _finite_float(val: Any) -> float | None:
    if isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _scan_fasta_lines(fh: Iterable[str]) -> Iterable[tuple[int, bool]]:
    cur_len = 0
    cur_has_cys = False
    in_entry = False
    for raw in fh:
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            if in_entry:
                yield cur_len, cur_has_cys
            in_entry, cur_len, cur_has_cys = True, 0, False
            continue
        if in_entry:
            seq = line.upper()
            cur_len += len(seq)
            cur_has_cys = cur_has_cys or ("C" in seq)
    if in_entry:
        yield cur_len, cur_has_cys


def compute_fasta_stats(fasta_path: Path | str | None) -> dict[str, Any]:
    """Summarize protein count, cysteine presence, median/max sequence mass from a FASTA file."""
    empty = {
        "n_proteins": 0, "cys_protein_fraction": 0.0,
        "max_seq_len": 0, "max_mass_da": 0.0, "median_mass_da": 0.0,
    }
    if not fasta_path:
        return empty
    path = Path(fasta_path)
    try:
        if not path.is_file():
            return empty
        lengths: list[int] = []
        cys_proteins = max_len = 0
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for seq_len, has_cys in _scan_fasta_lines(fh):
                lengths.append(seq_len)
                cys_proteins += int(has_cys)
                max_len = max(max_len, seq_len)
    except OSError:
        return empty
    n_proteins = len(lengths)
    if n_proteins == 0:
        return empty
    max_mass = round(max_len * _AVG_RESIDUE_DA + _WATER_DA, 3) if max_len > 0 else 0.0
    med_len = statistics.median(lengths)
    median_mass = round(med_len * _AVG_RESIDUE_DA + _WATER_DA, 3) if med_len > 0 else 0.0
    return {
        "n_proteins": n_proteins,
        "cys_protein_fraction": cys_proteins / n_proteins,
        "max_seq_len": max_len,
        "max_mass_da": max_mass,
        "median_mass_da": median_mass,
    }


def diagnostic_topfd_knobs(
    topfd_diag: Mapping[str, float] | None,
    fasta_stats: Mapping[str, Any] | None = None,
) -> set[str] | None:
    """Return deconvolution knob names warranted by baseline diagnostics, or None when unavailable.

    Returning None preserves standard untried-axis exploration when valid finite
    deconvolution diagnostics (deconv_coverage / median_peaks_per_spectrum) are absent.
    Returning an empty set means baseline deconvolution metrics are healthy and
    re-running deconvolution should be skipped.
    """
    if not isinstance(topfd_diag, Mapping):
        return None
    cov = _finite_float(topfd_diag.get("deconv_coverage"))
    peaks = _finite_float(topfd_diag.get("median_peaks_per_spectrum"))
    if cov is None and peaks is None:
        return None

    needed: set[str] = set()
    if cov is not None and cov < _HEALTHY_DECONV_COVERAGE:
        needed.update({"ms_one_sn_ratio", "ecscore_cutoff", "single_scan_noise"})
    if peaks is not None:
        if peaks > _HIGH_PEAKS_PER_SPECTRUM:
            needed.update({"ms_two_sn_ratio", "env_cnn_cutoff"})
        elif peaks < _LOW_PEAKS_PER_SPECTRUM:
            needed.update({"disable_frag_num_filtering", "ms_two_sn_ratio"})
    if isinstance(fasta_stats, Mapping):
        max_mass = _finite_float(fasta_stats.get("max_mass_da")) or 0.0
        if max_mass > _DEFAULT_TOPFD_MASS_CEILING_DA:
            needed.update({"max_mass", "max_charge"})
    return needed


def should_try_fixed_mod(fasta_stats: Mapping[str, Any] | None) -> bool:
    """Whether testing Cys alkylation (`fixed_mod=C57`) makes biological sense."""
    if not isinstance(fasta_stats, Mapping):
        return True
    if int(fasta_stats.get("n_proteins") or 0) <= 0:
        return True
    frac = _finite_float(fasta_stats.get("cys_protein_fraction"))
    return True if frac is None else frac >= _MIN_CYS_PROTEIN_FRACTION


def _mass_stat(stats: Mapping[str, Any] | None, key: str) -> float:
    if not isinstance(stats, Mapping):
        return 0.0
    return _finite_float(stats.get(key)) or 0.0


def prioritizes_heavy_topfd(fasta_stats: Mapping[str, Any] | None) -> bool:
    """True when median protein mass exceeds the default 50 kDa envelope ceiling."""
    return (
        _mass_stat(fasta_stats, "max_mass_da") > _DEFAULT_TOPFD_MASS_CEILING_DA
        and _mass_stat(fasta_stats, "median_mass_da") > _HEAVY_MEDIAN_MASS_DA
    )


def upstream_first_topfd_reason(
    topfd_diag: Mapping[str, float] | None,
    fasta_stats: Mapping[str, Any] | None = None,
) -> str | None:
    """Return trigger reason when severe upstream deconvolution pathology warrants tuning it first."""
    cov = _finite_float(topfd_diag.get("deconv_coverage")) if isinstance(topfd_diag, Mapping) else None
    max_mass = _mass_stat(fasta_stats, "max_mass_da")
    median_mass = _mass_stat(fasta_stats, "median_mass_da")
    if cov is not None and cov < _SEVERE_DECONV_COVERAGE:
        return f"severe low deconvolution coverage ({cov:.2f} < {_SEVERE_DECONV_COVERAGE:.2f})"
    if max_mass > _DEFAULT_TOPFD_MASS_CEILING_DA and cov is not None and cov < _HEALTHY_DECONV_COVERAGE:
        return (
            f"heavy FASTA (max {max_mass:.0f} Da) with degraded deconvolution coverage "
            f"({cov:.2f} < {_HEALTHY_DECONV_COVERAGE:.2f})"
        )
    if max_mass > _DEFAULT_TOPFD_MASS_CEILING_DA and median_mass > _HEAVY_MEDIAN_MASS_DA:
        return f"heavy-protein FASTA (median {median_mass:.0f} Da > {_HEAVY_MEDIAN_MASS_DA:.0f} Da)"
    return None


def configure_topfd_bootstrap(
    state: Any,
    *,
    mode: str,
    baseline_pfm: float,
    depth_gate: float,
) -> bool:
    """Configure upstream-first deconvolution scheduling and bounded depth-gate rescue at bootstrap."""
    from . import scheduler
    from .config import TUNED_TOOLS

    tuned_tools = TUNED_TOOLS.get(mode, (tool_roles.SEARCH_TOOL,))
    shallow = depth_gate > 0 and baseline_pfm < depth_gate
    if tool_roles.DECONV_TOOL not in tuned_tools:
        state.depth_gate_tripped = shallow
        return shallow
    reason = upstream_first_topfd_reason(
        (state.evidence or {}).get("topfd_diagnostics"),
        (state.evidence or {}).get("fasta_stats"),
    )
    if reason is None:
        state.depth_gate_tripped = shallow
        return shallow
    state.evidence["topfd_upstream_first"] = {"enabled": True, "reason": reason}
    scheduler.configure_initial_order(state, tuned_tools, upstream_first=True, reason=reason)
    if shallow:
        state.evidence["topfd_depth_rescue"] = {
            "baseline_pfm": float(baseline_pfm),
            "depth_gate": float(depth_gate),
            "reason": reason,
            "resolved": False,
        }
    state.depth_gate_tripped = False
    return False


def _resolve_incumbent_pfm(state: Any) -> float | None:
    from . import trials as T

    inc = T.Ledger(state.trials).get(state.incumbent_id) if state.incumbent_id else None
    if inc is not None and inc.pfm is not None:
        return float(inc.pfm)
    best = (state.best_metric_values or {}).get("proteoform_pass_count")
    return float(best) if best is not None else None


def _unresolved_rescue_or_mark_resolved(state: Any) -> dict[str, Any] | None:
    rescue = (state.evidence or {}).get("topfd_depth_rescue")
    if not isinstance(rescue, dict) or rescue.get("resolved"):
        return None
    inc_pfm = _resolve_incumbent_pfm(state)
    gate = float(rescue.get("depth_gate") or 0.0)
    if inc_pfm is not None and inc_pfm >= gate:
        rescue["resolved"] = True
        rescue["rescued_pfm"] = inc_pfm
        rescue["rescued_trial_id"] = state.incumbent_id
        return None
    return rescue


def evaluate_topfd_depth_rescue(state: Any) -> bool:
    """Resolve or fail bounded deconvolution depth-gate rescue at cycle boundaries.

    Returns True only when the upstream rescue window has ended without lifting PFM
    to `depth_gate`, signaling the controller to stop with `DEPTH_GATE`.
    """
    rescue = _unresolved_rescue_or_mark_resolved(state)
    if rescue is None:
        return False
    sched = state.scheduler or {}
    deconv_tool = tool_roles.DECONV_TOOL
    left_topfd = sched.get("block") != deconv_tool or deconv_tool in (sched.get("exhausted") or [])
    if left_topfd:
        state.depth_gate_tripped = True
        rescue["failed"] = True
        return True
    return False


def enforce_unresolved_topfd_rescue(state: Any) -> None:
    """Finalize guard ensuring unresolved deconvolution depth rescue still trips the depth gate."""
    rescue = _unresolved_rescue_or_mark_resolved(state)
    if rescue is None:
        return
    state.depth_gate_tripped = True
    rescue["failed"] = True


def refresh_mass_error_if_topfd_incumbent(state: Any, trial: Any, *, roots: tuple[Path, ...]) -> None:
    """Refresh measured precursor mass-error evidence when a deconvolution trial becomes incumbent."""
    if getattr(trial, "block", None) != tool_roles.DECONV_TOOL or not getattr(trial, "result_tsv", None):
        return
    from . import evidence as E

    search_cfg = (getattr(trial, "config", None) or {}).get(tool_roles.SEARCH_TOOL) or {}
    tol = float(search_cfg.get("mass_error_tolerance", 10))
    try:
        state.evidence["mass_error"] = E.mass_error_evidence(trial.result_tsv, tol, roots=roots)
    except (beneath_io.BeneathPathError, FileNotFoundError, OSError, ValueError):
        return


def count_named_ptm_ids_stream(fh: Iterable[str], *, max_qvalue: float = 0.01) -> dict[str, int]:
    """Count passing 1% FDR target proteoforms carrying each canonical dictionary PTM ID."""
    from .ptm_evidence import _iter_atomic_ptm_aliases, _parse_var_ptm_tokens, _read_tsv_header_meta

    cols, _, _ = _read_tsv_header_meta(fh)
    if not cols:
        return {}
    display_to_id = {name: ptm_id for name, _, ptm_id in _iter_atomic_ptm_aliases()}
    counts: Counter[str] = Counter()
    for row in csv.DictReader(fh, fieldnames=cols, delimiter="\t", restval=""):
        low = {k.casefold(): (v or "") for k, v in row.items() if k is not None}
        acc = low.get("protein accession", "").strip()
        qval = _safe_float(low.get("proteoform-level q-value", "").strip())
        if not acc or acc.upper().startswith("DECOY_") or qval is None or not math.isfinite(qval) or qval > max_qvalue:
            continue
        tokens = _parse_var_ptm_tokens(low.get("variable ptms", ""))
        row_ids = {ptm_id for base in tokens if (ptm_id := display_to_id.get(base)) is not None}
        if row_ids:
            counts.update(row_ids)
    return dict(counts)


def count_named_ptm_ids(
    tsv_path: str | Path,
    *,
    roots: tuple[str | Path, ...] = (),
    max_qvalue: float = 0.01,
) -> dict[str, int]:
    """Read ``tsv_path`` within confined roots and count passing proteoforms per canonical PTM ID."""
    from topdown_agent.runtime.experimentalist.evidence import resolve_effective_roots

    path = Path(tsv_path)
    eff_roots = resolve_effective_roots(roots) or (path.resolve().parent,)
    with run_io.open_read_path(path, roots=eff_roots) as fh:
        return count_named_ptm_ids_stream(fh, max_qvalue=max_qvalue)


def load_domain_evidence(state: Any, fasta_path: Path | str | None, baseline: Any) -> None:
    """Populate FASTA stats and finite deconvolution diagnostics onto ``state.evidence``."""
    try:
        state.evidence["fasta_stats"] = compute_fasta_stats(fasta_path)
    except OSError:
        pass
    prefix = tool_roles.DECONV_PREFIX
    plen = len(prefix)
    tfd_diag = {
        k[plen:]: num
        for k, v in (getattr(baseline, "diagnostics", None) or {}).items()
        if k.startswith(prefix) and (num := _finite_float(v)) is not None
    }
    if tfd_diag:
        state.evidence["topfd_diagnostics"] = tfd_diag


def load_ptm_prior_into_state(state: Any, work_root: Path) -> None:
    """Load UniProt PTM prior snapshot (seed and candidate pool) into ``state.evidence``."""
    from .ptm_prior import PtmPriorSnapshot

    snap = PtmPriorSnapshot.load_if_present(work_root)
    if snap is None:
        return
    if ids := snap.variable_ptm_ids(max_candidates=3):
        state.evidence["ptm_prior"] = ids
    if pool := snap.variable_ptm_ids(max_candidates=6):
        state.evidence["ptm_prior_pool"] = pool


def record_observed_ptms(state: Any, trial: Any, *, roots: tuple[Path, ...]) -> None:
    """Record per-ID observed variable-PTM proteoform counts for a completed trial."""
    if (
        getattr(trial, "status", None) != "ok"
        or not getattr(trial, "result_tsv", None)
        or not ((getattr(trial, "config", None) or {}).get(tool_roles.SEARCH_TOOL) or {}).get("variable_ptms")
    ):
        return
    try:
        obs = count_named_ptm_ids(trial.result_tsv, roots=roots)
    except (beneath_io.BeneathPathError, FileNotFoundError, OSError):
        obs = {}
    state.evidence.setdefault("ptm_observed_counts", {})[trial.trial_id] = obs


__all__ = [
    "compute_fasta_stats",
    "diagnostic_topfd_knobs",
    "should_try_fixed_mod",
    "prioritizes_heavy_topfd",
    "upstream_first_topfd_reason",
    "configure_topfd_bootstrap",
    "evaluate_topfd_depth_rescue",
    "enforce_unresolved_topfd_rescue",
    "refresh_mass_error_if_topfd_incumbent",
    "count_named_ptm_ids",
    "count_named_ptm_ids_stream",
    "load_domain_evidence",
    "load_ptm_prior_into_state",
    "record_observed_ptms",
]
