#!/usr/bin/env python3
"""CLI & self-contained report generator for offline MS acquisition diagnosis.

Generates:
  - ms_diagnosis.json
  - ms_diagnosis_report.md
  - ms_diagnosis_report.html (with 4 inline SVG statistical plots)

Standard library only. Works both with topdown_agent on PYTHONPATH and inside
isolated bwrap sandboxes where only topdown_agent/skills/ is mounted.
"""
from __future__ import annotations

import argparse
import array
import base64
from bisect import bisect_left, bisect_right
from collections import Counter, OrderedDict, defaultdict
import csv
from dataclasses import asdict, dataclass, field
import html
import math
from pathlib import Path
import re
from statistics import mean, median, quantiles
import struct
import sys
from typing import Any, Optional
import xml.etree.ElementTree as ET
import zlib

_SKILLS_ROOT = str(Path(__file__).resolve().parents[2])
if _SKILLS_ROOT not in sys.path:
    sys.path.insert(0, _SKILLS_ROOT)
_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from _diag_helpers import (
    DEFAULT_OUT_DIR,
    MethodJsonInvalidError,
    MzmlNotFoundError,
    MzmlUnreadableError,
    NoMs2ScansError,
    OutPathOutsideWorkspaceError,
    OutputPathConflictError,
    ResultTableUnreadableError,
    enrich_axes_with_mechanisms,
    load_downstream_tables,
    parse_method_args,
    resolve_and_validate_out_dir,
    write_diagnosis_outputs,
)
from _scriptkit.envelope import emit_error, emit_ok

ISOTOPE_SPACING_DA = 1.00235
PROTON_MASS_DA = 1.007276466621

_ACTIVATION_CV_MAP = {
    "MS:1000133": "CID",
    "MS:1000422": "HCD",
    "MS:1000598": "ETD",
    "MS:1000250": "ECD",
    "MS:1000433": "EThcD",
    "MS:1002631": "EThcD",
}

_INSTRUMENT_CV_MODELS = {
    "MS:1003028": ("orbitrap", "Orbitrap Eclipse"),
    "MS:1002732": ("orbitrap", "Orbitrap Fusion Lumos"),
    "MS:1002416": ("orbitrap", "Orbitrap Fusion"),
    "MS:1002877": ("orbitrap", "Orbitrap Exploris 480"),
    "MS:1002523": ("orbitrap", "Q Exactive HF"),
    "MS:1001911": ("orbitrap", "Q Exactive"),
    "MS:1001910": ("orbitrap", "LTQ Orbitrap Elite"),
    "MS:1000484": ("orbitrap", "Orbitrap"),
    "MS:1000483": ("orbitrap", "Thermo Fisher Scientific"),
    "MS:1001486": ("qtof", "Bruker maXis II"),
    "MS:1001485": ("qtof", "Bruker maXis"),
    "MS:1001547": ("qtof", "Bruker impact II"),
    "MS:1000122": ("qtof", "Bruker Q-TOF"),
}

_SCAN_RE = re.compile(r"\bscan=(\d+)", re.I)
_ALT_SCAN_RE = re.compile(r"\b(?:spectrum|index)=(\d+)", re.I)
_FILTER_RES_RE = re.compile(r"(?:@r|\bR=)(\d{4,7})\b", re.I)
_FILTER_ACT_RE = re.compile(r"@(hcd|cid|etd|ethcd|ecd)(\d+(?:\.\d+)?)?", re.I)
_SHIFT_NUM_RE = re.compile(r"([+-]?\d+(?:\.\d+)?)")
_BU_SPECTRUM_SCAN_RE = re.compile(r"\.0*(\d+)\.\d+\.\d+$")


@dataclass
class ScanRecord:
    """Per-MS2-scan combined acquisition, MS1-window, and downstream search record."""

    scan_num: int
    scan_id: str
    spectrum_index: int
    rt_s: float
    rt_min: float
    ion_injection_time_ms: Optional[float] = None
    resolving_power: Optional[float] = None
    filter_string: Optional[str] = None
    activation_methods: list[str] = field(default_factory=list)
    collision_energy: Optional[float] = None
    energy_is_nce: bool = False
    isolation_target_mz: Optional[float] = None
    isolation_lower_offset: Optional[float] = None
    isolation_upper_offset: Optional[float] = None
    isolation_width_mz: Optional[float] = None
    precursor_mz: Optional[float] = None
    monoisotopic_mz: Optional[float] = None
    precursor_charge: Optional[int] = None
    precursor_intensity: Optional[float] = None
    parent_scan_id: Optional[str] = None
    pif: Optional[float] = None
    coisolated_peaks: Optional[int] = None
    raw_peak_count: int = 0
    total_ion_current: float = 0.0
    residual_precursor_ratio: Optional[float] = None
    low_to_high_mz_ratio: Optional[float] = None
    # Kept temporarily during cross-table enrichment if precursor charge is only in msalign/feature
    _ms1_win_mzs: tuple[float, ...] = field(default=(), repr=False)
    _ms1_win_ints: tuple[float, ...] = field(default=(), repr=False)
    # Downstream deconvolution / feature / identification fields
    spectrum_id_deconv: Optional[int] = None
    deconv_fragment_count: Optional[int] = None
    precursor_mass_da: Optional[float] = None
    feature_ids: list[int] = field(default_factory=list)
    primary_feature_id: Optional[int] = None
    feature_apex_rt_s: Optional[float] = None
    identified: bool = False
    q_value: Optional[float] = None
    e_value: Optional[float] = None
    matched_fragments: Optional[int] = None
    mass_error_ppm: Optional[float] = None
    isotope_step_error: int = 0
    unexpected_mod_count: int = 0
    protein_accession: Optional[str] = None
    cohort: str = "unclassified"

    @property
    def estimated_envelope_width_mz(self) -> Optional[float]:
        mass = self.precursor_mass_da
        z = self.precursor_charge
        if mass is None and self.precursor_mz and z and z > 0:
            mass = (self.precursor_mz - PROTON_MASS_DA) * z
        if mass is None or mass <= 0 or not z or z <= 0:
            return None
        return (mass / 1500.0) / float(z)

    @property
    def isolation_to_envelope_ratio(self) -> Optional[float]:
        env_w = self.estimated_envelope_width_mz
        if env_w is None or env_w <= 0 or not self.isolation_width_mz:
            return None
        return self.isolation_width_mz / env_w


@dataclass
class MsAcquisitionDiagnosis:
    """Complete structured output from :func:`diagnose_ms_acquisition`."""

    mzml_path: str
    workflow_mode: str
    discovered_files: dict[str, Optional[str]]
    instrument_profile: dict[str, Any]
    method_validation: dict[str, Any]
    cohorts: dict[str, Any]
    axes: dict[str, dict[str, Any]]
    software_remediations: list[dict[str, Any]]
    next_injection_plan: list[dict[str, Any]]
    plot_series: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)



# ── Pure-Python Non-Parametric Statistics ────────────────────────────────────

def quantile_summary(values: list[float]) -> dict[str, Optional[float]]:
    """Compute non-parametric quantiles {n, min, p10, p25, median, p75, p90, max, mean, iqr}."""
    clean = [float(v) for v in values if v is not None and math.isfinite(v)]
    if not clean:
        return {
            "n": 0,
            "min": None,
            "p10": None,
            "p25": None,
            "median": None,
            "p75": None,
            "p90": None,
            "max": None,
            "mean": None,
            "iqr": None,
        }
    s = sorted(clean)
    n = len(s)

    def _interp(p: float) -> float:
        if n == 1:
            return s[0]
        pos = p * (n - 1)
        lo = int(math.floor(pos))
        hi = min(n - 1, lo + 1)
        frac = pos - lo
        return s[lo] + (s[hi] - s[lo]) * frac

    if n >= 4:
        qs20 = quantiles(s, n=20, method="inclusive")
        p10, p25, med, p75, p90 = qs20[1], qs20[4], qs20[9], qs20[14], qs20[17]
    else:
        p10, p25, med, p75, p90 = (
            _interp(0.10),
            _interp(0.25),
            _interp(0.50),
            _interp(0.75),
            _interp(0.90),
        )
    return {
        "n": n,
        "min": round(s[0], 4),
        "p10": round(p10, 4),
        "p25": round(p25, 4),
        "median": round(med, 4),
        "p75": round(p75, 4),
        "p90": round(p90, 4),
        "max": round(s[-1], 4),
        "mean": round(mean(s), 4),
        "iqr": round(p75 - p25, 4),
    }


def cliffs_delta_and_mwu(
    group_x: list[float],
    group_y: list[float],
) -> dict[str, Any]:
    """Exact Cliff's delta + tie-corrected two-sided Mann-Whitney U test in O(N log N)."""
    xs = [float(v) for v in group_x if v is not None and math.isfinite(v)]
    ys = [float(v) for v in group_y if v is not None and math.isfinite(v)]
    n1, n2 = len(xs), len(ys)
    if n1 == 0 or n2 == 0:
        return {
            "n_identified": n1,
            "n_unidentified": n2,
            "cliffs_delta": None,
            "effect_magnitude": "insufficient_data",
            "mann_whitney_u": None,
            "p_value": None,
        }

    ys_sorted = sorted(ys)
    dom_sum = 0
    u_stat = 0.0
    for x in xs:
        less = bisect_left(ys_sorted, x)       # #(y < x) -> x > y
        right = bisect_right(ys_sorted, x)
        equal = right - less                   # #(y == x)
        greater = n2 - right                   # #(y > x) -> x < y
        dom_sum += (less - greater)
        u_stat += less + 0.5 * equal

    delta = dom_sum / float(n1 * n2)
    abs_d = abs(delta)
    if abs_d < 0.147:
        mag = "negligible"
    elif abs_d < 0.33:
        mag = "small"
    elif abs_d < 0.474:
        mag = "medium"
    else:
        mag = "large"

    # Tie-corrected normal approximation for two-sided Mann-Whitney U p-value
    combined = sorted(xs + ys)
    total_n = n1 + n2
    tie_term = 0.0
    idx = 0
    while idx < total_n:
        j = idx + 1
        while j < total_n and combined[j] == combined[idx]:
            j += 1
        t = j - idx
        if t > 1:
            tie_term += float(t * t * t - t)
        idx = j

    mu_u = 0.5 * n1 * n2
    denom = float(total_n * (total_n - 1))
    var_u = (n1 * n2 / 12.0) * ((total_n + 1.0) - (tie_term / denom if denom > 0 else 0.0))
    if var_u <= 0.0:
        p_val = 1.0
    else:
        z = max(0.0, abs(u_stat - mu_u) - 0.5) / math.sqrt(var_u)
        p_val = min(1.0, max(0.0, math.erfc(z / math.sqrt(2.0))))

    return {
        "n_identified": n1,
        "n_unidentified": n2,
        "cliffs_delta": round(delta, 4),
        "effect_magnitude": mag,
        "mann_whitney_u": round(u_stat, 2),
        "p_value": round(p_val, 8) if p_val >= 1e-6 else float(f"{p_val:.4e}"),
    }


def build_quantile_conversion_curve(
    pairs: list[tuple[float, bool]],
    n_bins: int = 4,
    unit: str = "",
) -> list[dict[str, Any]]:
    """Build quantile-binned ID conversion rate curve from (metric_value, is_identified)."""
    clean = [(float(v), bool(flag)) for v, flag in pairs if v is not None and math.isfinite(v)]
    if len(clean) < 4:
        return []
    clean.sort(key=lambda item: item[0])
    total = len(clean)
    actual_bins = min(n_bins, max(2, total // 2))
    out: list[dict[str, Any]] = []
    for b in range(actual_bins):
        start = (b * total) // actual_bins
        end = ((b + 1) * total) // actual_bins
        chunk = clean[start:end]
        if not chunk:
            continue
        lo = chunk[0][0]
        hi = chunk[-1][0]
        id_cnt = sum(1 for _, flag in chunk if flag)
        suffix = f" {unit}" if unit else ""
        out.append({
            "bin_index": b + 1,
            "lo": round(lo, 4),
            "hi": round(hi, 4),
            "label": f"Q{b + 1} [{lo:.3g}, {hi:.3g}]{suffix}",
            "total_ms2": len(chunk),
            "identified_ms2": id_cnt,
            "id_rate": round(id_cnt / len(chunk), 4),
        })
    return out


# ── Streaming mzML + Binary Spectrum Decoder ─────────────────────────────────

def _local_tag(tag: str) -> str:
    return tag.split("}")[-1] if "}" in tag else tag


def _parse_scan_number(spec_id: str, fallback_index: int) -> int:
    m = _SCAN_RE.search(spec_id or "")
    if m:
        return int(m.group(1))
    m2 = _ALT_SCAN_RE.search(spec_id or "")
    if m2:
        return int(m2.group(1))
    if (spec_id or "").strip().isdigit():
        return int(spec_id.strip())
    return fallback_index + 1


def _normalize_time_to_seconds(val: float, unit_name: Optional[str], unit_acc: Optional[str]) -> float:
    u = (unit_name or "").strip().lower()
    if unit_acc == "UO:0000010" or ("second" in u and "milli" not in u and "micro" not in u):
        return val
    if "millisecond" in u or unit_acc == "UO:0000028":
        return val / 1000.0
    if "hour" in u:
        return val * 3600.0
    # Default in ProteoWizard / Thermo mzML for scan start time is minute (UO:0000031)
    return val * 60.0


def _normalize_iit_to_ms(val: float, unit_name: Optional[str], unit_acc: Optional[str]) -> float:
    u = (unit_name or "").strip().lower()
    if unit_acc == "UO:0000010" or ("second" in u and "milli" not in u and "micro" not in u):
        return val * 1000.0
    if "microsecond" in u or unit_acc == "UO:0000029":
        return val / 1000.0
    return val


def _decode_binary_array(
    b64_text: str,
    is_64bit: bool,
    is_zlib: bool,
) -> tuple[float, ...]:
    if not b64_text or not b64_text.strip():
        return ()
    raw = base64.b64decode(b64_text)
    if is_zlib:
        raw = zlib.decompress(raw)
    if not raw:
        return ()
    typecode = "d" if is_64bit else "f"
    itemsize = 8 if is_64bit else 4
    if len(raw) % itemsize != 0:
        raise ValueError(f"Binary payload length {len(raw)} is not a multiple of {itemsize}")
    if sys.byteorder == "little":
        arr = array.array(typecode)
        arr.frombytes(raw)
        return tuple(float(x) for x in arr)
    count = len(raw) // itemsize
    return tuple(float(x) for x in struct.unpack(f"<{count}{typecode}", raw))


def _compute_pif_from_window(
    win_mzs: tuple[float, ...],
    win_ints: tuple[float, ...],
    ref_mz: Optional[float],
    charge: Optional[int],
) -> tuple[Optional[float], Optional[int]]:
    """Compute Parent Ion Fraction and distinct co-isolated peak count inside isolation window."""
    if not win_mzs or not win_ints or ref_mz is None or ref_mz <= 0:
        return None, None
    tot_int = sum(win_ints)
    if tot_int <= 0:
        return None, 0
    max_int = max(win_ints)
    noise_floor = 0.01 * max_int

    target_int = 0.0
    coiso_count = 0
    if charge and charge > 0:
        step = ISOTOPE_SPACING_DA / float(charge)
        tol = min(0.03, 0.35 * step)
        for mz_i, int_i in zip(win_mzs, win_ints):
            k_nearest = round((mz_i - ref_mz) / step)
            dist = abs(mz_i - (ref_mz + k_nearest * step))
            if dist <= tol:
                target_int += int_i
            elif int_i >= noise_floor:
                coiso_count += 1
    else:
        for mz_i, int_i in zip(win_mzs, win_ints):
            if abs(mz_i - ref_mz) <= 0.03:
                target_int += int_i
            elif int_i >= noise_floor:
                coiso_count += 1

    return round(min(1.0, max(0.0, target_int / tot_int)), 6), coiso_count


def _compute_ms2_fragment_ratios(
    mzs: tuple[float, ...],
    ints: tuple[float, ...],
    precursor_mz: Optional[float],
    target_mz: Optional[float],
    charge: Optional[int],
    activations: list[str],
) -> tuple[Optional[float], Optional[float]]:
    """Compute (residual_precursor_ratio, low_to_high_mz_fragment_ratio) on MS2 spectrum."""
    if not mzs or not ints:
        return None, None
    tot_int = sum(ints)
    if tot_int <= 0:
        return None, None

    anchor_mz = precursor_mz or target_mz
    exclusion_zones: list[tuple[float, float]] = []
    if anchor_mz and anchor_mz > 0:
        lo_c = anchor_mz
        hi_c = anchor_mz
        if target_mz and abs(target_mz - anchor_mz) <= 2.5:
            lo_c = min(anchor_mz, target_mz)
            hi_c = max(anchor_mz, target_mz)
        exclusion_zones.append((lo_c - 1.5, hi_c + 1.5))
        has_etd = any(a.upper() in {"ETD", "ECD", "ETHCD"} for a in activations)
        if has_etd and charge and charge > 1:
            neutral_plus_zh = anchor_mz * charge
            for k in range(1, min(5, charge)):
                z_red = charge - k
                cr_etd = neutral_plus_zh / float(z_red)
                cr_ptr = (neutral_plus_zh - k * PROTON_MASS_DA) / float(z_red)
                exclusion_zones.append((min(cr_etd, cr_ptr) - 1.5, max(cr_etd, cr_ptr) + 1.5))

    residual_int = 0.0
    low_frag_int = 0.0
    high_frag_int = 0.0
    for mz_i, int_i in zip(mzs, ints):
        if int_i <= 0:
            continue
        in_precursor_zone = any(zlo <= mz_i <= zhi for zlo, zhi in exclusion_zones)
        if in_precursor_zone:
            residual_int += int_i
        else:
            if mz_i < 300.0:
                low_frag_int += int_i
            elif mz_i > 500.0:
                high_frag_int += int_i

    res_ratio = round(min(1.0, max(0.0, residual_int / tot_int)), 6) if exclusion_zones else None
    lh_ratio: Optional[float] = None
    if high_frag_int > 0:
        lh_ratio = round(low_frag_int / high_frag_int, 4)
    elif low_frag_int > 0:
        lh_ratio = 99.0
    return res_ratio, lh_ratio


def _stream_parse_mzml(mzml_path: Path) -> dict[str, Any]:
    """Stream-parse an mzML file, extracting MS1/MS2 scan metrics & binary PIF/residual stats."""
    ref_groups: dict[str, list[tuple[str, str, str, str]]] = {}
    instrument_class = "unknown"
    instrument_model: Optional[str] = None
    ms1_count = 0
    ms2_count = 0
    damaged_skipped = 0

    ms1_rts_s: list[float] = []
    ms1_iits_ms: list[float] = []
    ms1_resolutions: list[float] = []
    cycle_times_s: list[float] = []
    ms2_per_cycle: list[int] = []
    current_cycle_ms2 = 0
    seen_first_ms1 = False
    last_ms1_rt_recorded = False

    # Ring buffer of recent MS1 spectra for parent-scan PIF calculation: id -> (mzs, ints)
    ms1_buffer_by_id: OrderedDict[str, tuple[tuple[float, ...], tuple[float, ...]]] = OrderedDict()
    ms1_buffer_by_scan: OrderedDict[int, tuple[tuple[float, ...], tuple[float, ...]]] = OrderedDict()
    last_ms1_id: Optional[str] = None
    last_ms1_scan_num: Optional[int] = None

    ms2_scans: list[ScanRecord] = []
    spectrum_seq_idx = 0

    def _expand_cvs(elem: ET.Element) -> list[tuple[str, str, str, str]]:
        cvs: list[tuple[str, str, str, str]] = []
        for child in elem:
            ctag = _local_tag(child.tag)
            if ctag == "referenceableParamGroupRef":
                ref_id = child.get("ref", "")
                cvs.extend(ref_groups.get(ref_id, ()))
            elif ctag == "cvParam":
                cvs.append((
                    child.get("accession", ""),
                    child.get("name", ""),
                    child.get("value", ""),
                    child.get("unitName", "") or child.get("unitAccession", ""),
                ))
        return cvs

    context = ET.iterparse(str(mzml_path), events=("start", "end"))
    _, root = next(context)

    for event, elem in context:
        if event != "end":
            continue
        ltag = _local_tag(elem.tag)

        if ltag == "referenceableParamGroup":
            gid = elem.get("id", "")
            if gid:
                ref_groups[gid] = [
                    (
                        c.get("accession", ""),
                        c.get("name", ""),
                        c.get("value", ""),
                        c.get("unitName", "") or c.get("unitAccession", ""),
                    )
                    for c in elem.iter()
                    if _local_tag(c.tag) == "cvParam"
                ]

        elif ltag == "instrumentConfiguration":
            for c in elem.iter():
                ctag = _local_tag(c.tag)
                if ctag == "referenceableParamGroupRef":
                    for acc, name, _, _ in ref_groups.get(c.get("ref", ""), ()):
                        if acc in _INSTRUMENT_CV_MODELS and instrument_class == "unknown":
                            instrument_class, instrument_model = _INSTRUMENT_CV_MODELS[acc]
                elif ctag == "cvParam":
                    acc = c.get("accession", "")
                    if acc in _INSTRUMENT_CV_MODELS and instrument_class == "unknown":
                        instrument_class, instrument_model = _INSTRUMENT_CV_MODELS[acc]

        elif ltag == "spectrum":
            spec_id = elem.get("id", "")
            raw_idx = elem.get("index")
            try:
                spec_idx = int(raw_idx) if raw_idx is not None else spectrum_seq_idx
            except ValueError:
                spec_idx = spectrum_seq_idx
            spectrum_seq_idx += 1
            scan_num = _parse_scan_number(spec_id, spec_idx)

            ms_level: Optional[int] = None
            rt_s: Optional[float] = None
            iit_ms: Optional[float] = None
            resolving_power: Optional[float] = None
            filter_string: Optional[str] = None
            tic: float = 0.0

            iso_target: Optional[float] = None
            iso_lower: Optional[float] = None
            iso_upper: Optional[float] = None
            iso_width_direct: Optional[float] = None
            prec_mz: Optional[float] = None
            mono_mz: Optional[float] = None
            prec_charge: Optional[int] = None
            prec_int: Optional[float] = None
            parent_ref: Optional[str] = None
            activations: list[str] = []
            ce_val: Optional[float] = None
            energy_is_nce = False

            # Spectrum-level & scanList-level CV / userParams
            for sub in elem:
                stag = _local_tag(sub.tag)
                if stag in {"cvParam", "referenceableParamGroupRef"}:
                    items = (
                        ref_groups.get(sub.get("ref", ""), ())
                        if stag == "referenceableParamGroupRef"
                        else [(
                            sub.get("accession", ""),
                            sub.get("name", ""),
                            sub.get("value", ""),
                            sub.get("unitName", "") or sub.get("unitAccession", ""),
                        )]
                    )
                    for acc, _nm, val, unit in items:
                        if acc == "MS:1000511":
                            try:
                                ms_level = int(val)
                            except ValueError:
                                pass
                        elif acc == "MS:1000285":
                            try:
                                tic = float(val)
                            except ValueError:
                                pass
                        elif acc in {"MS:1000800", "MS:1000028"} and resolving_power is None:
                            try:
                                resolving_power = float(val)
                            except ValueError:
                                pass

                elif stag == "scanList":
                    for sc in sub.iter():
                        sctag = _local_tag(sc.tag)
                        if sctag == "cvParam":
                            acc = sc.get("accession", "")
                            val = sc.get("value", "")
                            unit = sc.get("unitName", "")
                            uacc = sc.get("unitAccession", "")
                            if acc == "MS:1000016" and rt_s is None:
                                try:
                                    rt_s = _normalize_time_to_seconds(float(val), unit, uacc)
                                except ValueError:
                                    pass
                            elif acc == "MS:1000927" and iit_ms is None:
                                try:
                                    iit_ms = _normalize_iit_to_ms(float(val), unit, uacc)
                                except ValueError:
                                    pass
                            elif acc == "MS:1000512" and filter_string is None:
                                filter_string = val
                            elif acc in {"MS:1000800", "MS:1000028"} and resolving_power is None:
                                try:
                                    resolving_power = float(val)
                                except ValueError:
                                    pass
                        elif sctag == "userParam":
                            uname = (sc.get("name") or "").strip()
                            uval = (sc.get("value") or "").strip()
                            if "monoisotopic m/z" in uname.lower():
                                try:
                                    mv = float(uval)
                                    if mv > 0:
                                        mono_mz = mv
                                except ValueError:
                                    pass
                            elif ("resolution" in uname.lower() or "resolving power" in uname.lower()) and resolving_power is None:
                                try:
                                    rv = float(uval)
                                    if rv > 0:
                                        resolving_power = rv
                                except ValueError:
                                    pass

                elif stag == "precursorList":
                    for prec_el in sub:
                        if _local_tag(prec_el.tag) != "precursor":
                            continue
                        if not parent_ref:
                            parent_ref = prec_el.get("spectrumRef")
                        for pchild in prec_el:
                            pctag = _local_tag(pchild.tag)
                            if pctag == "isolationWindow":
                                for acc, _nm, val, _u in _expand_cvs(pchild):
                                    try:
                                        if acc == "MS:1000827":
                                            iso_target = float(val)
                                        elif acc == "MS:1000828":
                                            iso_lower = float(val)
                                        elif acc == "MS:1000829":
                                            iso_upper = float(val)
                                        elif acc == "MS:1000023":
                                            iso_width_direct = float(val)
                                    except ValueError:
                                        pass
                            elif pctag == "selectedIonList":
                                for si in pchild.iter():
                                    if _local_tag(si.tag) == "cvParam":
                                        acc = si.get("accession", "")
                                        val = si.get("value", "")
                                        try:
                                            if acc == "MS:1000744" and prec_mz is None:
                                                prec_mz = float(val)
                                            elif acc == "MS:1000041" and prec_charge is None:
                                                prec_charge = int(float(val))
                                            elif acc == "MS:1000042" and prec_int is None:
                                                prec_int = float(val)
                                        except ValueError:
                                            pass
                            elif pctag == "activation":
                                for acc, _nm, val, unit in _expand_cvs(pchild):
                                    if acc in _ACTIVATION_CV_MAP:
                                        act_name = _ACTIVATION_CV_MAP[acc]
                                        if act_name not in activations:
                                            activations.append(act_name)
                                    elif acc in {"MS:1000045", "MS:1000138", "MS:1000509"} and ce_val is None:
                                        try:
                                            ce_val = float(val)
                                            if acc == "MS:1000138" or "percent" in (unit or "").lower():
                                                energy_is_nce = True
                                        except ValueError:
                                            pass

            # Parse filter_string hints (FTMS, @r60000, @hcd28.00, @cid35.00, @etd...)
            if filter_string:
                if instrument_class == "unknown" and "FTMS" in filter_string.upper():
                    instrument_class = "orbitrap"
                if resolving_power is None:
                    m_res = _FILTER_RES_RE.search(filter_string)
                    if m_res:
                        resolving_power = float(m_res.group(1))
                for m_act in _FILTER_ACT_RE.finditer(filter_string):
                    raw_act = m_act.group(1).upper()
                    norm_act = "EThcD" if raw_act == "ETHCD" else raw_act
                    if norm_act not in activations:
                        activations.append(norm_act)
                    if m_act.group(2) is not None and (ce_val is None or norm_act == "HCD"):
                        try:
                            ce_val = float(m_act.group(2))
                            if "FTMS" in filter_string.upper() and norm_act in {"HCD", "CID"}:
                                energy_is_nce = True
                        except ValueError:
                            pass

            # Decode binary m/z and intensity arrays
            mz_vals: tuple[float, ...] = ()
            int_vals: tuple[float, ...] = ()
            decode_failed = False
            bda_list = next((s for s in elem if _local_tag(s.tag) == "binaryDataArrayList"), None)
            if bda_list is not None:
                for bda in bda_list:
                    if _local_tag(bda.tag) != "binaryDataArray":
                        continue
                    b_cvs = _expand_cvs(bda)
                    accs = {a for a, _, _, _ in b_cvs}
                    is_mz = "MS:1000514" in accs
                    is_int = "MS:1000515" in accs
                    if not (is_mz or is_int):
                        continue
                    is_64 = "MS:1000523" in accs or "MS:1000521" not in accs
                    is_zlib = "MS:1000574" in accs
                    bin_el = next((c for c in bda if _local_tag(c.tag) == "binary"), None)
                    b_txt = (bin_el.text or "") if bin_el is not None else ""
                    try:
                        decoded = _decode_binary_array(b_txt, is_64bit=is_64, is_zlib=is_zlib)
                        if is_mz:
                            mz_vals = decoded
                        else:
                            int_vals = decoded
                    except Exception:
                        decode_failed = True
                        break

            if decode_failed:
                damaged_skipped += 1
                mz_vals = ()
                int_vals = ()

            rt_recorded = rt_s is not None
            if rt_s is None:
                rt_s = 0.0

            if ms_level == 1:
                ms1_count += 1
                if seen_first_ms1:
                    if rt_recorded and last_ms1_rt_recorded:
                        dt = rt_s - ms1_rts_s[-1]
                        if dt >= 0:
                            cycle_times_s.append(dt)
                    ms2_per_cycle.append(current_cycle_ms2)
                seen_first_ms1 = True
                last_ms1_rt_recorded = rt_recorded
                current_cycle_ms2 = 0
                ms1_rts_s.append(rt_s)
                if iit_ms is not None:
                    ms1_iits_ms.append(iit_ms)
                if resolving_power is not None:
                    ms1_resolutions.append(resolving_power)

                if mz_vals and int_vals and len(mz_vals) == len(int_vals):
                    if spec_id:
                        ms1_buffer_by_id[spec_id] = (mz_vals, int_vals)
                        if len(ms1_buffer_by_id) > 32:
                            ms1_buffer_by_id.popitem(last=False)
                    ms1_buffer_by_scan[scan_num] = (mz_vals, int_vals)
                    if len(ms1_buffer_by_scan) > 32:
                        ms1_buffer_by_scan.popitem(last=False)
                    last_ms1_id = spec_id
                    last_ms1_scan_num = scan_num

            elif ms_level == 2:
                ms2_count += 1
                if seen_first_ms1:
                    current_cycle_ms2 += 1

                iso_width: Optional[float] = None
                if iso_lower is not None and iso_upper is not None:
                    iso_width = round(iso_lower + iso_upper, 4)
                elif iso_width_direct is not None:
                    iso_width = round(iso_width_direct, 4)
                    iso_lower = iso_width / 2.0
                    iso_upper = iso_width / 2.0

                center_mz = iso_target or prec_mz or mono_mz
                parent_pair: Optional[tuple[tuple[float, ...], tuple[float, ...]]] = None
                if parent_ref and parent_ref in ms1_buffer_by_id:
                    parent_pair = ms1_buffer_by_id[parent_ref]
                elif parent_ref:
                    pscan = _parse_scan_number(parent_ref, -1)
                    if pscan in ms1_buffer_by_scan:
                        parent_pair = ms1_buffer_by_scan[pscan]
                if parent_pair is None and last_ms1_scan_num is not None:
                    parent_pair = ms1_buffer_by_scan.get(last_ms1_scan_num)

                win_mzs: tuple[float, ...] = ()
                win_ints: tuple[float, ...] = ()
                pif_val: Optional[float] = None
                coiso_cnt: Optional[int] = None
                if (
                    parent_pair is not None
                    and center_mz is not None
                    and iso_lower is not None
                    and iso_upper is not None
                ):
                    pmzs, pints = parent_pair
                    w_lo = center_mz - iso_lower
                    w_hi = center_mz + iso_upper
                    i_lo = bisect_left(pmzs, w_lo)
                    i_hi = bisect_right(pmzs, w_hi)
                    sub_pairs = [(pmzs[k], pints[k]) for k in range(i_lo, i_hi) if pints[k] > 0]
                    if sub_pairs:
                        win_mzs = tuple(p[0] for p in sub_pairs)
                        win_ints = tuple(p[1] for p in sub_pairs)
                        ref_mz = mono_mz or prec_mz or center_mz
                        pif_val, coiso_cnt = _compute_pif_from_window(
                            win_mzs, win_ints, ref_mz=ref_mz, charge=prec_charge,
                        )

                raw_pk_cnt = sum(1 for v in int_vals if v > 0) if int_vals else 0
                if tic <= 0 and int_vals:
                    tic = float(sum(int_vals))
                res_ratio, lh_ratio = _compute_ms2_fragment_ratios(
                    mz_vals,
                    int_vals,
                    precursor_mz=mono_mz or prec_mz,
                    target_mz=iso_target,
                    charge=prec_charge,
                    activations=activations,
                )

                ms2_scans.append(ScanRecord(
                    scan_num=scan_num,
                    scan_id=spec_id,
                    spectrum_index=spec_idx,
                    rt_s=round(rt_s, 4),
                    rt_min=round(rt_s / 60.0, 5),
                    ion_injection_time_ms=round(iit_ms, 4) if iit_ms is not None else None,
                    resolving_power=resolving_power,
                    filter_string=filter_string,
                    activation_methods=activations or ["UNKNOWN"],
                    collision_energy=ce_val,
                    energy_is_nce=energy_is_nce,
                    isolation_target_mz=iso_target,
                    isolation_lower_offset=iso_lower,
                    isolation_upper_offset=iso_upper,
                    isolation_width_mz=iso_width,
                    precursor_mz=prec_mz,
                    monoisotopic_mz=mono_mz,
                    precursor_charge=prec_charge,
                    precursor_intensity=prec_int,
                    parent_scan_id=parent_ref or last_ms1_id,
                    pif=pif_val,
                    coisolated_peaks=coiso_cnt,
                    raw_peak_count=raw_pk_cnt,
                    total_ion_current=round(tic, 2),
                    residual_precursor_ratio=res_ratio,
                    low_to_high_mz_ratio=lh_ratio,
                    _ms1_win_mzs=win_mzs,
                    _ms1_win_ints=win_ints,
                ))

            elem.clear()
            # Prune completed spectrum children from root to keep streaming memory O(1)
            if len(root) > 64:
                for child in list(root):
                    if _local_tag(child.tag) == "spectrum":
                        root.remove(child)

    if seen_first_ms1 and current_cycle_ms2 > 0 and not ms2_per_cycle:
        ms2_per_cycle.append(current_cycle_ms2)

    all_rts_min = [r / 60.0 for r in ms1_rts_s] + [s.rt_min for s in ms2_scans]
    gradient_span_min = (
        round(max(all_rts_min) - min(all_rts_min), 3)
        if len(all_rts_min) >= 2
        else 0.0
    )

    return {
        "instrument_class": instrument_class,
        "instrument_model": instrument_model,
        "ms1_count": ms1_count,
        "ms2_count": ms2_count,
        "damaged_spectra_skipped": damaged_skipped,
        "ms1_rts_s": ms1_rts_s,
        "ms1_iits_ms": ms1_iits_ms,
        "ms1_resolutions": ms1_resolutions,
        "cycle_times_s": cycle_times_s,
        "ms2_per_cycle": ms2_per_cycle,
        "gradient_span_min": gradient_span_min,
        "ms2_scans": ms2_scans,
    }


# ── Downstream File Auto-Discovery & Parsers ─────────────────────────────────

def _auto_discover_downstream_files(
    mzml_path: Path,
    run_dir: Optional[Path],
) -> dict[str, Optional[Path]]:
    search_roots: list[Path] = []
    if run_dir is not None and run_dir.is_dir():
        search_roots.append(run_dir)
    if mzml_path.parent.is_dir() and mzml_path.parent not in search_roots:
        search_roots.append(mzml_path.parent)

    candidate_files: list[Path] = []
    seen_dirs: set[Path] = set()
    for root in search_roots:
        stack = [(root, 0)]
        while stack:
            curr, depth = stack.pop()
            if curr in seen_dirs:
                continue
            seen_dirs.add(curr)
            try:
                entries = sorted(curr.iterdir())
            except OSError:
                continue
            for entry in entries:
                if entry.is_file():
                    candidate_files.append(entry)
                elif entry.is_dir() and depth < 2 and not entry.name.startswith("."):
                    stack.append((entry, depth + 1))

    stem = mzml_path.stem.lower()

    def _pick(predicate) -> Optional[Path]:
        return next((p for p in candidate_files if predicate(p.name.lower())), None)

    msalign = _pick(lambda n: n == f"{stem}_ms2.msalign")
    ms2_feat = _pick(lambda n: n == f"{stem}_ms2.feature")
    ms1_feat = _pick(lambda n: n == f"{stem}_ms1.feature")
    prsm_prefixes = (f"{stem}_toppic_prsm", f"{stem}_ms2_toppic_prsm")
    proteoform_prefixes = (f"{stem}_toppic_proteoform", f"{stem}_ms2_toppic_proteoform")
    prsm_full = _pick(
        lambda n: n.startswith(prsm_prefixes)
        and n.endswith(".tsv")
        and not n.endswith("_single.tsv")
    )
    prsm_any = prsm_full or _pick(
        lambda n: n.startswith(prsm_prefixes) and n.endswith(".tsv")
    )
    proteoform = _pick(
        lambda n: n.startswith(proteoform_prefixes) and n.endswith("_single.tsv")
    ) or _pick(
        lambda n: n.startswith(proteoform_prefixes) and n.endswith(".tsv")
    )
    psm_tsv = _pick(
        lambda n: n in {f"{stem}_psm.tsv", f"{stem}_report.tsv"},
    )

    return {
        "msalign": msalign,
        "ms2_feature": ms2_feat,
        "ms1_feature": ms1_feat,
        "prsm_tsv": prsm_any,
        "proteoform_tsv": proteoform,
        "psm_tsv": psm_tsv,
    }


def _parse_int_scans(raw_scans: str) -> list[int]:
    if not raw_scans:
        return []
    return [int(tok) for tok in re.findall(r"\d+", str(raw_scans))]


def _parse_msalign_blocks(path: Path) -> dict[str, Any]:
    """Parse tool:topfd/tool:flashdeconv *_ms2.msalign blocks keyed by scan_num and SPECTRUM_ID."""
    by_scan: dict[int, dict[str, Any]] = {}
    by_spec_id: dict[int, dict[str, Any]] = {}
    header_params: dict[str, Any] = {}
    in_block = False
    fields: dict[str, str] = {}
    peak_count = 0

    with open(path, encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not in_block and line.startswith("#") and ":" in line:
                k, _, v = line.lstrip("#").partition(":")
                header_params[k.strip()] = v.strip()
                continue
            if line == "BEGIN IONS":
                in_block = True
                fields = {}
                peak_count = 0
                continue
            if line == "END IONS":
                in_block = False
                scans = _parse_int_scans(fields.get("SCANS", ""))
                try:
                    spec_id = int(fields["SPECTRUM_ID"]) if "SPECTRUM_ID" in fields else None
                except ValueError:
                    spec_id = None
                try:
                    prec_mass = float(fields["PRECURSOR_MASS"]) if "PRECURSOR_MASS" in fields else None
                except ValueError:
                    prec_mass = None
                try:
                    prec_charge = int(float(fields["PRECURSOR_CHARGE"])) if "PRECURSOR_CHARGE" in fields else None
                except ValueError:
                    prec_charge = None
                try:
                    feat_id = int(fields["PRECURSOR_FEATURE_ID"]) if "PRECURSOR_FEATURE_ID" in fields else None
                    if feat_id is not None and feat_id < 0:
                        feat_id = None
                except ValueError:
                    feat_id = None
                rec = {
                    "spectrum_id": spec_id,
                    "scans": scans,
                    "deconv_peaks": peak_count,
                    "precursor_mass_da": prec_mass,
                    "precursor_charge": prec_charge,
                    "feature_id": feat_id,
                }
                for sc in scans:
                    by_scan[sc] = rec
                if spec_id is not None:
                    by_spec_id[spec_id] = rec
                continue
            if in_block:
                if "=" in line:
                    k, _, v = line.partition("=")
                    fields[k.strip()] = v.strip()
                elif line and (line[0].isdigit() or line[0] == "."):
                    peak_count += 1

    return {"by_scan": by_scan, "by_spec_id": by_spec_id, "header_params": header_params}


def _detect_time_scale_to_seconds(sample_times: list[float], mzml_max_rt_s: float) -> float:
    """Determine whether feature table time values are in minutes (scale=60) or seconds (scale=1)."""
    pos = [t for t in sample_times if t > 0]
    if not pos:
        return 60.0
    max_feat_t = max(pos)
    if mzml_max_rt_s <= 0:
        return 60.0 if max_feat_t <= 300.0 else 1.0
    mzml_max_min = mzml_max_rt_s / 60.0
    err_if_min = abs(max_feat_t - mzml_max_min) / max(1.0, mzml_max_min)
    err_if_sec = abs(max_feat_t - mzml_max_rt_s) / max(1.0, mzml_max_rt_s)
    return 60.0 if err_if_min <= err_if_sec else 1.0


def _parse_ms2_feature_table(path: Path, mzml_max_rt_s: float) -> dict[str, Any]:
    rows_raw: list[dict[str, str]] = []
    sample_times: list[float] = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            rows_raw.append(row)
            t_str = (
                row.get("Fraction_feature_apex_time")
                or row.get("Fraction_feature_time_apex")
                or row.get("Apex_time")
                or ""
            )
            try:
                sample_times.append(float(t_str))
            except ValueError:
                pass

    scale = _detect_time_scale_to_seconds(sample_times, mzml_max_rt_s)
    by_scan: dict[int, list[dict[str, Any]]] = defaultdict(list)
    by_spec_id: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for row in rows_raw:
        try:
            score = float(row.get("Fraction_feature_score") or "1.0")
        except ValueError:
            score = 1.0
        if score == -1000.0:
            continue
        scans = _parse_int_scans(row.get("Scans") or row.get("Scan") or "")
        try:
            spec_id = int(row["Spectrum_ID"]) if row.get("Spectrum_ID") not in (None, "") else None
        except ValueError:
            spec_id = None
        try:
            fid = int(row.get("Fraction_feature_ID") or row.get("Feature_ID") or "-1")
            if fid < 0:
                fid = None
        except ValueError:
            fid = None
        try:
            apex_t = float(
                row.get("Fraction_feature_apex_time")
                or row.get("Fraction_feature_time_apex")
                or row.get("Apex_time")
                or "0"
            )
            apex_s = apex_t * scale if apex_t > 0 else None
        except ValueError:
            apex_s = None
        try:
            mass = float(row.get("Precursor_neutral_monoisotopic_mass") or row.get("Mass") or "0")
            mass = mass if mass > 0 else None
        except ValueError:
            mass = None
        try:
            charge = int(float(row.get("Precursor_charge") or row.get("Charge") or "0"))
            charge = charge if charge > 0 else None
        except ValueError:
            charge = None

        entry = {
            "feature_id": fid,
            "apex_rt_s": apex_s,
            "mass_da": mass,
            "charge": charge,
            "score": score,
        }
        for sc in scans:
            by_scan[sc].append(entry)
        if spec_id is not None:
            by_spec_id[spec_id].append(entry)

    return {"by_scan": dict(by_scan), "by_spec_id": dict(by_spec_id)}


def _parse_ms1_feature_table(path: Path, mzml_max_rt_s: float) -> list[dict[str, Any]]:
    raw_rows: list[dict[str, str]] = []
    sample_times: list[float] = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            raw_rows.append(row)
            t_str = (
                row.get("Max_time")
                or row.get("Time_end")
                or row.get("Apex_time")
                or row.get("rtEnd")
                or ""
            )
            try:
                sample_times.append(float(t_str))
            except ValueError:
                pass

    scale = _detect_time_scale_to_seconds(sample_times, mzml_max_rt_s)
    features: list[dict[str, Any]] = []
    for idx, row in enumerate(raw_rows):
        try:
            fid = int(row.get("Feature_ID") or row.get("FeatureID") or idx)
        except ValueError:
            fid = idx
        try:
            t_start = float(row.get("Min_time") or row.get("Time_start") or row.get("rtStart") or "0") * scale
            t_end = float(row.get("Max_time") or row.get("Time_end") or row.get("rtEnd") or "0") * scale
        except ValueError:
            t_start, t_end = 0.0, 0.0
        try:
            t_apex_raw = row.get("Apex_time") or row.get("Time_apex") or row.get("rtApex")
            t_apex = float(t_apex_raw) * scale if t_apex_raw not in (None, "") else 0.5 * (t_start + t_end)
        except ValueError:
            t_apex = 0.5 * (t_start + t_end)
        try:
            fwhm_raw = row.get("FWHM") or row.get("fwhm")
            fwhm_s = float(fwhm_raw) * (scale if float(fwhm_raw) < 10.0 and scale == 60.0 else 1.0) if fwhm_raw else None
        except ValueError:
            fwhm_s = None
        try:
            intensity = float(row.get("Intensity") or row.get("Apex_intensity") or "0")
        except ValueError:
            intensity = 0.0
        try:
            mass = float(row.get("Mass") or row.get("Monoisotopic_mass") or "0")
        except ValueError:
            mass = 0.0

        span_s = max(0.0, t_end - t_start)
        features.append({
            "feature_id": fid,
            "mass_da": mass,
            "intensity": intensity,
            "start_s": t_start,
            "end_s": t_end,
            "apex_s": t_apex,
            "span_s": span_s,
            "fwhm_s": fwhm_s if fwhm_s is not None else round(0.5 * span_s, 3),
        })
    return features


def _parse_toppic_prsm_table(path: Path, default_fdr: float = 0.01) -> dict[str, Any]:
    """Parse tool:toppic *_toppic_prsm*.tsv, supporting parameter block or plain TSV headers."""
    cutoff_type = "FDR"
    cutoff_val = default_fdr
    header_cols: Optional[list[str]] = None
    toppic_params: dict[str, Any] = {}

    with open(path, encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            line = raw_line.rstrip("\n")
            if not line.strip():
                continue
            if line.startswith("Data file name\t") or ({"Scan(s)", "Scans", "Spectrum ID"} & set(line.split("\t"))):
                header_cols = line.split("\t")
                break
            if ":" in line and not line.startswith("*"):
                k, _, v = line.partition(":")
                key, val = k.strip(), v.strip()
                toppic_params[key] = val
                if key == "Spectrum-level cutoff type":
                    cutoff_type = "EVALUE" if val.upper() == "EVALUE" else "FDR"
                elif key == "Spectrum-level cutoff value":
                    try:
                        cutoff_val = float(val)
                    except ValueError:
                        pass

        if not header_cols or not ({"Scan(s)", "Scans"} & set(header_cols)):
            raise ValueError("结果表缺少可识别的扫描列")
        if "Spectrum-level Q-value" not in header_cols:
            raise ValueError("结果表缺少 Q 值列")

        by_scan: dict[int, dict[str, Any]] = {}
        by_spec_id: dict[int, dict[str, Any]] = {}
        pass_count = 0

        reader = csv.DictReader(fh, fieldnames=header_cols, delimiter="\t")
        for row in reader:
            q_num: Optional[float] = None
            if "Spectrum-level Q-value" in header_cols:
                q_num = _validated_q_value(row.get("Spectrum-level Q-value"))
            acc = (row.get("Protein accession") or "").strip()
            if acc.startswith("DECOY_"):
                continue
            try:
                eval_num = float(row.get("E-value") or "1.0")
            except ValueError:
                eval_num = 1.0
            if cutoff_type == "EVALUE":
                passed = eval_num <= cutoff_val
            elif q_num is not None:
                passed = q_num <= cutoff_val
            else:
                passed = eval_num <= cutoff_val

            if not passed:
                continue
            pass_count += 1

            scans = _parse_int_scans(row.get("Scan(s)") or row.get("Scans") or "")
            try:
                spec_id = int(row["Spectrum ID"]) if row.get("Spectrum ID") not in (None, "") else None
            except ValueError:
                spec_id = None
            try:
                matched_frag = int(float(row.get("# Matched fragments") or row.get("# Matched masses") or "0"))
            except ValueError:
                matched_frag = None
            try:
                n_masses = int(float(row.get("# Masses") or "0"))
            except ValueError:
                n_masses = None
            try:
                feat_id = int(row.get("Feature ID") or "-1")
                if feat_id < 0:
                    feat_id = None
            except ValueError:
                feat_id = None
            try:
                unexp_cnt = int(row.get("# Unexpected modifications") or "0")
            except ValueError:
                unexp_cnt = 0

            # Mass error & ±1.00235 Da isotope step decomposition
            explicit_ppm_str = row.get("Mass error (ppm)") or row.get("mass_error_ppm") or row.get("PrecursorError(ppm)")
            ppm_err: Optional[float] = None
            iso_step = 0
            try:
                prec_m = float(row.get("Precursor mass") or "0")
            except ValueError:
                prec_m = 0.0
            try:
                adj_m = float(row.get("Adjusted precursor mass") or row.get("Proteoform mass") or "0")
            except ValueError:
                adj_m = 0.0

            if explicit_ppm_str not in (None, "", "-"):
                try:
                    ppm_err = float(explicit_ppm_str)
                except ValueError:
                    pass

            if prec_m > 0 and adj_m > 0:
                diff_da = prec_m - adj_m  # observed - theoretical/adjusted
                k_cand = round(diff_da / ISOTOPE_SPACING_DA)
                resid_da = diff_da - k_cand * ISOTOPE_SPACING_DA
                if abs(k_cand) in {1, 2, 3} and abs(resid_da) <= 0.18:
                    iso_step = int(k_cand)
                    if ppm_err is None and unexp_cnt == 0:
                        ppm_err = (resid_da / prec_m) * 1e6
                elif abs(diff_da) <= 0.50 and ppm_err is None and unexp_cnt == 0:
                    ppm_err = (diff_da / prec_m) * 1e6

            # Also check Unexpected modifications string for ±1.002 Da shifts disguised as PTMs
            unexp_str = row.get("Unexpected modifications") or ""
            if iso_step == 0 and unexp_str and unexp_str != "-":
                for m_sh in _SHIFT_NUM_RE.finditer(unexp_str.split(":")[0]):
                    try:
                        sv = float(m_sh.group(1))
                        k_sh = round(sv / ISOTOPE_SPACING_DA)
                        if abs(k_sh) in {1, 2} and abs(sv - k_sh * ISOTOPE_SPACING_DA) <= 0.08:
                            iso_step = int(k_sh)
                            break
                    except ValueError:
                        pass

            rec = {
                "scans": scans,
                "spectrum_id": spec_id,
                "feature_id": feat_id,
                "precursor_mass_da": prec_m if prec_m > 0 else None,
                "q_value": q_num,
                "e_value": eval_num,
                "matched_fragments": matched_frag,
                "deconv_masses": n_masses,
                "mass_error_ppm": round(ppm_err, 4) if ppm_err is not None else None,
                "isotope_step_error": iso_step,
                "unexpected_mod_count": unexp_cnt,
                "protein_accession": acc,
            }
            for sc in scans:
                if sc not in by_scan or eval_num < (by_scan[sc].get("e_value") or 1.0):
                    by_scan[sc] = rec
            if spec_id is not None:
                if spec_id not in by_spec_id or eval_num < (by_spec_id[spec_id].get("e_value") or 1.0):
                    by_spec_id[spec_id] = rec

    return {
        "by_scan": by_scan,
        "by_spec_id": by_spec_id,
        "params": toppic_params,
        "pass_count": pass_count,
    }


def _validated_q_value(raw: Optional[str]) -> float:
    try:
        value = float(raw or "")
    except ValueError as exc:
        raise ValueError("Q 值无法解析") from exc
    if not math.isfinite(value):
        raise ValueError("Q 值无法解析")
    return value


def _parse_bottom_up_psm_table(path: Path, fdr_cutoff: float = 0.01) -> dict[int, dict[str, Any]]:
    """Parse Bottom-Up psm.tsv / report.tsv (tool:sage / tool:percolator) keyed by scan number."""
    by_scan: dict[int, dict[str, Any]] = {}
    with open(path, encoding="utf-8", errors="replace") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        columns = set(reader.fieldnames or [])
        if not columns.intersection({"Scan", "scan", "scannr", "scan_num", "Scan Number", "Spectrum"}):
            raise ValueError("结果表缺少可识别的扫描列")
        if not columns.intersection({"Q-value", "q-value", "spectrum_q", " QValue"}):
            raise ValueError("结果表缺少 Q 值列")
        for row in reader:
            q_str = row.get("Q-value") or row.get("q-value") or row.get("spectrum_q") or row.get(" QValue")
            q_val = _validated_q_value(q_str)
            prot = (row.get("Protein") or row.get("Proteins") or "").strip()
            is_decoy = (
                prot.startswith("rev_")
                or prot.startswith("DECOY_")
                or str(row.get("Is Decoy") or "").strip().lower() == "true"
                or str(row.get("Label") or "1").strip() == "-1"
            )
            if is_decoy:
                continue

            if q_val > fdr_cutoff:
                continue

            scan_num: Optional[int] = None
            for col in ("Scan", "scan", "scannr", "scan_num", "Scan Number"):
                if row.get(col):
                    nums = _parse_int_scans(row[col])
                    if nums:
                        scan_num = nums[0]
                        break
            if scan_num is None and row.get("Spectrum"):
                m = _BU_SPECTRUM_SCAN_RE.search(row["Spectrum"].strip())
                if m:
                    scan_num = int(m.group(1))
                else:
                    nums = _parse_int_scans(row["Spectrum"])
                    if nums:
                        scan_num = nums[-1]
            if scan_num is None:
                continue

            ppm_err: Optional[float] = None
            iso_step = 0
            for pcol in ("Mass Error (ppm)", "mass_error_ppm", "ppm", "Calibrated Mass Error (ppm)"):
                if row.get(pcol) not in (None, ""):
                    try:
                        ppm_err = float(row[pcol])
                        break
                    except ValueError:
                        pass

            obs_m = 0.0
            for mcol in ("Calibrated Observed Mass", "Observed Mass", "ExpMass", "expmass"):
                if row.get(mcol):
                    try:
                        obs_m = float(row[mcol])
                        break
                    except ValueError:
                        pass
            if row.get("Delta Mass") not in (None, ""):
                try:
                    dm = float(row["Delta Mass"])
                    k_iso = round(dm / ISOTOPE_SPACING_DA)
                    resid = dm - k_iso * ISOTOPE_SPACING_DA
                    if abs(k_iso) in {1, 2} and abs(resid) <= 0.10:
                        iso_step = int(k_iso)
                    if ppm_err is None and obs_m > 0 and abs(resid) <= 0.25:
                        ppm_err = (resid / obs_m) * 1e6
                except ValueError:
                    pass

            matched_ions: Optional[int] = None
            if row.get("Number of Matched Ions") or row.get("matched_peaks"):
                try:
                    matched_ions = int(float(row.get("Number of Matched Ions") or row.get("matched_peaks") or "0"))
                except ValueError:
                    pass

            by_scan[scan_num] = {
                "q_value": q_val,
                "precursor_mass_da": obs_m if obs_m > 0 else None,
                "matched_fragments": matched_ions,
                "mass_error_ppm": round(ppm_err, 4) if ppm_err is not None else None,
                "isotope_step_error": iso_step,
                "protein_accession": prot,
            }
    return by_scan


# ── Method Parameter Cross-Check ─────────────────────────────────────────────

def _validate_method_params(
    method_params: Optional[dict[str, Any]],
    observed: dict[str, Any],
) -> dict[str, Any]:
    provided = dict(method_params or {})
    mismatches: list[dict[str, Any]] = []

    def _check_numeric(key: str, obs_val: Optional[float], rel_tol: float, label: str, unit: str = "") -> None:
        if key not in provided or provided[key] is None or obs_val is None:
            return
        try:
            decl = float(provided[key])
        except (TypeError, ValueError):
            return
        if decl <= 0:
            return
        rel_diff = abs(obs_val - decl) / decl
        if rel_diff > rel_tol:
            suf = f" {unit}" if unit else ""
            mismatches.append({
                "parameter": key,
                "label": label,
                "declared": decl,
                "observed": round(obs_val, 4),
                "detail": (
                    f"Declared {label}={decl:g}{suf}, whereas .mzML scan headers show "
                    f"{obs_val:.4g}{suf} ({rel_diff * 100:.1f}% discrepancy)."
                ),
            })

    _check_numeric("ms1_resolution", observed.get("ms1_resolution_median"), 0.10, "MS1 Resolving Power")
    _check_numeric("ms2_resolution", observed.get("ms2_resolution_median"), 0.10, "MS2 Resolving Power")
    _check_numeric("isolation_width_mz", observed.get("isolation_width_mz_median"), 0.12, "MS2 Isolation Width", "m/z")
    _check_numeric("hcd_nce", observed.get("collision_energy_median"), 0.10, "HCD Collision Energy")

    if "ms2_max_it_ms" in provided and provided["ms2_max_it_ms"] is not None and observed.get("ms2_iit_max_ms") is not None:
        try:
            decl_it = float(provided["ms2_max_it_ms"])
            obs_max_it = float(observed["ms2_iit_max_ms"])
            obs_p90_it = float(observed.get("ms2_iit_p90_ms") or obs_max_it)
            # Flag if observed IIT exceeds declared Max IT by >8%, OR if IIT hits a lower flat plateau
            if obs_max_it > decl_it * 1.08:
                mismatches.append({
                    "parameter": "ms2_max_it_ms",
                    "label": "MS2 Max Injection Time",
                    "declared": decl_it,
                    "observed": round(obs_max_it, 3),
                    "detail": (
                        f"Declared MS2 Max IT={decl_it:g} ms, but .mzML recorded IIT up to "
                        f"{obs_max_it:.2f} ms — actual instrument method used a higher ceiling."
                    ),
                })
            elif decl_it >= 1.25 * obs_max_it and obs_max_it > 0 and abs(obs_max_it - obs_p90_it) <= max(1.0, 0.03 * obs_max_it):
                mismatches.append({
                    "parameter": "ms2_max_it_ms",
                    "label": "MS2 Max Injection Time",
                    "declared": decl_it,
                    "observed": round(obs_max_it, 3),
                    "detail": (
                        f"Declared MS2 Max IT={decl_it:g} ms, yet observed MS2 IIT plateaus hard at "
                        f"{obs_max_it:.2f} ms (p90={obs_p90_it:.2f} ms) — actual method capped Max IT near {obs_max_it:.0f} ms."
                    ),
                })
        except (TypeError, ValueError):
            pass

    return {
        "provided_params": provided,
        "observed_params": observed,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
    }


# ── Main Diagnosis Engine ────────────────────────────────────────────────────

def diagnose_ms_acquisition(
    mzml_path: str | Path,
    *,
    run_dir: str | Path | None = None,
    msalign_path: str | Path | None = None,
    ms2_feature_path: str | Path | None = None,
    ms1_feature_path: str | Path | None = None,
    prsm_tsv_path: str | Path | None = None,
    proteoform_tsv_path: str | Path | None = None,
    psm_tsv_path: str | Path | None = None,
    method_params: Optional[dict[str, Any]] = None,
    fdr_cutoff: float = 0.01,
    min_deconv_fragments: int = 5,
    auto_discover: bool = True,
) -> MsAcquisitionDiagnosis:
    """Perform scan-level & cross-table statistical diagnosis of MS acquisition parameters."""
    mzml_p = Path(mzml_path)
    if not mzml_p.is_file():
        raise MzmlNotFoundError(
            "MZML_NOT_FOUND",
            f"mzML file not found: {mzml_p}",
            "Check --mzml path and pass an existing .mzML file.",
            field="mzml",
        )

    explicit_inputs = {
        "msalign": msalign_path,
        "ms2_feature": ms2_feature_path,
        "ms1_feature": ms1_feature_path,
        "prsm_tsv": prsm_tsv_path,
        "proteoform_tsv": proteoform_tsv_path,
        "psm_tsv": psm_tsv_path,
    }
    for label, value in explicit_inputs.items():
        if value is not None and not Path(value).is_file():
            raise ResultTableUnreadableError(
                "RESULT_TABLE_UNREADABLE",
                f"Specified {label} input file not found: {value}",
                f"Pass an existing file to --{label.replace('_', '-')}.",
                field=label,
            )

    try:
        mzml_data = _stream_parse_mzml(mzml_p)
    except Exception as exc:
        raise MzmlUnreadableError(
            "MZML_UNREADABLE",
            f"Failed to parse mzML {mzml_p.name}: {exc}",
            "Verify that the mzML file is well-formed XML.",
            field="mzml",
        ) from exc

    if mzml_data["ms2_count"] == 0:
        raise NoMs2ScansError(
            "NO_MS2_SCANS",
            f"No MS2 scans found in {mzml_p.name}.",
            "Provide an mzML run containing MS2 spectra.",
            field="mzml",
        )

    auto = (
        _auto_discover_downstream_files(mzml_p, Path(run_dir) if run_dir else None)
        if auto_discover
        else {}
    )

    def _resolve_opt(explicit: str | Path | None, key: str) -> Optional[Path]:
        if explicit is not None:
            return Path(explicit)
        return auto.get(key)

    p_msalign = _resolve_opt(msalign_path, "msalign")
    p_ms2_feat = _resolve_opt(ms2_feature_path, "ms2_feature")
    p_ms1_feat = _resolve_opt(ms1_feature_path, "ms1_feature")
    p_prsm = _resolve_opt(prsm_tsv_path, "prsm_tsv")
    p_pf = _resolve_opt(proteoform_tsv_path, "proteoform_tsv")
    p_psm = _resolve_opt(psm_tsv_path, "psm_tsv")

    discovered_files = {
        "mzml": str(mzml_p),
        "msalign": str(p_msalign) if p_msalign else None,
        "ms2_feature": str(p_ms2_feat) if p_ms2_feat else None,
        "ms1_feature": str(p_ms1_feat) if p_ms1_feat else None,
        "prsm_tsv": str(p_prsm) if p_prsm else None,
        "proteoform_tsv": str(p_pf) if p_pf else None,
        "psm_tsv": str(p_psm) if p_psm else None,
    }

    ms2_scans: list[ScanRecord] = mzml_data["ms2_scans"]
    mzml_max_rt_s = max(
        ([max(mzml_data["ms1_rts_s"])] if mzml_data["ms1_rts_s"] else [])
        + ([max(s.rt_s for s in ms2_scans)] if ms2_scans else [0.0])
    )

    msalign_info, ms2_feat_info, ms1_features, prsm_info, bu_psm_by_scan, id_error = load_downstream_tables(
        {
            "msalign": p_msalign,
            "ms2_feature": p_ms2_feat,
            "ms1_feature": p_ms1_feat,
            "prsm_tsv": p_prsm,
            "proteoform_tsv": p_pf,
            "psm_tsv": p_psm,
        },
        {k: (v is not None) for k, v in explicit_inputs.items()},
        mzml_max_rt_s,
        fdr_cutoff,
        {
            "msalign": _parse_msalign_blocks,
            "ms2_feature": _parse_ms2_feature_table,
            "ms1_feature": _parse_ms1_feature_table,
            "prsm_tsv": _parse_toppic_prsm_table,
            "psm_tsv": _parse_bottom_up_psm_table,
        },
    )

    if p_msalign or p_ms2_feat or p_prsm:
        workflow_mode = "top_down"
    elif p_psm:
        workflow_mode = "bottom_up"
    else:
        workflow_mode = "mzml_only"

    # Link scan records with msalign, ms2.feature, and prsm / psm
    for ms2_ord, s in enumerate(ms2_scans):
        charge_was_missing = not s.precursor_charge
        if msalign_info:
            mrec = msalign_info["by_scan"].get(s.scan_num) or msalign_info["by_spec_id"].get(ms2_ord)
            if mrec:
                s.spectrum_id_deconv = mrec["spectrum_id"]
                s.deconv_fragment_count = mrec["deconv_peaks"]
                if mrec["precursor_mass_da"]:
                    s.precursor_mass_da = mrec["precursor_mass_da"]
                if not s.precursor_charge and mrec["precursor_charge"]:
                    s.precursor_charge = mrec["precursor_charge"]
                if mrec["feature_id"] is not None:
                    s.primary_feature_id = mrec["feature_id"]
                    if mrec["feature_id"] not in s.feature_ids:
                        s.feature_ids.append(mrec["feature_id"])
            else:
                s.deconv_fragment_count = 0

        if ms2_feat_info:
            frows = (
                ms2_feat_info["by_scan"].get(s.scan_num)
                or (ms2_feat_info["by_spec_id"].get(s.spectrum_id_deconv) if s.spectrum_id_deconv is not None else None)
                or ms2_feat_info["by_spec_id"].get(ms2_ord)
                or []
            )
            for fr in frows:
                fid = fr["feature_id"]
                if fid is not None and fid not in s.feature_ids:
                    s.feature_ids.append(fid)
                if s.primary_feature_id is None and fid is not None:
                    s.primary_feature_id = fid
                if s.feature_apex_rt_s is None and fr["apex_rt_s"] is not None:
                    s.feature_apex_rt_s = fr["apex_rt_s"]
                if s.precursor_mass_da is None and fr["mass_da"] is not None:
                    s.precursor_mass_da = fr["mass_da"]
                if not s.precursor_charge and fr["charge"]:
                    s.precursor_charge = fr["charge"]

        # Recompute PIF if precursor charge was recovered from tool:topfd tables
        if charge_was_missing and s.precursor_charge and s._ms1_win_mzs:
            ref_mz = s.monoisotopic_mz or s.precursor_mz or s.isolation_target_mz
            s.pif, s.coisolated_peaks = _compute_pif_from_window(
                s._ms1_win_mzs, s._ms1_win_ints, ref_mz=ref_mz, charge=s.precursor_charge,
            )

        # Fallback neutral mass calculation from m/z & z if still unset
        if s.precursor_mass_da is None and s.precursor_charge and s.precursor_charge > 0:
            mz_ref = s.monoisotopic_mz or s.precursor_mz or s.isolation_target_mz
            if mz_ref:
                s.precursor_mass_da = round((mz_ref - PROTON_MASS_DA) * s.precursor_charge, 4)

        if prsm_info:
            prec_hit = (
                prsm_info["by_scan"].get(s.scan_num)
                or (prsm_info["by_spec_id"].get(s.spectrum_id_deconv) if s.spectrum_id_deconv is not None else None)
            )
            if prec_hit:
                s.identified = True
                s.q_value = prec_hit["q_value"]
                s.e_value = prec_hit["e_value"]
                s.matched_fragments = prec_hit["matched_fragments"]
                s.mass_error_ppm = prec_hit["mass_error_ppm"]
                s.isotope_step_error = prec_hit["isotope_step_error"]
                s.unexpected_mod_count = prec_hit["unexpected_mod_count"]
                s.protein_accession = prec_hit["protein_accession"]
                if s.deconv_fragment_count is None and prec_hit["deconv_masses"] is not None:
                    s.deconv_fragment_count = prec_hit["deconv_masses"]
                if s.precursor_mass_da is None and prec_hit["precursor_mass_da"]:
                    s.precursor_mass_da = prec_hit["precursor_mass_da"]
                if s.primary_feature_id is None and prec_hit["feature_id"] is not None:
                    s.primary_feature_id = prec_hit["feature_id"]

        elif bu_psm_by_scan is not None:
            bhit = bu_psm_by_scan.get(s.scan_num)
            if bhit:
                s.identified = True
                s.q_value = bhit["q_value"]
                s.matched_fragments = bhit["matched_fragments"]
                s.mass_error_ppm = bhit["mass_error_ppm"]
                s.isotope_step_error = bhit["isotope_step_error"]
                s.protein_accession = bhit["protein_accession"]
                if s.precursor_mass_da is None and bhit["precursor_mass_da"]:
                    s.precursor_mass_da = bhit["precursor_mass_da"]

        # Drop temporary MS1 slice tuples after PIF finalization
        s._ms1_win_mzs = ()
        s._ms1_win_ints = ()

        # Mutually exclusive 3-cohort assignment
        if s.identified:
            s.cohort = "identified"
        else:
            frag_basis = (
                s.deconv_fragment_count
                if s.deconv_fragment_count is not None
                else s.raw_peak_count
            )
            if (frag_basis >= min_deconv_fragments and s.raw_peak_count >= min_deconv_fragments) or (
                s.deconv_fragment_count is not None and s.deconv_fragment_count >= min_deconv_fragments
            ):
                s.cohort = "unidentified_deconv"
            else:
                s.cohort = "empty_or_sparse"

    # Backfill apex RT from ms1.feature when ms2.feature wasn't present
    if ms1_features:
        ms1_by_fid = {f["feature_id"]: f for f in ms1_features}
        for s in ms2_scans:
            if s.feature_apex_rt_s is None and s.primary_feature_id in ms1_by_fid:
                s.feature_apex_rt_s = ms1_by_fid[s.primary_feature_id]["apex_s"]

    # ── Cohort Discrimination Statistics ─────────────────────────────────────
    has_id_source = bool(prsm_info is not None or bu_psm_by_scan is not None)
    id_scans = [s for s in ms2_scans if s.cohort == "identified"]
    unid_deconv_scans = [s for s in ms2_scans if s.cohort == "unidentified_deconv"]
    sparse_scans = [s for s in ms2_scans if s.cohort == "empty_or_sparse"]
    unid_all_scans = unid_deconv_scans + sparse_scans
    total_ms2 = len(ms2_scans)

    cohort_counts = {
        "total_ms2": total_ms2,
        "identified": len(id_scans),
        "unidentified_deconv": len(unid_deconv_scans),
        "empty_or_sparse": len(sparse_scans),
        "unidentified_total": len(unid_all_scans),
    }
    cohort_rates = {
        "id_rate": round(len(id_scans) / total_ms2, 4) if (total_ms2 > 0 and has_id_source) else None,
        "unidentified_deconv_rate": round(len(unid_deconv_scans) / total_ms2, 4) if total_ms2 > 0 else None,
        "empty_or_sparse_rate": round(len(sparse_scans) / total_ms2, 4) if total_ms2 > 0 else None,
    }

    metric_extractors = {
        "ion_injection_time_ms": (lambda s: s.ion_injection_time_ms, "ms"),
        "pif": (lambda s: s.pif, ""),
        "coisolated_peaks": (lambda s: float(s.coisolated_peaks) if s.coisolated_peaks is not None else None, "peaks"),
        "residual_precursor_ratio": (lambda s: s.residual_precursor_ratio, ""),
        "low_to_high_mz_ratio": (lambda s: s.low_to_high_mz_ratio, ""),
        "precursor_intensity": (lambda s: s.precursor_intensity, "counts"),
        "precursor_mass_da": (lambda s: s.precursor_mass_da, "Da"),
        "precursor_charge": (lambda s: float(s.precursor_charge) if s.precursor_charge else None, "z"),
        "deconv_fragment_count": (lambda s: float(s.deconv_fragment_count) if s.deconv_fragment_count is not None else None, "peaks"),
        "raw_peak_count": (lambda s: float(s.raw_peak_count), "peaks"),
        "isolation_to_envelope_ratio": (lambda s: s.isolation_to_envelope_ratio, "x"),
    }

    metric_comparisons: dict[str, Any] = {}
    for m_name, (getter, _unit) in metric_extractors.items():
        vals_id = [v for s in id_scans if (v := getter(s)) is not None]
        vals_unid = [v for s in unid_all_scans if (v := getter(s)) is not None]
        vals_ud = [v for s in unid_deconv_scans if (v := getter(s)) is not None]
        vals_sp = [v for s in sparse_scans if (v := getter(s)) is not None]
        vals_all = [v for s in ms2_scans if (v := getter(s)) is not None]
        if not vals_all:
            continue
        disc = cliffs_delta_and_mwu(vals_id, vals_unid) if has_id_source else {
            "n_identified": 0,
            "n_unidentified": len(vals_unid),
            "cliffs_delta": None,
            "effect_magnitude": "no_search_results",
            "mann_whitney_u": None,
            "p_value": None,
        }
        metric_comparisons[m_name] = {
            "all_ms2": quantile_summary(vals_all),
            "identified": quantile_summary(vals_id),
            "unidentified": quantile_summary(vals_unid),
            "unidentified_deconv": quantile_summary(vals_ud),
            "empty_or_sparse": quantile_summary(vals_sp),
            **disc,
        }

    conversion_curves: dict[str, list[dict[str, Any]]] = {}
    if has_id_source and total_ms2 >= 4:
        for curve_key, unit_lbl in (
            ("ion_injection_time_ms", "ms"),
            ("pif", ""),
            ("precursor_mass_da", "Da"),
            ("residual_precursor_ratio", ""),
            ("precursor_intensity", ""),
        ):
            getter = metric_extractors[curve_key][0]
            pairs = [(v, s.identified) for s in ms2_scans if (v := getter(s)) is not None]
            curve = build_quantile_conversion_curve(pairs, n_bins=4, unit=unit_lbl)
            if curve:
                conversion_curves[curve_key] = curve

    cohorts_block = {
        "has_search_results": has_id_source,
        "fdr_cutoff": fdr_cutoff,
        "min_deconv_fragments": min_deconv_fragments,
        "counts": cohort_counts,
        "rates": cohort_rates,
        "metric_comparisons": metric_comparisons,
        "conversion_curves": conversion_curves,
    }

    # ── Observed Instrument Summary & Method Validation ──────────────────────
    ms2_res_vals = [s.resolving_power for s in ms2_scans if s.resolving_power is not None]
    ms1_res_vals = mzml_data["ms1_resolutions"]
    ms2_iit_vals = [s.ion_injection_time_ms for s in ms2_scans if s.ion_injection_time_ms is not None]
    ms1_iit_vals = mzml_data["ms1_iits_ms"]
    iso_w_vals = [s.isolation_width_mz for s in ms2_scans if s.isolation_width_mz is not None]
    ce_vals = [s.collision_energy for s in ms2_scans if s.collision_energy is not None]
    act_counter = Counter(a for s in ms2_scans for a in s.activation_methods if a != "UNKNOWN")

    elution_spans_s = [f["span_s"] for f in ms1_features if f["span_s"] > 0]
    declared_sep = str((method_params or {}).get("separation_mode") or "").strip().upper()
    if declared_sep in {"CE", "CZE"}:
        separation_mode = "CE"
    elif declared_sep in {"LC", "RPLC", "NANOLC"}:
        separation_mode = "LC"
    elif elution_spans_s and median(elution_spans_s) < 22.0 and mzml_data["gradient_span_min"] <= 45.0:
        separation_mode = "CE"
    else:
        separation_mode = "LC"

    observed_method_summary = {
        "ms1_resolution_median": round(median(ms1_res_vals), 1) if ms1_res_vals else None,
        "ms2_resolution_median": round(median(ms2_res_vals), 1) if ms2_res_vals else None,
        "ms1_iit_max_ms": round(max(ms1_iit_vals), 3) if ms1_iit_vals else None,
        "ms2_iit_max_ms": round(max(ms2_iit_vals), 3) if ms2_iit_vals else None,
        "ms2_iit_p90_ms": quantile_summary(ms2_iit_vals)["p90"] if ms2_iit_vals else None,
        "isolation_width_mz_median": round(median(iso_w_vals), 4) if iso_w_vals else None,
        "collision_energy_median": round(median(ce_vals), 2) if ce_vals else None,
        "energy_unit": "NCE_%" if any(s.energy_is_nce for s in ms2_scans) else "eV_or_NCE",
        "activation_methods": dict(act_counter),
    }

    method_validation = _validate_method_params(method_params, observed_method_summary)

    instrument_profile = {
        "instrument_class": mzml_data["instrument_class"],
        "instrument_model": (method_params or {}).get("instrument") or mzml_data["instrument_model"] or mzml_data["instrument_class"],
        "separation_mode": separation_mode,
        "gradient_span_min": mzml_data["gradient_span_min"],
        "ms1_count": mzml_data["ms1_count"],
        "ms2_count": mzml_data["ms2_count"],
        "damaged_spectra_skipped": mzml_data["damaged_spectra_skipped"],
        **observed_method_summary,
    }

    software_remediations: list[dict[str, Any]] = []
    next_injection_plan: list[dict[str, Any]] = []
    warnings: list[str] = []
    if id_error:
        warnings.append(id_error)
    elif not has_id_source:
        warnings.append("无鉴定结果：未提供或未找到与当前样本匹配的鉴定结果文件。")
    if mzml_data["damaged_spectra_skipped"] > 0:
        warnings.append(
            f"{mzml_data['damaged_spectra_skipped']} spectrum binary array(s) failed decoding and were skipped."
        )
    for mm in method_validation["mismatches"]:
        warnings.append(mm["detail"])

    # ── Axis 1: Ion Injection Time & Ion Budget (ion_accumulation) ───────────
    ms1_iit_q = quantile_summary(ms1_iit_vals)
    ms2_iit_q = quantile_summary(ms2_iit_vals)
    decl_ms2_max_it: Optional[float] = None
    if method_params and method_params.get("ms2_max_it_ms") is not None:
        try:
            decl_ms2_max_it = float(method_params["ms2_max_it_ms"])
        except (TypeError, ValueError):
            pass
    # Effective ceiling in the file: if observed max is far below declared (mismatch), use observed max
    obs_ms2_max_it = ms2_iit_q["max"]
    if decl_ms2_max_it and obs_ms2_max_it:
        effective_ms2_max_it = (
            obs_ms2_max_it
            if (decl_ms2_max_it >= 1.25 * obs_ms2_max_it or obs_ms2_max_it > 1.08 * decl_ms2_max_it)
            else decl_ms2_max_it
        )
    else:
        effective_ms2_max_it = decl_ms2_max_it or obs_ms2_max_it

    decl_ms1_max_it: Optional[float] = None
    if method_params and method_params.get("ms1_max_it_ms") is not None:
        try:
            decl_ms1_max_it = float(method_params["ms1_max_it_ms"])
        except (TypeError, ValueError):
            pass
    effective_ms1_max_it = decl_ms1_max_it or ms1_iit_q["max"]

    ms2_with_iit = [s for s in ms2_scans if s.ion_injection_time_ms is not None]
    ceiling_scans: list[ScanRecord] = []
    non_ceiling_scans: list[ScanRecord] = []
    ms2_ceiling_hit_rate: Optional[float] = None
    ceiling_id_rate: Optional[float] = None
    non_ceiling_id_rate: Optional[float] = None
    ceiling_med_frags: Optional[float] = None
    non_ceiling_med_frags: Optional[float] = None

    if ms2_with_iit and effective_ms2_max_it and effective_ms2_max_it > 0:
        thresh_it = 0.95 * effective_ms2_max_it
        ceiling_scans = [s for s in ms2_with_iit if (s.ion_injection_time_ms or 0.0) >= thresh_it]
        non_ceiling_scans = [s for s in ms2_with_iit if (s.ion_injection_time_ms or 0.0) < thresh_it]
        ms2_ceiling_hit_rate = round(len(ceiling_scans) / len(ms2_with_iit), 4)
        if has_id_source:
            if ceiling_scans:
                ceiling_id_rate = round(sum(1 for s in ceiling_scans if s.identified) / len(ceiling_scans), 4)
            if non_ceiling_scans:
                non_ceiling_id_rate = round(sum(1 for s in non_ceiling_scans if s.identified) / len(non_ceiling_scans), 4)
        c_frags = [
            float(s.deconv_fragment_count if s.deconv_fragment_count is not None else s.raw_peak_count)
            for s in ceiling_scans
        ]
        nc_frags = [
            float(s.deconv_fragment_count if s.deconv_fragment_count is not None else s.raw_peak_count)
            for s in non_ceiling_scans
        ]
        if c_frags:
            ceiling_med_frags = round(median(c_frags), 2)
        if nc_frags:
            non_ceiling_med_frags = round(median(nc_frags), 2)

    ms1_ceiling_hit_rate: Optional[float] = None
    if ms1_iit_vals and effective_ms1_max_it and effective_ms1_max_it > 0:
        ms1_ceiling_hit_rate = round(
            sum(1 for v in ms1_iit_vals if v >= 0.95 * effective_ms1_max_it) / len(ms1_iit_vals), 4
        )

    cycle_med_s = median(mzml_data["cycle_times_s"]) if mzml_data["cycle_times_s"] else None
    ia_status = "normal"
    ia_diag = "balanced"
    if ms2_ceiling_hit_rate is None:
        ia_status = "insufficient_data"
        ia_diag = "数据不足"
    else:
        starved_signal = (
            ms2_ceiling_hit_rate >= 0.35
            and (
                (ceiling_id_rate is not None and non_ceiling_id_rate is not None and ceiling_id_rate + 0.08 < non_ceiling_id_rate)
                or (ceiling_id_rate is not None and ceiling_id_rate < 0.45)
                or (ceiling_med_frags is not None and ceiling_med_frags < 25.0)
                or len(sparse_scans) / max(1, total_ms2) >= 0.15
            )
        )
        excessive_it_signal = (
            (effective_ms2_max_it or 0) >= 200.0
            and ms2_ceiling_hit_rate >= 0.40
            and cycle_med_s is not None
            and (
                (separation_mode == "CE" and cycle_med_s > 2.2)
                or (separation_mode == "LC" and cycle_med_s > 4.0)
            )
            and (ceiling_id_rate is not None and ceiling_id_rate >= 0.50)
        )
        if starved_signal:
            ia_status = "critical" if ms2_ceiling_hit_rate >= 0.60 else "warning"
            ia_diag = "ion_starvation"
            cur_it = round(effective_ms2_max_it or 0, 1)
            cur_micro = int((method_params or {}).get("microscans_ms2") or 1)
            if cur_it < 200.0 and separation_mode != "CE":
                rec_it = f"{min(250, int(round(max(cur_it * 1.8, 120.0), -1)))}–250 ms (or +1 microscan for >25 kDa)"
            elif cur_it >= 200.0:
                rec_it = (
                    f"Keep Max IT {int(cur_it)} ms + raise MS2 AGC target (e.g. 2e5–5e5) / microscans={max(2, cur_micro + 1)} "
                    f"on lower Top-N so cycle time stays <=3.0 s"
                )
            else:
                rec_it = f"{min(150, int(round(cur_it * 1.5, -1)))} ms with AGC target 1e5–2e5 (CE peak width bound)"
            ev_parts = [
                f"{ms2_ceiling_hit_rate * 100:.1f}% of MS2 scans hit Max IT ceiling (>={0.95 * (effective_ms2_max_it or 0):.1f} ms)",
            ]
            if ceiling_id_rate is not None and non_ceiling_id_rate is not None:
                ev_parts.append(f"ID rate at ceiling={ceiling_id_rate * 100:.1f}% vs non-ceiling={non_ceiling_id_rate * 100:.1f}%")
            elif ceiling_id_rate is not None:
                ev_parts.append(f"ID rate at ceiling={ceiling_id_rate * 100:.1f}%")
            if ceiling_med_frags is not None:
                ev_parts.append(f"median fragments at ceiling={ceiling_med_frags:g}")
            next_injection_plan.append({
                "axis": "ion_accumulation",
                "parameter": "MS2 Max Injection Time / AGC Target / Microscans",
                "current_observed": f"Max IT ~{cur_it:g} ms (median IIT {ms2_iit_q['median']} ms, microscans={cur_micro})",
                "statistical_evidence": "; ".join(ev_parts),
                "recommended_setting": rec_it,
                "expected_mechanism": (
                    "Eliminates C-trap/Orbitrap packet under-filling on high-charge intact proteoform precursors, "
                    "raising fragment S/N above tool:topfd EnvCNN / isotopic deconvolution threshold."
                ),
            })
            if workflow_mode == "top_down":
                software_remediations.append({
                    "axis": "ion_accumulation",
                    "target_tool": "tool:topfd / tool:flashdeconv",
                    "parameter": "ms2_sn (MS/MS signal-to-noise ratio) / min_Fragment_EnvCNN",
                    "recommended_adjustment": "Lower tool:topfd --ms-two-sn-ratio to 1.0 (default 1.0–3.0) or try tool:flashdeconv multi-charge harmonic scoring offline",
                    "rationale": (
                        f"MS2 scans hitting the {cur_it:g} ms IIT ceiling have weaker fragment isotopologues "
                        f"({len(sparse_scans)} sparse/empty MS2 scans); relaxing MS2 S/N recovers borderline fragment envelopes without re-injection."
                    ),
                })
        elif excessive_it_signal:
            ia_status = "warning"
            ia_diag = "excessive_max_it"
            next_injection_plan.append({
                "axis": "ion_accumulation",
                "parameter": "MS2 Max Injection Time & Top-N Duty Cycle",
                "current_observed": f"Max IT ~{effective_ms2_max_it:g} ms, median cycle time {cycle_med_s:.2f} s",
                "statistical_evidence": (
                    f"{ms2_ceiling_hit_rate * 100:.1f}% of MS2 scans dwell at Max IT while median cycle time reaches "
                    f"{cycle_med_s:.2f} s ({separation_mode} mode)."
                ),
                "recommended_setting": "Cap MS2 Max IT to 100–150 ms or reduce Top-N scans per cycle by 30–40%",
                "expected_mechanism": "Restores MS1 sampling frequency across chromatographic peaks and prevents missing co-eluting precursors.",
            })

    ia_summary = (
        f"MS2 IIT median={ms2_iit_q['median']} ms (p10={ms2_iit_q['p10']}, p90={ms2_iit_q['p90']}, max={ms2_iit_q['max']} ms); "
        f"ceiling hit rate={ms2_ceiling_hit_rate * 100:.1f}% ({ia_diag})."
        if ms2_ceiling_hit_rate is not None
        else "MS2 ion injection time (MS:1000927) not recorded in mzML."
    )

    axes_out: dict[str, dict[str, Any]] = {}
    axes_out["ion_accumulation"] = {
        "status": ia_status,
        "diagnosis": ia_diag,
        "metrics": {
            "ms1_iit_ms_quantiles": ms1_iit_q,
            "ms2_iit_ms_quantiles": ms2_iit_q,
            "effective_ms1_max_it_ms": round(effective_ms1_max_it, 3) if effective_ms1_max_it else None,
            "effective_ms2_max_it_ms": round(effective_ms2_max_it, 3) if effective_ms2_max_it else None,
            "ms1_ceiling_hit_rate": ms1_ceiling_hit_rate,
            "ms2_ceiling_hit_rate": ms2_ceiling_hit_rate,
            "ceiling_scan_count": len(ceiling_scans),
            "non_ceiling_scan_count": len(non_ceiling_scans),
            "ceiling_id_rate": ceiling_id_rate,
            "non_ceiling_id_rate": non_ceiling_id_rate,
            "ceiling_median_fragments": ceiling_med_frags,
            "non_ceiling_median_fragments": non_ceiling_med_frags,
        },
        "summary": ia_summary,
    }

    # ── Axis 2: Isolation Window vs Envelope Width & Chimericity ─────────────
    pif_vals = [s.pif for s in ms2_scans if s.pif is not None]
    coiso_vals = [float(s.coisolated_peaks) for s in ms2_scans if s.coisolated_peaks is not None]
    env_w_vals = [w for s in ms2_scans if (w := s.estimated_envelope_width_mz) is not None]
    iso_env_ratios = [r for s in ms2_scans if (r := s.isolation_to_envelope_ratio) is not None]

    pif_q = quantile_summary(pif_vals)
    iso_w_q = quantile_summary(iso_w_vals)
    env_w_q = quantile_summary(env_w_vals)
    iso_env_q = quantile_summary(iso_env_ratios)

    low_pif_frac = round(sum(1 for v in pif_vals if v < 0.50) / len(pif_vals), 4) if pif_vals else None
    clipped_env_frac = (
        round(sum(1 for r in iso_env_ratios if r < 1.15) / len(iso_env_ratios), 4)
        if iso_env_ratios
        else None
    )
    multi_feat_scans = sum(1 for s in ms2_scans if len(s.feature_ids) > 1)
    multi_feat_ratio: Optional[float] = None
    if ms2_feat_info and total_ms2 > 0:
        multi_feat_ratio = round(multi_feat_scans / total_ms2, 4)
    elif coiso_vals:
        multi_feat_ratio = round(sum(1 for c in coiso_vals if c >= 2.0) / len(coiso_vals), 4)

    intact_masses = [s.precursor_mass_da for s in ms2_scans if s.precursor_mass_da and s.precursor_mass_da >= 7000.0]
    is_intact_regime = len(intact_masses) >= max(3, int(0.25 * max(1, total_ms2)))

    iw_status = "normal"
    iw_diag = "balanced"
    med_iso_w = iso_w_q["median"]
    clipping_detected = bool(
        (clipped_env_frac is not None and clipped_env_frac >= 0.25)
        or (is_intact_regime and med_iso_w is not None and med_iso_w < 1.25)
    )
    chimeric_detected = bool(
        (low_pif_frac is not None and low_pif_frac >= 0.30)
        or (multi_feat_ratio is not None and multi_feat_ratio >= 0.25)
    )

    if med_iso_w is None and not pif_vals:
        iw_status = "insufficient_data"
        iw_diag = "数据不足"
    elif clipping_detected and chimeric_detected:
        iw_status = "warning"
        iw_diag = "mixed_clipping_and_chimericity"
        next_injection_plan.append({
            "axis": "isolation_window",
            "parameter": "Quadrupole Isolation Width & Gas-Phase Fractionation (FAIMS)",
            "current_observed": f"Isolation width={med_iso_w} m/z, median PIF={pif_q['median']}, multi-feature ratio={multi_feat_ratio}",
            "statistical_evidence": (
                f"{(clipped_env_frac or 0) * 100:.1f}% of precursors have isolation/envelope ratio <1.15x while "
                f"{(low_pif_frac or 0) * 100:.1f}% have PIF <0.50 (multi-feature MS2={(multi_feat_ratio or 0) * 100:.1f}%)."
            ),
            "recommended_setting": "Use 2.0 m/z isolation width paired with multi-CV FAIMS (-50/-40/-30 V) or shallower LC gradient",
            "expected_mechanism": "Preserves full intact protein isotopic envelopes without admitting co-eluting background charge states.",
        })
    elif clipping_detected:
        iw_status = "critical" if (med_iso_w is not None and med_iso_w <= 1.0) else "warning"
        iw_diag = "envelope_clipping"
        next_injection_plan.append({
            "axis": "isolation_window",
            "parameter": "MS2 Quadrupole Isolation Width (m/z)",
            "current_observed": f"{med_iso_w} m/z (envelope core width median={env_w_q['median']} m/z)",
            "statistical_evidence": (
                f"{(clipped_env_frac or 0) * 100:.1f}% of MS2 scans have isolation_width / envelope_width < 1.15x "
                f"(ratio median={iso_env_q['median']}x)."
            ),
            "recommended_setting": "Widen MS2 isolation width to 2.0–3.0 m/z for intact proteoforms",
            "expected_mechanism": (
                "Captures the full C13 isotopologue distribution of intact proteins, preventing quadrupole edge attenuation "
                "and ±1 Da monoisotopic precursor misassignment."
            ),
        })
        if workflow_mode == "top_down":
            software_remediations.append({
                "axis": "isolation_window",
                "target_tool": "tool:topfd & tool:toppic",
                "parameter": "tool:topfd --prec-window & tool:toppic isotope error tolerance",
                "recommended_adjustment": (
                    f"Set tool:topfd --prec-window to match {med_iso_w:g} m/z and ensure tool:toppic allows ±1–2 Da precursor isotope adjustment"
                ),
                "rationale": "Compensates offline for clipped precursor envelopes that shift the apparent monoisotopic peak.",
            })
    elif chimeric_detected:
        iw_status = "critical" if (low_pif_frac or 0) >= 0.50 else "warning"
        iw_diag = "co_isolation_chimericity"
        rec_win = (
            "1.2–1.5 m/z (or keep 2.0 m/z + enable FAIMS CV stepping / narrower m/z gas-phase windows)"
            if is_intact_regime
            else "0.8–1.2 m/z"
        )
        next_injection_plan.append({
            "axis": "isolation_window",
            "parameter": "MS2 Isolation Width / Precursor Purity Filter (Apex Trigger + FAIMS)",
            "current_observed": f"Isolation width={med_iso_w} m/z, median PIF={pif_q['median']}, multi-feature MS2={(multi_feat_ratio or 0) * 100:.1f}%",
            "statistical_evidence": (
                f"{(low_pif_frac or 0) * 100:.1f}% of MS2 scans show parent-MS1 PIF < 0.50; "
                f"{multi_feat_scans}/{total_ms2} ({(multi_feat_ratio or 0) * 100:.1f}%) MS2 windows contain >=2 co-isolated features."
            ),
            "recommended_setting": rec_win,
            "expected_mechanism": (
                "Suppresses chimeric fragment co-generation inside the HCD cell, boosting PIF and sequence-tag specificity."
            ),
        })
        if workflow_mode == "top_down":
            software_remediations.append({
                "axis": "isolation_window",
                "target_tool": "tool:topfd",
                "parameter": "Additional feature search for isolation windows",
                "recommended_adjustment": "Keep tool:topfd multiplexed isolation-window feature assignment enabled and inspect multi-feature scans in *_ms2.feature",
                "rationale": (
                    f"{multi_feat_scans} MS2 scans co-isolated multiple precursors; multiplexing assigns secondary precursor masses to chimeric MS2 spectra."
                ),
            })

    axes_out["isolation_window"] = {
        "status": iw_status,
        "diagnosis": iw_diag,
        "metrics": {
            "isolation_width_mz_quantiles": iso_w_q,
            "pif_quantiles": pif_q,
            "pif_median": pif_q["median"],
            "low_pif_fraction": low_pif_frac,
            "coisolated_peaks_quantiles": quantile_summary(coiso_vals),
            "estimated_envelope_width_mz_quantiles": env_w_q,
            "isolation_to_envelope_ratio_quantiles": iso_env_q,
            "clipped_envelope_fraction": clipped_env_frac,
            "multi_feature_spectrum_count": multi_feat_scans,
            "multi_feature_spectrum_ratio": multi_feat_ratio,
        },
        "summary": (
            f"Isolation width median={med_iso_w} m/z, parent-MS1 PIF median={pif_q['median']} "
            f"(PIF<0.50 in {(low_pif_frac or 0) * 100:.1f}% of MS2), multi-feature MS2={(multi_feat_ratio or 0) * 100:.1f}% ({iw_diag})."
        ),
    }

    # ── Axis 3: Fragmentation Energy & Activation Completeness ───────────────
    res_vals = [s.residual_precursor_ratio for s in ms2_scans if s.residual_precursor_ratio is not None]
    lh_vals = [s.low_to_high_mz_ratio for s in ms2_scans if s.low_to_high_mz_ratio is not None]
    deconv_frag_vals = [float(s.deconv_fragment_count) for s in ms2_scans if s.deconv_fragment_count is not None]
    frag_proxy_vals = deconv_frag_vals or [float(s.raw_peak_count) for s in ms2_scans]

    res_q = quantile_summary(res_vals)
    lh_q = quantile_summary(lh_vals)
    frag_q = quantile_summary(frag_proxy_vals)
    ce_q = quantile_summary(ce_vals)

    high_res_frac = round(sum(1 for v in res_vals if v > 0.25) / len(res_vals), 4) if res_vals else None
    zero_res_frac = round(sum(1 for v in res_vals if v < 0.01) / len(res_vals), 4) if res_vals else None

    mass_bins_def = [
        ("<15_kDa", 0.0, 15000.0),
        ("15_30_kDa", 15000.0, 30000.0),
        (">30_kDa", 30000.0, float("inf")),
    ]
    mass_stratified_yield: dict[str, dict[str, Any]] = {}
    for b_key, m_lo, m_hi in mass_bins_def:
        b_scans = [
            s for s in ms2_scans
            if s.precursor_mass_da is not None and m_lo <= s.precursor_mass_da < m_hi
        ]
        b_frags = [
            float(s.deconv_fragment_count if s.deconv_fragment_count is not None else s.raw_peak_count)
            for s in b_scans
        ]
        b_res = [s.residual_precursor_ratio for s in b_scans if s.residual_precursor_ratio is not None]
        b_id = sum(1 for s in b_scans if s.identified)
        mass_stratified_yield[b_key] = {
            "total_ms2": len(b_scans),
            "identified_ms2": b_id if has_id_source else None,
            "id_rate": round(b_id / len(b_scans), 4) if (b_scans and has_id_source) else None,
            "median_fragments": round(median(b_frags), 2) if b_frags else None,
            "median_residual_precursor_ratio": round(median(b_res), 4) if b_res else None,
        }

    fe_status = "normal"
    fe_diag = "balanced"
    under_frag = bool(
        res_vals
        and (
            (res_q["median"] is not None and res_q["median"] >= 0.20)
            or (high_res_frac is not None and high_res_frac >= 0.30)
        )
        and (frag_q["median"] is None or frag_q["median"] < 35.0)
    )
    over_frag = bool(
        res_vals
        and zero_res_frac is not None
        and zero_res_frac >= 0.70
        and lh_q["median"] is not None
        and lh_q["median"] >= 1.50
    )
    heavy_drop = bool(
        has_id_source
        and (mass_stratified_yield["<15_kDa"]["total_ms2"] >= 5)
        and (
            mass_stratified_yield["15_30_kDa"]["total_ms2"] + mass_stratified_yield[">30_kDa"]["total_ms2"] >= 5
        )
        and (mass_stratified_yield["<15_kDa"]["id_rate"] or 0.0) >= 0.25
        and max(
            mass_stratified_yield["15_30_kDa"]["id_rate"] or 0.0,
            mass_stratified_yield[">30_kDa"]["id_rate"] or 0.0,
        ) < 0.5 * (mass_stratified_yield["<15_kDa"]["id_rate"] or 0.0)
    )

    cur_ce_str = f"{ce_q['median']} ({observed_method_summary['energy_unit']})" if ce_q["median"] is not None else "unset"
    if not res_vals:
        fe_status = "insufficient_data"
        fe_diag = "数据不足"
    elif under_frag:
        fe_status = "critical" if (res_q["median"] or 0) >= 0.35 else "warning"
        fe_diag = "under_fragmentation"
        nce_base = int(round(ce_q["median"])) if ce_q["median"] is not None else 28
        next_injection_plan.append({
            "axis": "fragmentation_energy",
            "parameter": "MS2 Activation Energy (HCD NCE / Stepped HCD / EThcD)",
            "current_observed": f"Activation={list(act_counter.keys()) or ['HCD']}, energy={cur_ce_str}",
            "statistical_evidence": (
                f"Median residual unfragmented precursor={res_q['median'] * 100:.1f}% "
                f"({(high_res_frac or 0) * 100:.1f}% of scans >25% intact precursor) with median {frag_q['median']} fragments/scan."
            ),
            "recommended_setting": (
                f"Raise HCD NCE by +3~5% (to ~{nce_base + 4}%, or stepped NCE {nce_base}/{nce_base + 4}/{nce_base + 8}%); "
                f"add EThcD for >20 kDa proteoforms"
            ),
            "expected_mechanism": (
                "Converts surviving intact precursor population into sequence-informative b/y (or c/z) fragment ladders."
            ),
        })
    elif over_frag:
        fe_status = "warning"
        fe_diag = "over_fragmentation"
        nce_base = int(round(ce_q["median"])) if ce_q["median"] is not None else 35
        next_injection_plan.append({
            "axis": "fragmentation_energy",
            "parameter": "MS2 HCD Normalized Collision Energy (NCE)",
            "current_observed": f"Activation={list(act_counter.keys()) or ['HCD']}, energy={cur_ce_str}",
            "statistical_evidence": (
                f"{(zero_res_frac or 0) * 100:.1f}% of MS2 scans have <1% residual precursor while low-m/z (<300) / "
                f"high-m/z (>500) fragment intensity ratio median reaches {lh_q['median']}."
            ),
            "recommended_setting": f"Lower HCD NCE by -3~5% (to ~{max(18, nce_base - 4)}%, or stepped {max(18, nce_base - 6)}/{max(20, nce_base - 2)}%)",
            "expected_mechanism": (
                "Prevents secondary internal cleavage of large terminal b/y ions into unassignable <300 m/z internal/immonium fragments."
            ),
        })
    elif heavy_drop:
        fe_status = "warning"
        fe_diag = "mass_dependent_imbalance"
        next_injection_plan.append({
            "axis": "fragmentation_energy",
            "parameter": "Mass/Charge-Dependent Activation (EThcD / Stepped HCD)",
            "current_observed": f"Single-mode {list(act_counter.keys()) or ['HCD']} @ {cur_ce_str}",
            "statistical_evidence": (
                f"ID yield drops from {(mass_stratified_yield['<15_kDa']['id_rate'] or 0) * 100:.1f}% (<15 kDa) to "
                f"{(mass_stratified_yield['15_30_kDa']['id_rate'] or 0) * 100:.1f}% (15–30 kDa) / "
                f"{(mass_stratified_yield['>30_kDa']['id_rate'] or 0) * 100:.1f}% (>30 kDa)."
            ),
            "recommended_setting": "Split via charge/m/z decision tree: HCD for <15 kDa, EThcD (ETD + 15% SA HCD) + 2 microscans for >15 kDa",
            "expected_mechanism": "Provides denser backbone cleavage coverage across intact >15 kDa cores where single-energy HCD channels into few amide bonds.",
        })

    axes_out["fragmentation_energy"] = {
        "status": fe_status,
        "diagnosis": fe_diag,
        "metrics": {
            "activation_methods": dict(act_counter),
            "collision_energy_quantiles": ce_q,
            "residual_precursor_ratio_quantiles": res_q,
            "residual_precursor_ratio_median": res_q["median"],
            "high_residual_fraction": high_res_frac,
            "zero_residual_fraction": zero_res_frac,
            "low_to_high_mz_ratio_quantiles": lh_q,
            "fragment_count_quantiles": frag_q,
            "mass_stratified_yield": mass_stratified_yield,
        },
        "summary": (
            f"Residual precursor median={res_q['median']} (>25% intact in {(high_res_frac or 0) * 100:.1f}% of scans), "
            f"low/high-m/z fragment ratio median={lh_q['median']}, median fragments={frag_q['median']} ({fe_diag})."
        ),
    }

    # ── Axis 4: Resolving Power & Mass Calibration ───────────────────────────
    charges_all = [float(s.precursor_charge) for s in ms2_scans if s.precursor_charge and s.precursor_charge > 0]
    charge_q = quantile_summary(charges_all)
    z_p90 = charge_q["p90"] or 10.0
    # Required baseline isotopic resolution (~2 * z * m/z / 1.00235) referenced to m/z 400 and Orbitrap scaling from m/z 200
    req_r_at_400 = round((2.0 * z_p90 * 400.0) / ISOTOPE_SPACING_DA, 0)
    ms1_res_med = observed_method_summary["ms1_resolution_median"]
    ms2_res_med = observed_method_summary["ms2_resolution_median"]
    # Orbitrap nominal R at m/z 200 decays as R(m/z) = R_200 * sqrt(200 / mz) -> at m/z 800, effective R is 0.5 * R_200
    eff_ms2_r_at_800 = round(ms2_res_med * math.sqrt(200.0 / 800.0), 0) if (ms2_res_med and mzml_data["instrument_class"] == "orbitrap") else ms2_res_med

    deconv_nonempty = sum(1 for s in ms2_scans if (s.deconv_fragment_count or 0) > 0)
    deconv_coverage = round(deconv_nonempty / total_ms2, 4) if (p_msalign and total_ms2 > 0) else None

    ppm_vals = [s.mass_error_ppm for s in id_scans if s.mass_error_ppm is not None]
    ppm_q = quantile_summary(ppm_vals)
    abs_ppm_q = quantile_summary([abs(v) for v in ppm_vals])
    iso_err_cnt = sum(1 for s in id_scans if abs(s.isotope_step_error) >= 1)
    isotope_error_fraction = round(iso_err_cnt / len(id_scans), 4) if id_scans else None

    heavy_scan_frac = (
        sum(1 for s in ms2_scans if (s.precursor_mass_da or 0) >= 20000.0) / max(1, total_ms2)
    )
    low_res_problem = bool(
        (is_intact_regime and ms2_res_med is not None and ms2_res_med < 50000)
        or (heavy_scan_frac >= 0.25 and ms2_res_med is not None and ms2_res_med < 100000)
        or (ms1_res_med is not None and is_intact_regime and ms1_res_med < 60000)
        or (isotope_error_fraction is not None and isotope_error_fraction >= 0.25 and (ms1_res_med or 120000) < 120000)
    )
    calib_drift_problem = bool(
        ppm_vals
        and (
            abs(ppm_q["median"] or 0.0) >= 5.0
            or (ppm_q["iqr"] is not None and ppm_q["iqr"] >= 8.0)
            or (abs_ppm_q["p90"] is not None and abs_ppm_q["p90"] >= 10.0)
        )
    )

    rc_status = "normal"
    rc_diag = "balanced"
    if ms1_res_med is None and ms2_res_med is None and not ppm_vals:
        rc_status = "insufficient_data"
        rc_diag = "数据不足"
    elif low_res_problem and calib_drift_problem:
        rc_status = "critical"
        rc_diag = "both_resolution_and_calibration"
    elif low_res_problem:
        rc_status = "warning"
        rc_diag = "insufficient_resolving_power"
    elif calib_drift_problem:
        rc_status = "critical" if abs(ppm_q["median"] or 0.0) >= 8.0 else "warning"
        rc_diag = "mass_calibration_drift"

    if low_res_problem:
        target_ms1_r = "120,000–240,000" if heavy_scan_frac >= 0.20 else "120,000"
        target_ms2_r = "120,000 (at m/z 200)" if heavy_scan_frac >= 0.20 else "60,000–120,000 (at m/z 200)"
        next_injection_plan.append({
            "axis": "resolution_and_calibration",
            "parameter": "Orbitrap Resolving Power (MS1 / MS2)",
            "current_observed": f"MS1 R={ms1_res_med}, MS2 R={ms2_res_med} (effective R@800={eff_ms2_r_at_800})",
            "statistical_evidence": (
                f"p90 precursor charge z={z_p90:g} requires baseline R>={req_r_at_400:g}; "
                f"{heavy_scan_frac * 100:.1f}% of scans >=20 kDa, deconv_coverage={deconv_coverage}, "
                f"±1 Da isotope shift fraction={isotope_error_fraction}."
            ),
            "recommended_setting": f"Set MS1 R={target_ms1_r} and MS2 R={target_ms2_r}",
            "expected_mechanism": "Resolves C13 isotopologue spacing (1/z Th) at m/z 600–1200 so tool:topfd resolves high-z fragment envelopes.",
        })
        if workflow_mode == "top_down":
            software_remediations.append({
                "axis": "resolution_and_calibration",
                "target_tool": "tool:flashdeconv / tool:topfd",
                "parameter": "Switch or cross-check with tool:flashdeconv + tool:toppic mass error tolerance",
                "recommended_adjustment": "Test tool:flashdeconv (broadband charge-pattern harmonic scoring) and widen tool:toppic -e mass error tolerance to 15 ppm offline",
                "rationale": "Partially unresolved isotopologue envelopes drop out in single-scan tool:topfd EnvCNN but can still be deconvolved via charge-state harmonics.",
            })

    if calib_drift_problem:
        med_ppm = ppm_q["median"] or 0.0
        iqr_ppm = ppm_q["iqr"] or 0.0
        rec_tol = max(15, int(math.ceil((abs(med_ppm) + max(iqr_ppm, abs_ppm_q["p90"] or 0.0)) / 5.0) * 5))
        next_injection_plan.append({
            "axis": "resolution_and_calibration",
            "parameter": "Instrument Mass Calibration & Internal Lock Mass (EASY-IC / FlexCal)",
            "current_observed": f"Median mass error={med_ppm:+.2f} ppm, IQR={iqr_ppm:.2f} ppm, |error| p90={abs_ppm_q['p90']} ppm",
            "statistical_evidence": (
                f"Identified scans exhibit systematic precursor mass offset ({med_ppm:+.2f} ppm median, "
                f"p90 |ppm|={abs_ppm_q['p90']})."
            ),
            "recommended_setting": "Run external Pierce FlexMix mass calibration and enable EASY-IC fluoranthene internal lock-mass",
            "expected_mechanism": "Re-centers sub-ppm mass accuracy so tight 5–10 ppm search tolerances do not reject true PrSMs/PSMs.",
        })
        software_remediations.append({
            "axis": "resolution_and_calibration",
            "target_tool": "tool:toppic" if workflow_mode == "top_down" else "MSFragger / Mass Calibration",
            "parameter": "Error tolerance for matching masses (-e ppm)",
            "recommended_adjustment": (
                f"Increase tool:toppic mass error tolerance (-e) to {min(30, rec_tol)} ppm (or apply offline mzML m/z lock-mass recalibration by {-med_ppm:+.2f} ppm)"
                if workflow_mode == "top_down"
                else f"Enable MSFragger mass calibration (calibrate_mass=2) or widen precursor/fragment ppm tolerance to {min(30, rec_tol)} ppm"
            ),
            "rationale": (
                f"Observed mass drift (median {med_ppm:+.2f} ppm, p90 |error|={abs_ppm_q['p90']} ppm) clips true identifications under narrow ppm tolerances."
            ),
        })
    elif isotope_error_fraction is not None and isotope_error_fraction >= 0.25 and workflow_mode == "top_down":
        software_remediations.append({
            "axis": "resolution_and_calibration",
            "target_tool": "tool:toppic",
            "parameter": "Precursor isotope error adjustment & PrSM cluster tolerance (-p)",
            "recommended_adjustment": "Ensure tool:toppic cluster tolerance (-p) >= 1.2–2.2 Da so ±1.00235 Da monoisotopic shifts merge into unified proteoforms",
            "rationale": f"{isotope_error_fraction * 100:.1f}% of passing PrSMs exhibited ±1 Da monoisotopic precursor peak offsets.",
        })

    axes_out["resolution_and_calibration"] = {
        "status": rc_status,
        "diagnosis": rc_diag,
        "metrics": {
            "ms1_resolution_median": ms1_res_med,
            "ms2_resolution_median": ms2_res_med,
            "effective_ms2_resolution_at_mz800": eff_ms2_r_at_800,
            "required_baseline_resolution_at_mz400": req_r_at_400,
            "precursor_charge_quantiles": charge_q,
            "deconv_coverage": deconv_coverage,
            "isotope_error_count": iso_err_cnt if id_scans else None,
            "isotope_error_fraction": isotope_error_fraction,
            "mass_error_ppm_quantiles": ppm_q,
            "mass_error_ppm_median": ppm_q["median"],
            "mass_error_ppm_iqr": ppm_q["iqr"],
            "mass_error_abs_ppm_p90": abs_ppm_q["p90"],
        },
        "summary": (
            f"MS1 R={ms1_res_med}, MS2 R={ms2_res_med}, deconv_coverage={deconv_coverage}, "
            f"±1 Da shift fraction={isotope_error_fraction}, mass error median={ppm_q['median']} ppm (IQR={ppm_q['iqr']} ppm) ({rc_diag})."
        ),
    }

    # ── Axis 5: Dynamic Exclusion & Duty Cycle vs LC/CE Peak Width ───────────
    cycle_q = quantile_summary(mzml_data["cycle_times_s"])
    ms2_per_cyc_q = quantile_summary([float(c) for c in mzml_data["ms2_per_cycle"]])
    span_q = quantile_summary(elution_spans_s)
    fwhm_vals = [f["fwhm_s"] for f in ms1_features if f["fwhm_s"] > 0]
    fwhm_q = quantile_summary(fwhm_vals)

    apex_offsets_s = [
        abs(s.rt_s - s.feature_apex_rt_s)
        for s in ms2_scans
        if s.feature_apex_rt_s is not None and s.feature_apex_rt_s > 0
    ]
    apex_offset_q = quantile_summary(apex_offsets_s)

    feat_trigger_counts = Counter(
        s.primary_feature_id for s in ms2_scans if s.primary_feature_id is not None
    )
    triggers_per_feat = [float(cnt) for cnt in feat_trigger_counts.values()]
    triggers_q = quantile_summary(triggers_per_feat)
    total_linked_ms2 = sum(feat_trigger_counts.values())
    unique_targeted_feats = len(feat_trigger_counts)
    redundant_ms2_fraction = (
        round((total_linked_ms2 - unique_targeted_feats) / total_linked_ms2, 4)
        if total_linked_ms2 > 0
        else None
    )
    oversampling_ratio = (
        round(sum(1 for cnt in feat_trigger_counts.values() if cnt >= 3) / unique_targeted_feats, 4)
        if unique_targeted_feats > 0
        else None
    )

    untargeted_high_int_ratio: Optional[float] = None
    top_quartile_total = 0
    top_quartile_untargeted = 0
    if ms1_features:
        sorted_ms1 = sorted(ms1_features, key=lambda f: f["intensity"], reverse=True)
        top_k = max(1, len(sorted_ms1) // 4)
        top_feats = sorted_ms1[:top_k]
        top_quartile_total = len(top_feats)
        all_targeted_ids = {fid for s in ms2_scans for fid in s.feature_ids} | set(feat_trigger_counts.keys())
        top_quartile_untargeted = sum(1 for f in top_feats if f["feature_id"] not in all_targeted_ids)
        untargeted_high_int_ratio = round(top_quartile_untargeted / top_quartile_total, 4)

    decl_de_s: Optional[float] = None
    if method_params and method_params.get("dynamic_exclusion_s") is not None:
        try:
            decl_de_s = float(method_params["dynamic_exclusion_s"])
        except (TypeError, ValueError):
            pass

    med_span_s = span_q["median"]
    if med_span_s is not None and med_span_s > 0:
        if separation_mode == "CE":
            rec_de_lo = max(3, int(round(0.45 * med_span_s)))
            rec_de_hi = max(rec_de_lo + 3, int(round(0.80 * med_span_s)))
        else:
            rec_de_lo = max(10, int(round(0.55 * med_span_s)))
            rec_de_hi = max(rec_de_lo + 5, int(round(0.95 * med_span_s)))
        rec_de_str = f"{rec_de_lo}–{rec_de_hi} s"
    else:
        rec_de_str = "6–12 s (CE)" if separation_mode == "CE" else "25–45 s (LC)"

    de_status = "normal"
    de_diag = "balanced"
    ce_de_mismatch = bool(
        med_span_s is not None
        and decl_de_s is not None
        and (decl_de_s > 1.8 * med_span_s or (separation_mode == "CE" and decl_de_s >= 20.0 and med_span_s <= 18.0))
    )
    oversampled_flag = bool(
        (oversampling_ratio is not None and oversampling_ratio >= 0.25)
        or (redundant_ms2_fraction is not None and redundant_ms2_fraction >= 0.40)
        or (med_span_s is not None and decl_de_s is not None and decl_de_s < 0.35 * med_span_s)
    )
    undersampled_flag = bool(
        untargeted_high_int_ratio is not None
        and untargeted_high_int_ratio >= 0.45
        and (cycle_q["median"] or 0.0) >= (1.8 if separation_mode == "CE" else 3.2)
    )

    if (cycle_q["median"] is None and med_span_s is None
            and redundant_ms2_fraction is None and oversampling_ratio is None
            and untargeted_high_int_ratio is None):
        de_status = "insufficient_data"
        de_diag = "数据不足"
    elif ce_de_mismatch:
        de_status = "critical"
        de_diag = "exclusion_longer_than_peak_width"
        next_injection_plan.append({
            "axis": "dynamic_exclusion_and_sampling",
            "parameter": f"Dynamic Exclusion Duration & Duty Cycle ({separation_mode} mode)",
            "current_observed": f"Declared DE={decl_de_s:g} s vs median feature span={med_span_s:.1f} s (FWHM ~{fwhm_q['median']} s)",
            "statistical_evidence": (
                f"Dynamic exclusion ({decl_de_s:g} s) is {decl_de_s / max(0.1, med_span_s):.1f}x longer than the "
                f"{med_span_s:.1f} s elution peak width, suppressing closely migrating/co-eluting proteoform isomers."
            ),
            "recommended_setting": f"Shorten Dynamic Exclusion to {rec_de_str} with +/-10 ppm mass tolerance (exclude isotopes ON) and <=1.2 s cycle time",
            "expected_mechanism": "Matches exclusion window to sharp peak width so near-isobaric proteoforms migrating seconds apart are still sampled near apex.",
        })
    elif oversampled_flag:
        de_status = "warning" if (redundant_ms2_fraction or 0) < 0.55 else "critical"
        de_diag = "oversampling_redundant_retriggers"
        next_injection_plan.append({
            "axis": "dynamic_exclusion_and_sampling",
            "parameter": "Dynamic Exclusion Duration & Isotope/Charge-State Exclusion",
            "current_observed": (
                f"Declared DE={decl_de_s if decl_de_s is not None else 'unknown'} s; "
                f"median elution span={med_span_s} s; redundant MS2={(redundant_ms2_fraction or 0) * 100:.1f}%"
            ),
            "statistical_evidence": (
                f"{total_linked_ms2} linked MS2 scans map to only {unique_targeted_feats} unique MS1 features "
                f"({(oversampling_ratio or 0) * 100:.1f}% triggered >=3 times; "
                f"{top_quartile_untargeted}/{top_quartile_total} top-intensity MS1 features never triggered)."
            ),
            "recommended_setting": (
                f"Set Dynamic Exclusion to {rec_de_str} (repeat count=1), enable Exclude Isotopes + Charge-State Exclusion "
                f"(or Targeted Mass Difference / BoxCar / Apex Detection)"
            ),
            "expected_mechanism": (
                "Reallocates wasted repeat MS2 triggers from abundant charge-state ladders onto untargeted co-eluting MS1 proteoforms."
            ),
        })
        if workflow_mode == "top_down" and (redundant_ms2_fraction or 0) >= 0.35:
            software_remediations.append({
                "axis": "dynamic_exclusion_and_sampling",
                "target_tool": "tool:toppic",
                "parameter": "Number of combined spectra (-r) / Feature-grouped spectral averaging",
                "recommended_adjustment": "Test tool:toppic spectral combination or ensure tool:topfd feature file is enabled (-x / Use tool:topfd feature file: True)",
                "rationale": (
                    f"{(redundant_ms2_fraction or 0) * 100:.1f}% of MS2 scans repeatedly sample the same eluting MS1 features; "
                    f"grouping by feature consolidates redundant PrSMs."
                ),
            })
    elif undersampled_flag:
        de_status = "warning"
        de_diag = "undersampling_or_slow_cycle"
        next_injection_plan.append({
            "axis": "dynamic_exclusion_and_sampling",
            "parameter": "Cycle Time Budget & DDA Precursor Prioritization",
            "current_observed": f"Median cycle time={cycle_q['median']} s ({ms2_per_cyc_q['median']} MS2/cycle)",
            "statistical_evidence": (
                f"{top_quartile_untargeted}/{top_quartile_total} ({(untargeted_high_int_ratio or 0) * 100:.1f}%) of "
                f"top-quartile MS1 features were never selected for MS2."
            ),
            "recommended_setting": f"Target cycle time <= {'1.2 s' if separation_mode == 'CE' else '2.5 s'} with Dynamic Exclusion {rec_de_str} and intensity-threshold gating",
            "expected_mechanism": "Increases precursor sampling depth per chromatographic peak before features finish eluting.",
        })

    axes_out["dynamic_exclusion_and_sampling"] = {
        "status": de_status,
        "diagnosis": de_diag,
        "metrics": {
            "separation_mode": separation_mode,
            "declared_dynamic_exclusion_s": decl_de_s,
            "recommended_dynamic_exclusion_range": rec_de_str,
            "cycle_time_s_quantiles": cycle_q,
            "ms2_per_cycle_quantiles": ms2_per_cyc_q,
            "ms1_feature_count": len(ms1_features),
            "feature_elution_span_s_quantiles": span_q,
            "feature_elution_span_s_median": span_q["median"],
            "feature_fwhm_s_quantiles": fwhm_q,
            "ms1_to_ms2_apex_offset_s_quantiles": apex_offset_q,
            "ms2_triggers_per_feature_quantiles": triggers_q,
            "unique_targeted_features": unique_targeted_feats,
            "redundant_ms2_fraction": redundant_ms2_fraction,
            "oversampling_ratio": oversampling_ratio,
            "top_quartile_ms1_features": top_quartile_total,
            "top_quartile_untargeted_features": top_quartile_untargeted,
            "untargeted_high_intensity_feature_ratio": untargeted_high_int_ratio,
        },
        "summary": (
            f"Cycle time median={cycle_q['median']} s ({ms2_per_cyc_q['median']} MS2/cycle), "
            f"MS1 elution span median={span_q['median']} s, oversampling(>3x)={(oversampling_ratio or 0) * 100:.1f}%, "
            f"untargeted top-25% MS1 features={(untargeted_high_int_ratio or 0) * 100:.1f}% ({de_diag})."
        ),
    }

    if mzml_data["ms1_count"] + mzml_data["ms2_count"] == 0:
        for axis in axes_out.values():
            axis["status"] = "insufficient_data"
            axis["diagnosis"] = "数据不足"
            axis["summary"] = "数据不足：谱图列表为空。"
        next_injection_plan.clear()
        software_remediations.clear()

    # Only describe overall balance when all five axes have sufficient data.
    if not next_injection_plan and all(axis["status"] == "normal" for axis in axes_out.values()):
        next_injection_plan.append({
            "axis": "overall_method_balance",
            "parameter": "Current MS Acquisition Method",
            "current_observed": (
                f"MS1 R={ms1_res_med}, MS2 R={ms2_res_med}, IsoWidth={med_iso_w} m/z, "
                f"Max IT ~{effective_ms2_max_it} ms, Energy={cur_ce_str}"
            ),
            "statistical_evidence": "All 5 diagnostic axes fall within expected operating envelopes for this run.",
            "recommended_setting": f"Maintain core MS settings; keep Dynamic Exclusion within {rec_de_str}",
            "expected_mechanism": "Acquisition parameters are statistically balanced against observed precursor density and peak widths.",
        })

    # Compact downsampled scan series (<= 600 points) for HTML inline SVG visualizations
    stride = max(1, len(ms2_scans) // 600)
    sampled_scans = [
        {
            "scan_num": s.scan_num,
            "rt_min": round(s.rt_min, 3),
            "cohort": s.cohort,
            "iit_ms": s.ion_injection_time_ms,
            "pif": round(s.pif, 4) if s.pif is not None else None,
            "iso_width_mz": s.isolation_width_mz,
            "env_width_mz": round(w, 4) if (w := s.estimated_envelope_width_mz) is not None else None,
            "residual_ratio": round(s.residual_precursor_ratio, 4) if s.residual_precursor_ratio is not None else None,
            "fragments": s.deconv_fragment_count if s.deconv_fragment_count is not None else s.raw_peak_count,
            "mass_da": round(s.precursor_mass_da, 1) if s.precursor_mass_da is not None else None,
            "mass_error_ppm": s.mass_error_ppm,
        }
        for s in ms2_scans[::stride]
    ]
    sampled_elution_spans = [round(v, 2) for v in elution_spans_s[::max(1, len(elution_spans_s) // 400)]]

    enrich_axes_with_mechanisms(axes_out)

    return MsAcquisitionDiagnosis(
        mzml_path=str(mzml_p),
        workflow_mode=workflow_mode,
        discovered_files=discovered_files,
        instrument_profile=instrument_profile,
        method_validation=method_validation,
        cohorts=cohorts_block,
        axes=axes_out,
        software_remediations=software_remediations,
        next_injection_plan=next_injection_plan,
        plot_series={
            "ms2_scans_sampled": sampled_scans,
            "ms1_elution_spans_s": sampled_elution_spans,
        },
        warnings=warnings,
    )


# ── Markdown Report Renderer ─────────────────────────────────────────────────

_AXIS_LABELS = {
    "ion_accumulation": "1. Ion Injection Time & Ion Budget (ion_accumulation)",
    "isolation_window": "2. Isolation Window vs Envelope Width & Chimericity (isolation_window)",
    "fragmentation_energy": "3. Fragmentation Energy & Activation Completeness (fragmentation_energy)",
    "resolution_and_calibration": "4. Resolving Power & Mass Calibration (resolution_and_calibration)",
    "dynamic_exclusion_and_sampling": "5. Dynamic Exclusion & Duty Cycle vs Peak Width (dynamic_exclusion_and_sampling)",
}


def _fmt(v: Any, digits: int = 4) -> str:
    if v is None:
        return "N/A"
    if isinstance(v, bool):
        return "Yes" if v else "No"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if not math.isfinite(v):
            return "N/A"
        if v != 0 and (abs(v) >= 1e5 or abs(v) < 1e-4):
            return f"{v:.3e}"
        return f"{round(v, digits):g}"
    return str(v)


def _fmt_pct(v: Optional[float]) -> str:
    if v is None or not math.isfinite(v):
        return "N/A"
    return f"{v * 100:.1f}%"


def render_markdown_report(diag: dict[str, Any]) -> str:
    prof = diag.get("instrument_profile", {})
    cohorts = diag.get("cohorts", {})
    counts = cohorts.get("counts", {})
    rates = cohorts.get("rates", {})
    mval = diag.get("method_validation", {})
    axes = diag.get("axes", {})
    soft = diag.get("software_remediations", [])
    plan = diag.get("next_injection_plan", [])

    mzml_name = Path(diag.get("mzml_path", "sample.mzML")).name
    lines: list[str] = [
        "# MS Acquisition Statistical Diagnosis & Next-Injection Optimization Report",
        "",
        f"- **Dataset**: `{mzml_name}` (`{diag.get('workflow_mode', 'unknown')}` mode)",
        f"- **Instrument / Separation**: `{prof.get('instrument_model', 'unknown')}` · `{prof.get('separation_mode', 'LC')}` ({_fmt(prof.get('gradient_span_min'), 2)} min gradient)",
        f"- **Spectra**: `{prof.get('ms1_count', 0)}` MS1 scans · `{prof.get('ms2_count', 0)}` MS2 scans (MS1 R=`{_fmt(prof.get('ms1_resolution_median'), 0)}`, MS2 R=`{_fmt(prof.get('ms2_resolution_median'), 0)}`, IsoWidth=`{_fmt(prof.get('isolation_width_mz_median'), 2)} m/z`, Energy=`{_fmt(prof.get('collision_energy_median'), 1)}` `{prof.get('energy_unit', '')}`)",
        f"- **MS2 Cohort Partition**: Identified=`{counts.get('identified', 0)}` ({_fmt_pct(rates.get('id_rate'))}) · Unidentified-Deconv=`{counts.get('unidentified_deconv', 0)}` ({_fmt_pct(rates.get('unidentified_deconv_rate'))}) · Empty/Sparse=`{counts.get('empty_or_sparse', 0)}` ({_fmt_pct(rates.get('empty_or_sparse_rate'))})",
        "",
    ]

    if diag.get("warnings"):
        lines.extend(["## Data notes", ""])
        lines.extend(f"- {warning}" for warning in diag["warnings"])
        lines.append("")

    mismatches = mval.get("mismatches") or []
    if mismatches:
        lines.extend(["## Method Declaration vs `.mzML` Header Audit", ""])
        for mm in mismatches:
            lines.append(f"- **MISMATCH (`{mm['parameter']}`)**: {mm['detail']}")
        lines.append("")

    lines.extend([
        "## Five-Axis Statistical Diagnosis Summary",
        "",
        "| Diagnostic Axis | Status | Primary Diagnosis | Key Spectral Evidence |",
        "|---|---|---|---|",
    ])
    for ax_key, title in _AXIS_LABELS.items():
        info = axes.get(ax_key, {})
        lines.append(
            f"| {title} | **{str(info.get('status', 'n/a')).upper()}** | `{info.get('diagnosis', 'n/a')}` | {info.get('summary', '')} |"
        )
    lines.append("")

    comps = cohorts.get("metric_comparisons") or {}
    if comps:
        lines.extend([
            "## Non-Parametric Cohort Discrimination (`Identified` vs `Unidentified`)",
            "",
            "| Scan Metric | Identified Median (IQR) | Unidentified Median (IQR) | Unid-Deconv Median | Sparse Median | Cliff's δ (Magnitude) | Mann-Whitney U p-value |",
            "|---|---|---|---|---|---|---|",
        ])
        for m_name, c in comps.items():
            id_q = c.get("identified", {})
            un_q = c.get("unidentified", {})
            ud_q = c.get("unidentified_deconv", {})
            sp_q = c.get("empty_or_sparse", {})
            d_str = (
                f"{c['cliffs_delta']:+.4f} ({c.get('effect_magnitude', '')})"
                if c.get("cliffs_delta") is not None
                else "N/A"
            )
            lines.append(
                f"| `{m_name}` | {_fmt(id_q.get('median'))} ({_fmt(id_q.get('p25'))}–{_fmt(id_q.get('p75'))}) | "
                f"{_fmt(un_q.get('median'))} ({_fmt(un_q.get('p25'))}–{_fmt(un_q.get('p75'))}) | "
                f"{_fmt(ud_q.get('median'))} | {_fmt(sp_q.get('median'))} | {d_str} | {_fmt(c.get('p_value'), 6)} |"
            )
        lines.append("")

    curves = cohorts.get("conversion_curves") or {}
    if curves:
        lines.extend(["## Quantile-Binned MS2 Identification Conversion Curves", ""])
        for c_name, bins in curves.items():
            parts = [f"{b['label']}: **{b['id_rate']*100:.1f}%** ({b['identified_ms2']}/{b['total_ms2']})" for b in bins]
            lines.append(f"- **`{c_name}`**: " + " → ".join(parts))
        lines.append("")

    lines.extend([
        "## Layer A — Immediate Offline Software Parameter Remediations (No Re-Injection Required)",
        "",
    ])
    if soft:
        lines.extend([
            "| Axis | Target Software | Parameter | Recommended Offline Adjustment | Statistical Rationale |",
            "|---|---|---|---|---|",
        ])
        for item in soft:
            lines.append(
                f"| `{item.get('axis')}` | {item.get('target_tool')} | `{item.get('parameter')}` | "
                f"{item.get('recommended_adjustment')} | {item.get('rationale')} |"
            )
    else:
        lines.append("- No offline recommendations were generated from the available data.")
    lines.append("")

    lines.extend([
        "## Layer B — Next-Injection MS Acquisition Optimization Plan",
        "",
        "| Parameter | Current / Observed | Statistical Evidence from Spectra | Recommended Next-Injection Setting | Expected Mechanism |",
        "|---|---|---|---|---|",
    ])
    for row in plan:
        lines.append(
            f"| **{row.get('parameter')}** | {row.get('current_observed')} | {row.get('statistical_evidence')} | "
            f"**{row.get('recommended_setting')}** | {row.get('expected_mechanism')} |"
        )
    lines.append("")
    return "\n".join(lines)


# ── Self-Contained HTML + Inline SVG Renderer ────────────────────────────────

_COHORT_COLORS = {
    "identified": "#0f766e",
    "unidentified_deconv": "#d97706",
    "empty_or_sparse": "#dc2626",
}


def _svg_iit_by_cohort(diag: dict[str, Any]) -> str:
    w, h = 560, 290
    pad_l, pad_r, pad_t, pad_b = 135, 25, 32, 48
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    scans = diag.get("plot_series", {}).get("ms2_scans_sampled", [])
    iits = [float(s["iit_ms"]) for s in scans if s.get("iit_ms") is not None]
    if not iits:
        return '<svg viewBox="0 0 560 290"><text x="280" y="145" text-anchor="middle" fill="#64748b">No MS:1000927 Ion Injection Time recorded in mzML</text></svg>'

    ia_m = diag.get("axes", {}).get("ion_accumulation", {}).get("metrics", {})
    max_it = ia_m.get("effective_ms2_max_it_ms") or max(iits)
    x_max = max(max(iits), float(max_it)) * 1.06 or 1.0

    def sx(val: float) -> float:
        return pad_l + (max(0.0, min(x_max, val)) / x_max) * pw

    elems = [
        f'<svg viewBox="0 0 {w} {h}" class="diag-svg" role="img" aria-label="IIT distribution by cohort">',
        f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>',
        f'<text x="{w/2:.0f}" y="20" text-anchor="middle" font-size="13" font-weight="600" fill="#0f172a">MS2 Ion Injection Time (ms) by Cohort &amp; Ceiling</text>',
    ]
    for tick_i in range(6):
        tv = x_max * tick_i / 5.0
        tx = sx(tv)
        elems.append(f'<line x1="{tx:.1f}" y1="{pad_t}" x2="{tx:.1f}" y2="{pad_t+ph}" stroke="#e2e8f0" stroke-dasharray="2,2"/>')
        elems.append(f'<text x="{tx:.1f}" y="{pad_t+ph+16}" text-anchor="middle" font-size="10" fill="#475569">{tv:.0f}</text>')
    elems.append(f'<text x="{pad_l+pw/2:.0f}" y="{h-8}" text-anchor="middle" font-size="11" fill="#334155">Ion Injection Time (ms)</text>')

    if max_it:
        cx = sx(0.95 * float(max_it))
        elems.append(f'<line x1="{cx:.1f}" y1="{pad_t}" x2="{cx:.1f}" y2="{pad_t+ph}" stroke="#dc2626" stroke-width="1.5" stroke-dasharray="4,3"/>')
        elems.append(f'<text x="{cx-4:.1f}" y="{pad_t+13}" text-anchor="end" font-size="9.5" fill="#dc2626">0.95×MaxIT ({0.95*float(max_it):.0f} ms)</text>')

    cohort_rows = [
        ("identified", "Identified (1% FDR)"),
        ("unidentified_deconv", "Unid. Deconv (>=5 pk)"),
        ("empty_or_sparse", "Empty / Sparse (<5 pk)"),
    ]
    comp_iit = diag.get("cohorts", {}).get("metric_comparisons", {}).get("ion_injection_time_ms", {})
    for idx, (ckey, clabel) in enumerate(cohort_rows):
        cy = pad_t + (idx + 0.5) * (ph / 3.0)
        color = _COHORT_COLORS[ckey]
        elems.append(f'<text x="{pad_l-8}" y="{cy+4:.1f}" text-anchor="end" font-size="10.5" font-weight="500" fill="#1e293b">{html.escape(clabel)}</text>')
        q = comp_iit.get(ckey, {})
        if q.get("n", 0) > 0 and q.get("p25") is not None and q.get("p75") is not None:
            x10, x25, x50, x75, x90 = sx(q["p10"]), sx(q["p25"]), sx(q["median"]), sx(q["p75"]), sx(q["p90"])
            elems.append(f'<line x1="{x10:.1f}" y1="{cy:.1f}" x2="{x90:.1f}" y2="{cy:.1f}" stroke="{color}" stroke-width="1.6"/>')
            bw = max(2.5, x75 - x25)
            elems.append(f'<rect x="{x25:.1f}" y="{cy-13:.1f}" width="{bw:.1f}" height="26" fill="{color}" fill-opacity="0.22" stroke="{color}" stroke-width="1.5" rx="2"/>')
            elems.append(f'<line x1="{x50:.1f}" y1="{cy-14:.1f}" x2="{x50:.1f}" y2="{cy+14:.1f}" stroke="{color}" stroke-width="2.6"/>')
        pts = [s for s in scans if s.get("cohort") == ckey and s.get("iit_ms") is not None]
        for j, pt in enumerate(pts):
            jitter = ((j * 37) % 19 - 9) * 0.9
            px = sx(float(pt["iit_ms"]))
            elems.append(
                f'<circle class="pt-cohort-{ckey}" cx="{px:.1f}" cy="{cy+jitter:.1f}" r="2.3" fill="{color}" fill-opacity="0.55">'
                f'<title>Scan {pt["scan_num"]}: IIT={pt["iit_ms"]} ms ({ckey})</title></circle>'
            )
    elems.append("</svg>")
    return "\n".join(elems)


def _svg_pif_vs_isolation(diag: dict[str, Any]) -> str:
    w, h = 560, 290
    pad_l, pad_r, pad_t, pad_b = 54, 24, 32, 48
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    scans = [
        s for s in diag.get("plot_series", {}).get("ms2_scans_sampled", [])
        if s.get("pif") is not None and (s.get("iso_width_mz") or 0) > 0
    ]
    if not scans:
        return '<svg viewBox="0 0 560 290"><text x="280" y="145" text-anchor="middle" fill="#64748b">No parent-MS1 PIF / isolation window points available</text></svg>'

    ratios = [
        (float(s["iso_width_mz"]) / float(s["env_width_mz"])) if (s.get("env_width_mz") or 0) > 0 else float(s["iso_width_mz"])
        for s in scans
    ]
    has_env = any((s.get("env_width_mz") or 0) > 0 for s in scans)
    x_max = min(8.0, max(2.5, max(ratios) * 1.08))

    def sx(v: float) -> float:
        return pad_l + (max(0.0, min(x_max, v)) / x_max) * pw

    def sy(pif: float) -> float:
        return pad_t + (1.0 - max(0.0, min(1.0, pif))) * ph

    elems = [
        f'<svg viewBox="0 0 {w} {h}" class="diag-svg" role="img" aria-label="PIF vs isolation ratio">',
        f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>',
        f'<text x="{w/2:.0f}" y="20" text-anchor="middle" font-size="13" font-weight="600" fill="#0f172a">Parent Ion Fraction (PIF) vs {"Isolation / Envelope Width Ratio" if has_env else "Isolation Width (m/z)"}</text>',
    ]
    # Shaded diagnostic regions
    if has_env and 1.15 < x_max:
        clip_w = sx(1.15) - pad_l
        elems.append(f'<rect x="{pad_l}" y="{pad_t}" width="{clip_w:.1f}" height="{ph}" fill="#fee2e2" fill-opacity="0.45"/>')
        elems.append(f'<text x="{pad_l+4}" y="{pad_t+14}" font-size="9.5" fill="#b91c1c">Clipping (&lt;1.15x)</text>')
    y50 = sy(0.50)
    elems.append(f'<rect x="{pad_l}" y="{y50:.1f}" width="{pw}" height="{pad_t+ph-y50:.1f}" fill="#fef3c7" fill-opacity="0.40"/>')
    elems.append(f'<line x1="{pad_l}" y1="{y50:.1f}" x2="{pad_l+pw}" y2="{y50:.1f}" stroke="#d97706" stroke-dasharray="4,3"/>')
    elems.append(f'<text x="{pad_l+pw-6}" y="{y50+13:.1f}" text-anchor="end" font-size="9.5" fill="#b45309">Chimeric PIF &lt; 0.50</text>')

    for tick_i in range(6):
        yv = tick_i / 5.0
        ty = sy(yv)
        elems.append(f'<text x="{pad_l-7}" y="{ty+3:.1f}" text-anchor="end" font-size="10" fill="#475569">{yv:.1f}</text>')
        xv = x_max * tick_i / 5.0
        tx = sx(xv)
        elems.append(f'<text x="{tx:.1f}" y="{pad_t+ph+16}" text-anchor="middle" font-size="10" fill="#475569">{xv:.2g}</text>')

    xlab = "Isolation Width / Precursor Envelope Width (x)" if has_env else "Isolation Width (m/z)"
    elems.append(f'<text x="{pad_l+pw/2:.0f}" y="{h-8}" text-anchor="middle" font-size="11" fill="#334155">{xlab}</text>')
    elems.append(f'<text x="15" y="{pad_t+ph/2:.0f}" text-anchor="middle" font-size="11" fill="#334155" transform="rotate(-90 15 {pad_t+ph/2:.0f})">Parent Ion Fraction (PIF)</text>')

    for s, rx in zip(scans, ratios):
        ck = s.get("cohort", "empty_or_sparse")
        col = _COHORT_COLORS.get(ck, "#64748b")
        elems.append(
            f'<circle class="pt-cohort-{ck}" cx="{sx(rx):.1f}" cy="{sy(float(s["pif"])):.1f}" r="2.8" fill="{col}" fill-opacity="0.68">'
            f'<title>Scan {s["scan_num"]}: PIF={s["pif"]}, ratio={rx:.2f}x ({ck})</title></circle>'
        )
    elems.append("</svg>")
    return "\n".join(elems)


def _svg_residual_vs_fragments(diag: dict[str, Any]) -> str:
    w, h = 560, 290
    pad_l, pad_r, pad_t, pad_b = 54, 24, 32, 48
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    scans = [
        s for s in diag.get("plot_series", {}).get("ms2_scans_sampled", [])
        if s.get("residual_ratio") is not None and s.get("fragments") is not None
    ]
    if not scans:
        return '<svg viewBox="0 0 560 290"><text x="280" y="145" text-anchor="middle" fill="#64748b">No MS2 residual precursor / fragment points available</text></svg>'

    frags = [float(s["fragments"]) for s in scans]
    y_max = max(20.0, sorted(frags)[min(len(frags) - 1, int(0.98 * len(frags)))] * 1.10)

    def sx(r: float) -> float:
        return pad_l + max(0.0, min(1.0, r)) * pw

    def sy(f: float) -> float:
        return pad_t + (1.0 - max(0.0, min(y_max, f)) / y_max) * ph

    elems = [
        f'<svg viewBox="0 0 {w} {h}" class="diag-svg" role="img" aria-label="Residual precursor vs fragment count">',
        f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>',
        f'<text x="{w/2:.0f}" y="20" text-anchor="middle" font-size="13" font-weight="600" fill="#0f172a">MS2 Residual Precursor Ratio vs Fragment Yield</text>',
    ]
    x25 = sx(0.25)
    elems.append(f'<rect x="{x25:.1f}" y="{pad_t}" width="{pad_l+pw-x25:.1f}" height="{ph}" fill="#ffedd5" fill-opacity="0.45"/>')
    elems.append(f'<line x1="{x25:.1f}" y1="{pad_t}" x2="{x25:.1f}" y2="{pad_t+ph}" stroke="#ea580c" stroke-dasharray="4,3"/>')
    elems.append(f'<text x="{pad_l+pw-6}" y="{pad_t+14}" text-anchor="end" font-size="9.5" fill="#c2410c">Under-fragmented (&gt;25% intact)</text>')

    for tick_i in range(6):
        xv = tick_i / 5.0
        tx = sx(xv)
        elems.append(f'<text x="{tx:.1f}" y="{pad_t+ph+16}" text-anchor="middle" font-size="10" fill="#475569">{xv*100:.0f}%</text>')
        yv = y_max * tick_i / 5.0
        ty = sy(yv)
        elems.append(f'<text x="{pad_l-7}" y="{ty+3:.1f}" text-anchor="end" font-size="10" fill="#475569">{yv:.0f}</text>')

    elems.append(f'<text x="{pad_l+pw/2:.0f}" y="{h-8}" text-anchor="middle" font-size="11" fill="#334155">Residual Unfragmented Precursor Intensity Ratio</text>')
    elems.append(f'<text x="15" y="{pad_t+ph/2:.0f}" text-anchor="middle" font-size="11" fill="#334155" transform="rotate(-90 15 {pad_t+ph/2:.0f})">Fragments per MS2</text>')

    for s in scans:
        ck = s.get("cohort", "empty_or_sparse")
        col = _COHORT_COLORS.get(ck, "#64748b")
        elems.append(
            f'<circle class="pt-cohort-{ck}" cx="{sx(float(s["residual_ratio"])):.1f}" cy="{sy(float(s["fragments"])):.1f}" r="2.8" fill="{col}" fill-opacity="0.68">'
            f'<title>Scan {s["scan_num"]}: Residual={float(s["residual_ratio"])*100:.1f}%, Fragments={s["fragments"]} ({ck})</title></circle>'
        )
    elems.append("</svg>")
    return "\n".join(elems)


def _svg_elution_vs_exclusion(diag: dict[str, Any]) -> str:
    w, h = 560, 290
    pad_l, pad_r, pad_t, pad_b = 54, 24, 32, 48
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    spans = [float(v) for v in diag.get("plot_series", {}).get("ms1_elution_spans_s", []) if v > 0]
    de_m = diag.get("axes", {}).get("dynamic_exclusion_and_sampling", {}).get("metrics", {})
    decl_de = de_m.get("declared_dynamic_exclusion_s")
    cyc_med = (de_m.get("cycle_time_s_quantiles") or {}).get("median")

    if not spans:
        return (
            f'<svg viewBox="0 0 {w} {h}" class="diag-svg"><rect x="40" y="32" width="480" height="210" fill="#f8fafc" stroke="#cbd5e1"/>'
            f'<text x="280" y="125" text-anchor="middle" font-size="12" fill="#334155">No MS1 feature elution table provided</text>'
            f'<text x="280" y="152" text-anchor="middle" font-size="11" fill="#64748b">Observed Median Cycle Time: {_fmt(cyc_med, 2)} s | Declared DE: {_fmt(decl_de, 1)} s</text></svg>'
        )

    p95_span = sorted(spans)[min(len(spans) - 1, int(0.95 * len(spans)))]
    x_max = max(20.0, p95_span * 1.25, float(decl_de or 0) * 1.15, float(cyc_med or 0) * 1.3)
    n_bins = 16
    counts = [0] * n_bins
    for sp in spans:
        b = min(n_bins - 1, int((min(sp, x_max * 0.999) / x_max) * n_bins))
        counts[b] += 1
    max_c = max(counts) or 1

    def sx(v: float) -> float:
        return pad_l + (max(0.0, min(x_max, v)) / x_max) * pw

    elems = [
        f'<svg viewBox="0 0 {w} {h}" class="diag-svg" role="img" aria-label="Elution peak width vs dynamic exclusion">',
        f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>',
        f'<text x="{w/2:.0f}" y="20" text-anchor="middle" font-size="13" font-weight="600" fill="#0f172a">MS1 Elution Peak Span (s) vs Cycle Time &amp; Dynamic Exclusion</text>',
    ]
    bw = pw / n_bins
    for i, cnt in enumerate(counts):
        bh = (cnt / max_c) * (ph - 18)
        bx = pad_l + i * bw + 1.5
        by = pad_t + ph - bh
        elems.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{max(2.0, bw-3.0):.1f}" height="{bh:.1f}" fill="#3b82f6" fill-opacity="0.55" stroke="#2563eb"><title>Count={cnt}</title></rect>')

    if cyc_med:
        cx = sx(float(cyc_med))
        elems.append(f'<line x1="{cx:.1f}" y1="{pad_t}" x2="{cx:.1f}" y2="{pad_t+ph}" stroke="#0f766e" stroke-width="2" stroke-dasharray="5,3"/>')
        elems.append(f'<text x="{cx+4:.1f}" y="{pad_t+15}" font-size="9.5" font-weight="600" fill="#0f766e">Cycle ({float(cyc_med):.1f}s)</text>')
    if decl_de:
        dx = sx(float(decl_de))
        elems.append(f'<line x1="{dx:.1f}" y1="{pad_t}" x2="{dx:.1f}" y2="{pad_t+ph}" stroke="#dc2626" stroke-width="2"/>')
        elems.append(f'<text x="{dx-4:.1f}" y="{pad_t+29}" text-anchor="end" font-size="9.5" font-weight="600" fill="#dc2626">Declared DE ({float(decl_de):.0f}s)</text>')

    for tick_i in range(6):
        xv = x_max * tick_i / 5.0
        tx = sx(xv)
        elems.append(f'<text x="{tx:.1f}" y="{pad_t+ph+16}" text-anchor="middle" font-size="10" fill="#475569">{xv:.0f}s</text>')
    elems.append(f'<text x="{pad_l+pw/2:.0f}" y="{h-8}" text-anchor="middle" font-size="11" fill="#334155">MS1 Feature Elution Span (seconds) · Recommended DE: {html.escape(str(de_m.get("recommended_dynamic_exclusion_range", "")))}</text>')
    elems.append(f'<text x="15" y="{pad_t+ph/2:.0f}" text-anchor="middle" font-size="11" fill="#334155" transform="rotate(-90 15 {pad_t+ph/2:.0f})">MS1 Features</text>')
    elems.append("</svg>")
    return "\n".join(elems)


def render_html_report(diag: dict[str, Any]) -> str:
    prof = diag.get("instrument_profile", {})
    cohorts = diag.get("cohorts", {})
    counts = cohorts.get("counts", {})
    rates = cohorts.get("rates", {})
    axes = diag.get("axes", {})
    soft = diag.get("software_remediations", [])
    plan = diag.get("next_injection_plan", [])
    mismatches = (diag.get("method_validation") or {}).get("mismatches") or []
    mzml_name = html.escape(Path(diag.get("mzml_path", "sample.mzML")).name)

    def _badge(status: str) -> str:
        s = (status or "normal").lower()
        cls = "b-crit" if s == "critical" else ("b-warn" if s == "warning" else ("b-ok" if s == "normal" else "b-neutral"))
        return f'<span class="badge {cls}">{html.escape(s.upper())}</span>'

    axis_rows_html = "".join(
        f"<tr><td><strong>{html.escape(_AXIS_LABELS.get(k, k))}</strong></td>"
        f"<td>{_badge(v.get('status', 'normal'))}</td>"
        f"<td><code>{html.escape(str(v.get('diagnosis', '')))}</code></td>"
        f"<td>{html.escape(str(v.get('summary', '')))}</td></tr>"
        for k, v in axes.items()
    )

    comp_rows_html = ""
    for m_name, c in (cohorts.get("metric_comparisons") or {}).items():
        id_q, un_q = c.get("identified", {}), c.get("unidentified", {})
        ud_q, sp_q = c.get("unidentified_deconv", {}), c.get("empty_or_sparse", {})
        delta_s = f"{c['cliffs_delta']:+.4f} ({c.get('effect_magnitude', '')})" if c.get("cliffs_delta") is not None else "N/A"
        comp_rows_html += (
            f"<tr><td><code>{html.escape(m_name)}</code></td>"
            f"<td>{_fmt(id_q.get('median'))} <span class='muted'>({_fmt(id_q.get('p25'))}–{_fmt(id_q.get('p75'))})</span></td>"
            f"<td>{_fmt(un_q.get('median'))} <span class='muted'>({_fmt(un_q.get('p25'))}–{_fmt(un_q.get('p75'))})</span></td>"
            f"<td>{_fmt(ud_q.get('median'))}</td><td>{_fmt(sp_q.get('median'))}</td>"
            f"<td><strong>{html.escape(delta_s)}</strong></td><td>{_fmt(c.get('p_value'), 6)}</td></tr>"
        )

    soft_rows_html = "".join(
        f"<tr><td><code>{html.escape(str(r.get('axis')))}</code></td>"
        f"<td>{html.escape(str(r.get('target_tool')))}</td>"
        f"<td><code>{html.escape(str(r.get('parameter')))}</code></td>"
        f"<td><strong>{html.escape(str(r.get('recommended_adjustment')))}</strong></td>"
        f"<td>{html.escape(str(r.get('rationale')))}</td></tr>"
        for r in soft
    ) or "<tr><td colspan='5'>No offline recommendations were generated from the available data.</td></tr>"

    plan_rows_html = "".join(
        f"<tr><td><strong>{html.escape(str(r.get('parameter')))}</strong></td>"
        f"<td>{html.escape(str(r.get('current_observed')))}</td>"
        f"<td>{html.escape(str(r.get('statistical_evidence')))}</td>"
        f"<td class='rec-cell'>{html.escape(str(r.get('recommended_setting')))}</td>"
        f"<td>{html.escape(str(r.get('expected_mechanism')))}</td></tr>"
        for r in plan
    )

    mm_html = ""
    if mismatches:
        items = "".join(f"<li><strong>{html.escape(m['label'])}</strong>: {html.escape(m['detail'])}</li>" for m in mismatches)
        mm_html = f"<div class='alert-box'><h3>Method Declaration vs .mzML Header Discrepancies</h3><ul>{items}</ul></div>"

    warnings_html = ""
    if diag.get("warnings"):
        items = "".join(f"<li>{html.escape(str(w))}</li>" for w in diag["warnings"])
        warnings_html = f"<div class='alert-box'><h3>Data notes</h3><ul>{items}</ul></div>"

    svg1 = _svg_iit_by_cohort(diag)
    svg2 = _svg_pif_vs_isolation(diag)
    svg3 = _svg_residual_vs_fragments(diag)
    svg4 = _svg_elution_vs_exclusion(diag)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>MS Acquisition Diagnosis — {mzml_name}</title>
<style>
  :root {{ --bg:#f8fafc; --card:#ffffff; --ink:#0f172a; --muted:#64748b; --border:#e2e8f0; --accent:#0f766e; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:28px 20px 48px; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--ink); line-height:1.5; }}
  .wrap {{ max-width:1200px; margin:0 auto; }}
  header {{ background:linear-gradient(135deg,#0f172a,#1e293b); color:#fff; padding:24px 28px; border-radius:12px; margin-bottom:20px; }}
  header h1 {{ margin:0 0 6px; font-size:21px; }}
  header p {{ margin:0; color:#cbd5e1; font-size:13.5px; }}
  .kpi-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(175px,1fr)); gap:12px; margin-bottom:20px; }}
  .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px 16px; }}
  .kpi .lbl {{ font-size:11.5px; text-transform:uppercase; letter-spacing:.04em; color:var(--muted); }}
  .kpi .val {{ font-size:22px; font-weight:700; margin-top:4px; }}
  .kpi .sub {{ font-size:12px; color:var(--muted); margin-top:2px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:20px 22px; margin-bottom:20px; }}
  .card h2 {{ margin:0 0 12px; font-size:16.5px; border-bottom:1px solid var(--border); padding-bottom:8px; }}
  .alert-box {{ background:#fef2f2; border:1px solid #fecaca; color:#991b1b; border-radius:10px; padding:14px 18px; margin-bottom:20px; }}
  .alert-box h3 {{ margin:0 0 6px; font-size:14.5px; }}
  .alert-box ul {{ margin:0; padding-left:20px; font-size:13.5px; }}
  .plot-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(480px,1fr)); gap:16px; }}
  .plot-card {{ border:1px solid var(--border); border-radius:10px; padding:10px; background:#fff; }}
  .diag-svg {{ width:100%; height:auto; display:block; }}
  .toolbar {{ display:flex; gap:8px; align-items:center; flex-wrap:wrap; margin-bottom:12px; font-size:12.5px; }}
  .filter-btn {{ border:1px solid #cbd5e1; background:#f8fafc; color:#1e293b; border-radius:6px; padding:5px 11px; cursor:pointer; font-size:12px; font-weight:500; }}
  .filter-btn.active {{ background:#0f172a; color:#fff; border-color:#0f172a; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ text-align:left; padding:9px 10px; border-bottom:1px solid var(--border); vertical-align:top; }}
  th {{ background:#f1f5f9; font-weight:600; color:#334155; }}
  .rec-cell {{ color:#0f766e; font-weight:600; background:#f0fdfa; }}
  .muted {{ color:var(--muted); font-size:12px; }}
  .badge {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:700; }}
  .b-ok {{ background:#dcfce7; color:#166534; }}
  .b-warn {{ background:#fef3c7; color:#92400e; }}
  .b-crit {{ background:#fee2e2; color:#991b1b; }}
  .b-neutral {{ background:#e2e8f0; color:#334155; }}
  code {{ background:#f1f5f9; padding:1px 5px; border-radius:4px; font-size:12px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Offline MS Acquisition Statistical Diagnosis &amp; Next-Injection Optimization</h1>
    <p>File: <strong>{mzml_name}</strong> · Instrument: {html.escape(str(prof.get("instrument_model", "Unknown")))} · Mode: {html.escape(str(diag.get("workflow_mode", "")))} ({html.escape(str(prof.get("separation_mode", "LC")))}, {_fmt(prof.get("gradient_span_min"), 2)} min)</p>
  </header>

  <div class="kpi-grid">
    <div class="kpi"><div class="lbl">MS1 / MS2 Spectra</div><div class="val">{prof.get("ms1_count", 0)} / {prof.get("ms2_count", 0)}</div><div class="sub">R1={_fmt(prof.get("ms1_resolution_median"), 0)} · R2={_fmt(prof.get("ms2_resolution_median"), 0)}</div></div>
    <div class="kpi"><div class="lbl">MS2 ID Conversion</div><div class="val">{_fmt_pct(rates.get("id_rate"))}</div><div class="sub">{counts.get("identified", 0)} identified / {counts.get("total_ms2", 0)} MS2</div></div>
    <div class="kpi"><div class="lbl">Unidentified Deconv</div><div class="val">{counts.get("unidentified_deconv", 0)}</div><div class="sub">{_fmt_pct(rates.get("unidentified_deconv_rate"))} (&gt;=5 fragments, no ID)</div></div>
    <div class="kpi"><div class="lbl">MS2 IIT Ceiling Hit</div><div class="val">{_fmt_pct((axes.get("ion_accumulation", {}).get("metrics") or {}).get("ms2_ceiling_hit_rate"))}</div><div class="sub">Max IT ~{_fmt((axes.get("ion_accumulation", {}).get("metrics") or {}).get("effective_ms2_max_it_ms"), 1)} ms</div></div>
    <div class="kpi"><div class="lbl">Median Parent PIF</div><div class="val">{_fmt((axes.get("isolation_window", {}).get("metrics") or {}).get("pif_median"), 3)}</div><div class="sub">Iso width {_fmt(prof.get("isolation_width_mz_median"), 2)} m/z</div></div>
  </div>

  {mm_html}
  {warnings_html}

  <div class="card">
    <h2>Five-Axis Statistical Diagnosis</h2>
    <table>
      <thead><tr><th>Axis</th><th>Status</th><th>Diagnosis</th><th>Statistical Summary</th></tr></thead>
      <tbody>{axis_rows_html}</tbody>
    </table>
  </div>

  <div class="card">
    <h2>Scan-Level Spectral Distributions &amp; Cohort Separation</h2>
    <div class="toolbar">
      <span><strong>Filter MS2 Cohort Points:</strong></span>
      <button class="filter-btn active" onclick="filterCohort('all', this)">All MS2 ({counts.get("total_ms2", 0)})</button>
      <button class="filter-btn" onclick="filterCohort('identified', this)" style="border-left:4px solid #0f766e">Identified ({counts.get("identified", 0)})</button>
      <button class="filter-btn" onclick="filterCohort('unidentified_deconv', this)" style="border-left:4px solid #d97706">Unid. Deconv ({counts.get("unidentified_deconv", 0)})</button>
      <button class="filter-btn" onclick="filterCohort('empty_or_sparse', this)" style="border-left:4px solid #dc2626">Empty / Sparse ({counts.get("empty_or_sparse", 0)})</button>
    </div>
    <div class="plot-grid">
      <div class="plot-card">{svg1}</div>
      <div class="plot-card">{svg2}</div>
      <div class="plot-card">{svg3}</div>
      <div class="plot-card">{svg4}</div>
    </div>
  </div>

  <div class="card">
    <h2>Non-Parametric Cohort Discrimination (Identified vs Unidentified MS2)</h2>
    <table>
      <thead><tr><th>Metric</th><th>Identified Median (IQR)</th><th>Unidentified Median (IQR)</th><th>Unid-Deconv Med</th><th>Sparse Med</th><th>Cliff&apos;s &delta;</th><th>MWU Two-Sided p</th></tr></thead>
      <tbody>{comp_rows_html}</tbody>
    </table>
  </div>

  <div class="card">
    <h2>Layer A — Immediate Offline Software Parameter Remediations (Zero Re-Injection)</h2>
    <table>
      <thead><tr><th>Axis</th><th>Software</th><th>Parameter</th><th>Recommended Adjustment</th><th>Statistical Rationale</th></tr></thead>
      <tbody>{soft_rows_html}</tbody>
    </table>
  </div>

  <div class="card">
    <h2>Layer B — Next-Injection MS Instrument Parameter Optimization Plan</h2>
    <table>
      <thead><tr><th>MS Parameter</th><th>Current / Observed</th><th>Statistical Evidence from Spectra</th><th>Recommended Next-Injection Setting</th><th>Expected Mechanism</th></tr></thead>
      <tbody>{plan_rows_html}</tbody>
    </table>
  </div>
</div>
<script>
function filterCohort(target, btn) {{
  document.querySelectorAll('.filter-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  ['identified', 'unidentified_deconv', 'empty_or_sparse'].forEach(c => {{
    const show = (target === 'all' || target === c);
    document.querySelectorAll('.pt-cohort-' + c).forEach(el => {{
      el.style.display = show ? '' : 'none';
    }});
  }});
}}
</script>
</body>
</html>
"""


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline MS acquisition parameter statistical diagnosis & next-injection optimizer."
    )
    parser.add_argument("--mzml", required=True, help="Path to input .mzML file")
    parser.add_argument("--run-dir", help="Directory to auto-discover tool:topfd/tool:toppic or psm.tsv outputs")
    parser.add_argument("--msalign", default=None, help="Explicit path to *_ms2.msalign")
    parser.add_argument("--ms2-feature", default=None, help="Explicit path to *_ms2.feature")
    parser.add_argument("--ms1-feature", default=None, help="Explicit path to *_ms1.feature")
    parser.add_argument("--prsm-tsv", default=None, help="Explicit path to *_toppic_prsm*.tsv")
    parser.add_argument("--proteoform-tsv", default=None, help="Explicit path to *_toppic_proteoform*.tsv")
    parser.add_argument("--psm-tsv", default=None, help="Explicit path to Bottom-Up psm.tsv / report.tsv")
    parser.add_argument("--method-json", default=None, help="Path to JSON file with declared MS method parameters")
    parser.add_argument("--method", default=None, help="Inline JSON string with declared MS method parameters")
    parser.add_argument("--fdr-cutoff", type=float, default=0.01, help="Spectrum Q-value / FDR cutoff (default: 0.01)")
    parser.add_argument("--min-deconv-fragments", type=int, default=5, help="Minimum peaks for non-sparse MS2 cohort")
    parser.add_argument(
        "--out-dir",
        default=DEFAULT_OUT_DIR,
        help=f"Output directory for JSON, Markdown, and HTML reports (default: {DEFAULT_OUT_DIR})",
    )
    parser.add_argument(
        "--html",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Generate interactive ms_diagnosis_report.html (default: enabled; pass --no-html to skip)",
    )
    args = parser.parse_args(argv)

    workspace = Path.cwd().resolve()
    inputs = [
        v for v in (
            args.mzml, args.msalign, args.ms2_feature, args.ms1_feature, args.prsm_tsv,
            args.proteoform_tsv, args.psm_tsv, args.method_json,
        )
        if v is not None
    ]
    try:
        out_dir = resolve_and_validate_out_dir(args.out_dir, workspace, inputs)
        method_params = parse_method_args(args.method_json, args.method)
        result = diagnose_ms_acquisition(
            args.mzml,
            run_dir=args.run_dir,
            msalign_path=args.msalign,
            ms2_feature_path=args.ms2_feature,
            ms1_feature_path=args.ms1_feature,
            prsm_tsv_path=args.prsm_tsv,
            proteoform_tsv_path=args.proteoform_tsv,
            psm_tsv_path=args.psm_tsv,
            method_params=method_params,
            fdr_cutoff=args.fdr_cutoff,
            min_deconv_fragments=args.min_deconv_fragments,
        )
        payload = result.to_dict()
        discovered = [v for v in payload["discovered_files"].values() if v is not None]
        resolve_and_validate_out_dir(args.out_dir, workspace, inputs + discovered)
        receipt = write_diagnosis_outputs(
            out_dir, payload, write_html=args.html,
            render_md_fn=render_markdown_report, render_html_fn=render_html_report,
        )
    except MzmlNotFoundError as exc:
        return emit_error("MZML_NOT_FOUND", exc.message, exc.next_step, field=exc.field)
    except MzmlUnreadableError as exc:
        return emit_error("MZML_UNREADABLE", exc.message, exc.next_step, field=exc.field)
    except NoMs2ScansError as exc:
        return emit_error("NO_MS2_SCANS", exc.message, exc.next_step, field=exc.field)
    except MethodJsonInvalidError as exc:
        return emit_error("METHOD_JSON_INVALID", exc.message, exc.next_step, field=exc.field)
    except ResultTableUnreadableError as exc:
        return emit_error("RESULT_TABLE_UNREADABLE", exc.message, exc.next_step, field=exc.field)
    except OutPathOutsideWorkspaceError as exc:
        return emit_error("OUT_PATH_OUTSIDE_WORKSPACE", exc.message, exc.next_step, field=exc.field)
    except OutputPathConflictError as exc:
        return emit_error("OUTPUT_PATH_CONFLICT", exc.message, exc.next_step, field=exc.field)

    next_msg = f"Read {receipt['markdown_report']} for the statistical evidence and remediation tables."
    if receipt.get("html_report"):
        next_msg = (
            f"Register {receipt['html_report']} with create_artifact first; "
            f"read {receipt['markdown_report']} for detailed evidence."
        )
    return emit_ok(receipt, next=next_msg)


if __name__ == "__main__":
    raise SystemExit(main())
