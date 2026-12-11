"""Confined FASTA/variant-table I/O and targeted SAV vs PTM disambiguation parser."""
from __future__ import annotations

import math
import os
import re
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePath
from typing import Any

from topdown_agent.runtime.experimentalist import sav_table, variant_fasta
from topdown_agent.service import beneath_io

from ..contracts import EvidenceRecord
from ..protocols import ParsedResult
from ..ptm_catalog import PtmCatalog, default_ptm_catalog
from ._tsv_io import parse_finite_float, parse_optional_int, read_tsv_table, row_passes_cutoff

MAX_FASTA_BYTES = 128 * 1024 * 1024
MAX_VARIANT_TABLE_BYTES = 16 * 1024 * 1024
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
_VAR_PIPE_RE = re.compile(r"^(?P<base>.+)\|VAR_(?P<ref>[A-Z])(?P<pos>\d+)(?P<alt>[A-Z])$")
_VAR_PREFIX_RE = re.compile(r"^var\|(?P<base>.+)\|(?P<ref>[A-Z])(?P<pos>\d+)(?P<alt>[A-Z])$")
_MOD_BRACKET_RE = re.compile(r"\[([^\]]+)\]")
_MIN_EVALUE = 1e-300
_FRAG_SUPPORT_KEYS = frozenset({
    "# matched fragments", "#matchedfragments", "# matched fragment ions",
    "#matched fragment ions", "matched fragments", "matched fragment ions", "fragment support",
})


def _open_confined_regular_fd(
    target_path: Path,
    *,
    anchor: str | Path | None,
    max_bytes: int,
    label: str,
) -> int:
    raw = os.fspath(target_path)
    if not raw or "\x00" in raw or ".." in PurePath(raw).parts:
        raise beneath_io.BeneathPathError(f"unsafe {label} path: {raw!r}")

    def _open() -> int:
        if anchor is not None:
            anchor_path = Path(anchor)
            rel = (
                beneath_io.rel_from_path(anchor_path, target_path)
                if target_path.is_absolute()
                else "/".join(beneath_io.split_rel(target_path))
            )
            with beneath_io.open_root(anchor_path, anchor=anchor_path) as rfd:
                fd = beneath_io.open_file(rfd, rel, os.O_RDONLY | _O_NONBLOCK)
        else:
            fd = beneath_io.open_file(target_path.parent, target_path.name, os.O_RDONLY | _O_NONBLOCK)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise beneath_io.BeneathPathError(f"{label} is not a regular file: {target_path.name!r}")
            if st.st_size > max_bytes:
                raise ValueError(f"{label} exceeds max allowed size ({st.st_size} > {max_bytes} bytes)")
        except BaseException:
            os.close(fd)
            raise
        return fd

    return int(beneath_io.call_with_anchor(anchor, _open))


def read_confined_text(
    path: Path | str,
    *,
    anchor: str | Path | None = None,
    max_bytes: int = MAX_VARIANT_TABLE_BYTES,
    label: str = "file",
) -> str:
    """Read a regular UTF-8 text file strictly beneath *anchor* enforcing exact byte cap."""
    fd = _open_confined_regular_fd(Path(path), anchor=anchor, max_bytes=max_bytes, label=label)
    with os.fdopen(fd, "rb") as fh:
        raw = fh.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ValueError(f"{label} exceeds max allowed size (> {max_bytes} bytes)")
    return raw.decode("utf-8", errors="replace")


def parse_fasta_text(text: str, *, label: str = "FASTA") -> list[tuple[str, str]]:
    """Parse ``(header, sequence)`` pairs from FASTA text and reject malformed inputs."""
    records: list[tuple[str, str]] = []
    header: str | None = None
    chunks: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            if header is not None:
                records.append((header, "".join(chunks).upper()))
            header = line[1:].strip()
            chunks = []
        elif header is None:
            raise ValueError(f"{label} input must start with a '>' header")
        else:
            chunks.append(line)
    if header is not None:
        records.append((header, "".join(chunks).upper()))
    if not records or any(not seq for _hdr, seq in records):
        raise ValueError(f"{label} input contains no valid sequences")
    return records


def read_confined_fasta(
    fasta_path: Path | str,
    *,
    anchor: str | Path | None = None,
    max_bytes: int = MAX_FASTA_BYTES,
) -> list[tuple[str, str]]:
    """Read and parse a regular FASTA file strictly beneath *anchor*."""
    text = read_confined_text(fasta_path, anchor=anchor, max_bytes=max_bytes, label="FASTA")
    return parse_fasta_text(text, label=str(fasta_path))


def read_confined_variant_table(
    table_path: Path | str,
    *,
    anchor: str | Path | None = None,
    max_bytes: int = MAX_VARIANT_TABLE_BYTES,
) -> tuple[list[variant_fasta.VariantSpec], int]:
    """Read and parse a local VCF/TSV/CSV variant table confined beneath *anchor*."""
    path = Path(table_path)
    text = read_confined_text(path, anchor=anchor, max_bytes=max_bytes, label="variant table")
    lines = text.splitlines()
    if path.suffix.lower() == ".vcf" or any(ln.startswith("##fileformat=VCF") for ln in lines[:10]):
        return variant_fasta._parse_vcf_lines(lines)
    delimiter = "," if path.suffix.lower() == ".csv" and "\t" not in text else "\t"
    return variant_fasta._parse_delimited_lines(lines, delimiter)


def parse_variant_accession(accession: str) -> tuple[str, int, str, str] | None:
    """Extract ``(base_accession, position, ref, alt)`` from a variant FASTA accession."""
    token = accession.strip().split()[0] if accession.strip() else ""
    match = _VAR_PIPE_RE.match(token) or _VAR_PREFIX_RE.match(token)
    if match is None:
        return None
    ref, alt, pos = match.group("ref"), match.group("alt"), int(match.group("pos"))
    if pos < 1 or ref == alt or (ref, alt) not in sav_table.SAV_DELTA_MASSES:
        return None
    return match.group("base"), pos, ref, alt


def canonical_accession_keys(accession: str) -> tuple[str, ...]:
    """Return normalized lookup keys for UniProt pipe-delimited or bare accessions."""
    token = accession.strip().split()[0] if accession.strip() else ""
    if not token:
        return ()
    parts = [p for p in token.split("|") if p and p not in {"sp", "tr", "var"}]
    return tuple(dict.fromkeys((token, *parts)))


def _row_evalue(row: Mapping[str, str]) -> float | None:
    for col in ("E-value", "SpecEValue", "EValue"):
        if col in row:
            val = parse_finite_float(row.get(col))
            if val is not None and val >= 0.0:
                return val
    return None


def _row_fragment_support(row: Mapping[str, str]) -> int:
    for col, raw_val in row.items():
        norm = " ".join(col.strip().lower().split())
        if norm in _FRAG_SUPPORT_KEYS:
            parsed = parse_optional_int(raw_val)
            if parsed is not None and parsed >= 0:
                return parsed
    return 0


def _token_to_mass(token: str, catalog: PtmCatalog) -> float | None:
    part = token.strip()
    if not part:
        return None
    entry = catalog.get_by_name(part)
    if entry is not None:
        return entry.mass_da
    return parse_finite_float(part)


def _row_mod_masses(row: Mapping[str, str], catalog: PtmCatalog) -> tuple[float, ...]:
    masses: list[float] = []
    for raw_grp in _MOD_BRACKET_RE.findall(row.get("Proteoform") or ""):
        for token in raw_grp.split(";"):
            val = _token_to_mass(token, catalog)
            if val is not None:
                masses.append(val)
    mods_col = (row.get("Modifications") or "").strip()
    if mods_col and mods_col not in {"-", "None"}:
        for entry in re.split(r"[,;]", mods_col):
            head = entry.strip().split()[0] if entry.strip() else ""
            val = _token_to_mass(head, catalog)
            if val is not None:
                masses.append(val)
    return tuple(masses)


@dataclass(frozen=True, slots=True)
class _VariantHit:
    base_accession: str
    position: int
    ref: str
    alt: str
    delta_mass: float
    scan: str
    neg_log10_e: float
    evalue: float
    fragment_support: int


@dataclass(frozen=True, slots=True)
class _WtHit:
    accession: str
    scan: str
    neg_log10_e: float
    evalue: float
    mod_masses: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class _DisambiguationOutcome:
    hit: _VariantHit
    wt_hit: _WtHit | None
    competitor_source: str
    delta_log10_evalue: float
    verdict: str
    ptm_ambiguities: tuple[sav_table.PtmAmbiguity, ...]
    has_isobaric_competitor: bool


def _collect_hits(
    table: Any,
    catalog: PtmCatalog,
) -> tuple[list[_VariantHit], dict[str, list[_WtHit]], dict[str, list[_WtHit]]]:
    variants: list[_VariantHit] = []
    wt_by_scan: dict[str, list[_WtHit]] = {}
    wt_by_key: dict[str, list[_WtHit]] = {}
    for row in table.rows:
        if not row_passes_cutoff(row, table.cutoff_type, table.cutoff_value):
            continue
        acc = (row.get("Protein accession") or row.get("ProteinName") or "").strip()
        evalue = _row_evalue(row)
        if not acc or evalue is None:
            continue
        neg_log_e = -math.log10(max(evalue, _MIN_EVALUE))
        scan = (row.get("Scan(s)") or row.get("Scan") or "").strip()
        parsed_var = parse_variant_accession(acc)
        if parsed_var is not None:
            base_acc, pos, ref, alt = parsed_var
            variants.append(
                _VariantHit(
                    base_acc, pos, ref, alt, sav_table.SAV_DELTA_MASSES[(ref, alt)],
                    scan, neg_log_e, evalue, _row_fragment_support(row),
                )
            )
            continue
        wt = _WtHit(acc, scan, neg_log_e, evalue, _row_mod_masses(row, catalog))
        if scan:
            wt_by_scan.setdefault(scan, []).append(wt)
        for key in canonical_accession_keys(acc):
            wt_by_key.setdefault(key, []).append(wt)
    return variants, wt_by_scan, wt_by_key


def _active_beneath_anchor() -> str | Path | None:
    getter = getattr(beneath_io, "active_anchor", None)
    if callable(getter):
        val = getter()
        return val if val is not None else None
    anchors = beneath_io._ACTIVE_ANCHOR.get()
    return anchors[0] if anchors else None


def _resolve_baseline_tsv_path(
    raw_base: Any,
    ctx: Mapping[str, Any],
) -> tuple[Path, Path, str | Path | None]:
    if not isinstance(raw_base, (str, os.PathLike)):
        raise beneath_io.BeneathPathError(f"invalid baseline_tsv_path: {raw_base!r}")
    raw_str = os.fspath(raw_base).strip()
    bad_bs = "\\" in raw_str and not beneath_io._accept_backslash()
    if not raw_str or "\x00" in raw_str or bad_bs or ".." in PurePath(raw_str.replace("\\", "/")).parts:
        raise beneath_io.BeneathPathError(f"unsafe baseline_tsv_path: {raw_base!r}")
    eff_anchor = ctx.get("anchor") or _active_beneath_anchor()
    eff_root_raw = ctx.get("root") or eff_anchor
    if eff_root_raw is None and eff_anchor is None:
        raise beneath_io.BeneathPathError("baseline_tsv_path requires an explicit root or anchor boundary")
    eff_root = Path(eff_root_raw)
    raw_path = Path(raw_str)
    target_path = raw_path if raw_path.is_absolute() else eff_root.joinpath(*beneath_io.split_rel(raw_str))
    beneath_io.rel_from_path(eff_root, target_path)
    if eff_anchor is not None:
        beneath_io.rel_from_path(Path(eff_anchor), target_path)
    return target_path, eff_root, eff_anchor


def _load_baseline_wt_index(
    ctx: Mapping[str, Any],
    catalog: PtmCatalog,
) -> tuple[dict[str, list[_WtHit]], dict[str, list[_WtHit]]]:
    base_path = ctx.get("baseline_tsv_path")
    if not base_path:
        return {}, {}
    target_path, eff_root, eff_anchor = _resolve_baseline_tsv_path(base_path, ctx)
    base_table = read_tsv_table(target_path, root=eff_root, anchor=eff_anchor)
    _vars, base_by_scan, base_by_key = _collect_hits(base_table, catalog)
    return base_by_scan, base_by_key


def _match_same_scan(
    hit: _VariantHit,
    base_keys: set[str],
    wt_by_scan: Mapping[str, list[_WtHit]],
    tolerance_da: float,
) -> tuple[_WtHit, bool] | None:
    if not hit.scan or hit.scan not in wt_by_scan:
        return None
    same_scan = [w for w in wt_by_scan[hit.scan] if base_keys & set(canonical_accession_keys(w.accession))]
    if not same_scan:
        return None
    best = max(same_scan, key=lambda w: w.neg_log10_e)
    return best, any(abs(m - hit.delta_mass) <= tolerance_da for m in best.mod_masses)


def _match_same_protein_isobaric(
    hit: _VariantHit,
    base_keys: set[str],
    wt_by_key_pools: tuple[Mapping[str, list[_WtHit]], ...],
    tolerance_da: float,
) -> _WtHit | None:
    candidates = [wt for pool in wt_by_key_pools for key in base_keys for wt in pool.get(key, ())]
    iso_wts: list[_WtHit] = []
    seen_ids: set[int] = set()
    for wt in candidates:
        if id(wt) in seen_ids:
            continue
        if any(abs(m - hit.delta_mass) <= tolerance_da for m in wt.mod_masses):
            seen_ids.add(id(wt))
            iso_wts.append(wt)
    return max(iso_wts, key=lambda w: w.neg_log10_e) if iso_wts else None


def _pick_wt_competitor(
    hit: _VariantHit,
    wt_pools: tuple[Mapping[str, list[_WtHit]], Mapping[str, list[_WtHit]]],
    base_pools: tuple[Mapping[str, list[_WtHit]], Mapping[str, list[_WtHit]]],
    tolerance_da: float,
) -> tuple[_WtHit | None, bool, str]:
    wt_by_scan, wt_by_key = wt_pools
    base_by_scan, base_by_key = base_pools
    base_keys = set(canonical_accession_keys(hit.base_accession))
    if (same := _match_same_scan(hit, base_keys, wt_by_scan, tolerance_da)) is not None:
        return same[0], same[1], "same_tsv_same_scan"
    if (base_same := _match_same_scan(hit, base_keys, base_by_scan, tolerance_da)) is not None:
        return base_same[0], base_same[1], "baseline_tsv_same_scan"
    iso_wt = _match_same_protein_isobaric(hit, base_keys, (wt_by_key, base_by_key), tolerance_da)
    if iso_wt is not None:
        return iso_wt, True, "same_protein_isobaric_ptm"
    # Never fall back to unrelated unmodified WT proteoforms from other scans.
    return None, False, "none"


def _evaluate_variant_hit(
    hit: _VariantHit,
    wt_pools: tuple[Mapping[str, list[_WtHit]], Mapping[str, list[_WtHit]]],
    base_pools: tuple[Mapping[str, list[_WtHit]], Mapping[str, list[_WtHit]]],
    thresholds: tuple[float, float, int],
) -> _DisambiguationOutcome:
    tolerance_da, min_delta_e, min_frags = thresholds
    wt, has_iso, comp_src = _pick_wt_competitor(hit, wt_pools, base_pools, tolerance_da)
    ambiguities = sav_table.match_ptm_ambiguities(hit.delta_mass, tolerance_da=tolerance_da)
    if wt is None:
        return _DisambiguationOutcome(
            hit=hit, wt_hit=None, competitor_source="none", delta_log10_evalue=0.0,
            verdict="ambiguous", ptm_ambiguities=ambiguities, has_isobaric_competitor=False,
        )
    delta_e = round(hit.neg_log10_e - wt.neg_log10_e, 6)
    if delta_e >= min_delta_e and hit.fragment_support >= min_frags:
        verdict = "favors_sav"
    elif delta_e <= -min_delta_e or (delta_e < 0.0 and (has_iso or bool(ambiguities))):
        verdict = "favors_ptm"
    else:
        verdict = "ambiguous"
    return _DisambiguationOutcome(
        hit=hit, wt_hit=wt, competitor_source=comp_src, delta_log10_evalue=delta_e,
        verdict=verdict, ptm_ambiguities=ambiguities, has_isobaric_competitor=has_iso,
    )


def serialize_ptm_ambiguities(ambiguities: tuple[sav_table.PtmAmbiguity, ...]) -> list[dict[str, Any]]:
    """Serialize PtmAmbiguity entries into strict JSON-safe dicts."""
    return [
        {
            "ptm_id": amb.ptm_id, "name": amb.name, "mass": amb.mass,
            "residues": list(amb.residues), "mass_error_da": amb.mass_error_da,
        }
        for amb in ambiguities
    ]


def _build_disambiguation_evidence(
    outcomes: list[_DisambiguationOutcome],
    source_trial_id: str,
    artifact_rel: str,
) -> tuple[EvidenceRecord, ...]:
    records: list[EvidenceRecord] = []
    for out in outcomes:
        h = out.hit
        mut = f"{h.ref}{h.position}{h.alt}"
        amb_list = serialize_ptm_ambiguities(out.ptm_ambiguities)
        conf = 0.92 if out.verdict == "favors_sav" else (0.85 if out.verdict == "favors_ptm" else 0.55)
        records.append(
            EvidenceRecord(
                evidence_id=f"{source_trial_id}:sav_candidate:{h.base_accession}:{mut}",
                kind="sav_candidate",
                source_trial_id=source_trial_id,
                payload={
                    "accession": h.base_accession, "position": h.position, "ref": h.ref, "alt": h.alt,
                    "mutation": mut, "delta_mass": h.delta_mass, "ptm_ambiguities": amb_list,
                },
                confidence=0.65,
                artifact_rel=artifact_rel,
            )
        )
        records.append(
            EvidenceRecord(
                evidence_id=f"{source_trial_id}:sav_disambiguation:{h.base_accession}:{mut}",
                kind="sav_disambiguation",
                source_trial_id=source_trial_id,
                payload={
                    "accession": h.base_accession, "position": h.position, "ref": h.ref, "alt": h.alt,
                    "mutation": mut, "delta_mass": h.delta_mass, "verdict": out.verdict,
                    "competitor_source": out.competitor_source, "delta_log10_evalue": out.delta_log10_evalue,
                    "fragment_support": h.fragment_support, "variant_evalue": h.evalue,
                    "wt_evalue": out.wt_hit.evalue if out.wt_hit is not None else None,
                    "ptm_ambiguities": amb_list, "comparability_scope": "variant_targeted",
                },
                confidence=conf,
                artifact_rel=artifact_rel,
            )
        )
    return tuple(records)


def _summarize_metrics(
    variant_row_count: int,
    outcomes: list[_DisambiguationOutcome],
    ctx: Mapping[str, Any],
) -> dict[str, float]:
    confirmed = [o for o in outcomes if o.verdict == "favors_sav"]
    disambiguated = [o for o in confirmed if o.ptm_ambiguities or o.has_isobaric_competitor]
    score_pool = confirmed if confirmed else outcomes
    mean_delta = round(sum(o.delta_log10_evalue for o in score_pool) / len(score_pool), 6) if score_pool else 0.0
    mean_frag = round(sum(o.hit.fragment_support for o in score_pool) / len(score_pool), 6) if score_pool else 0.0
    metrics: dict[str, float] = {
        "variant_proteoform_count": float(variant_row_count),
        "confirmed_sav_count": float(len(confirmed)),
        "disambiguated_sav_count": float(len(disambiguated)),
        "favors_ptm_count": float(sum(1 for o in outcomes if o.verdict == "favors_ptm")),
        "ambiguous_sav_count": float(sum(1 for o in outcomes if o.verdict == "ambiguous")),
        "mean_delta_log10_evalue": float(mean_delta if math.isfinite(mean_delta) else 0.0),
        "mean_fragment_support": float(mean_frag if math.isfinite(mean_frag) else 0.0),
    }
    if "expansion_ratio" in ctx:
        ratio = parse_finite_float(ctx.get("expansion_ratio"))
        if ratio is None or ratio < 1.0:
            metrics["incomparable"] = 1.0
        else:
            metrics["expansion_ratio"] = ratio
    if "truncated_by_cap" in ctx:
        metrics["truncated_by_cap"] = 1.0 if bool(ctx.get("truncated_by_cap")) else 0.0
    return metrics


class SavDisambiguationParser:
    """Confined ResultParser disambiguating variant FASTA hits against WT/PTM competitors."""

    def __init__(
        self,
        *,
        tolerance_da: float = sav_table.DEFAULT_TOLERANCE_DA,
        min_delta_log10_evalue: float = 1.0,
        min_fragment_support: int = 4,
        catalog: PtmCatalog | None = None,
    ) -> None:
        self._tolerance_da = tolerance_da
        self._min_delta_log10_evalue = min_delta_log10_evalue
        self._min_fragment_support = min_fragment_support
        self._catalog = catalog

    def parse(self, artifact_path: Path, *, context: Mapping[str, Any] | None = None) -> ParsedResult:
        ctx = context or {}
        root = Path(ctx["root"]) if ctx.get("root") else None
        source_trial_id = str(ctx.get("source_trial_id") or "pending")
        artifact_rel = str(ctx.get("artifact_rel") or artifact_path.name)
        catalog = self._catalog if self._catalog is not None else default_ptm_catalog()
        table = read_tsv_table(artifact_path, root=root, anchor=ctx.get("anchor"))

        variant_hits, wt_by_scan, wt_by_key = _collect_hits(table, catalog)
        base_pools = _load_baseline_wt_index(ctx, catalog)
        best_by_variant: dict[tuple[str, int, str, str], _VariantHit] = {}
        for hit in variant_hits:
            vkey = (hit.base_accession, hit.position, hit.ref, hit.alt)
            prev = best_by_variant.get(vkey)
            if prev is None or (hit.neg_log10_e, hit.fragment_support) > (prev.neg_log10_e, prev.fragment_support):
                best_by_variant[vkey] = hit

        thresholds = (self._tolerance_da, self._min_delta_log10_evalue, self._min_fragment_support)
        outcomes = [
            _evaluate_variant_hit(hit, (wt_by_scan, wt_by_key), base_pools, thresholds)
            for _key, hit in sorted(best_by_variant.items())
        ]
        metrics = _summarize_metrics(len(variant_hits), outcomes, ctx)
        evidence = _build_disambiguation_evidence(outcomes, source_trial_id, artifact_rel)
        return ParsedResult(
            metrics=metrics, paired_keys={}, evidence=evidence,
            raw={"comparability_scope": "variant_targeted", "evaluated_variants": len(outcomes)},
        )


__all__ = [
    "MAX_FASTA_BYTES", "MAX_VARIANT_TABLE_BYTES", "SavDisambiguationParser",
    "canonical_accession_keys", "parse_fasta_text", "parse_variant_accession",
    "read_confined_fasta", "read_confined_text", "read_confined_variant_table", "serialize_ptm_ambiguities",
]
