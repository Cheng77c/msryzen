"""Confined proteoform/PrSM PTM evidence parser for ptm_discovery."""
from __future__ import annotations

import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from topdown_agent.runtime.ptm_format import AMINO_ACIDS

from ..contracts import EvidenceRecord
from ..protocols import ParsedResult
from ..ptm_catalog import (
    PtmCatalog,
    ShiftCluster,
    ShiftObservation,
    cluster_mass_shifts,
    default_ptm_catalog,
    is_artifact_mass_shift,
)
from ._tsv_io import (
    miscore_passes,
    parse_finite_float,
    parse_optional_int,
    read_tsv_table,
    row_passes_cutoff,
    stable_row_key,
)

_MOD_TOKEN_RE = re.compile(r"(?:\(([^)]+)\)|([A-Z]))?\[([^\]]+)\]")
_LEADING_NTERM_MARKER_RE = re.compile(r"^\[[^\]]+\]-")
_STRIP_BRACKET_RE = re.compile(r"\[[^\]]*\]")
_UNEXP_SPAN_RE = re.compile(r"([+-]?\d+(?:\.\d+)?)\s*:\s*\[(\d+)(?:\s*-\s*(\d+))?\]")
_NTERM_ACETYL_FORMS = frozenset({"M_ACETYLATION", "NME_ACETYLATION"})


def _site_interval(cleaned_pf: str, match: re.Match[str], first_res: int | None) -> tuple[int | None, int | None]:
    site_text = (match.group(1) or match.group(2) or "").upper()
    site_aas = [c for c in site_text if c in AMINO_ACIDS]
    if not site_aas:
        return None, None
    prefix = _STRIP_BRACKET_RE.sub("", cleaned_pf[: match.start()])
    if "." in prefix:
        prefix = prefix.split(".", 1)[1]
    aa_before = sum(1 for c in prefix.upper() if c in AMINO_ACIDS)
    offset = (first_res - 1) if (first_res is not None and first_res >= 1) else 0
    return offset + aa_before + 1, offset + aa_before + len(site_aas)


def _unexpected_mod_spans(raw: str, first_res: int | None) -> list[tuple[float, int, int]]:
    offset = (first_res - 1) if (first_res is not None and first_res >= 1) else 0
    spans: list[tuple[float, int, int]] = []
    for match in _UNEXP_SPAN_RE.finditer(raw):
        mass_val = parse_finite_float(match.group(1))
        if mass_val is None or is_artifact_mass_shift(mass_val):
            continue
        start = int(match.group(2))
        end = int(match.group(3) or start)
        if 1 <= start <= end:
            spans.append((mass_val, offset + start, offset + end))
    return spans


def _strip_leading_nterm_marker(proteoform: str, nterm_form: str, n_var: int | None) -> str:
    text = proteoform.strip()
    if _LEADING_NTERM_MARKER_RE.match(text) and (nterm_form in _NTERM_ACETYL_FORMS or n_var == 0):
        return _LEADING_NTERM_MARKER_RE.sub("", text, count=1)
    return text


def _is_true_nterm_match(cleaned_pf: str, match_start: int, first_res: int | None) -> bool:
    if first_res != 1:
        return False
    prefix = _STRIP_BRACKET_RE.sub("", cleaned_pf[:match_start])
    if "." in prefix:
        prefix = prefix.split(".", 1)[1]
    return not any(c in AMINO_ACIDS for c in prefix.upper())


def _fallback_unexp_span(
    unexp_spans: list[tuple[float, int, int]],
    mass_val: float,
    match_tol_da: float,
) -> tuple[int | None, int | None]:
    hit = next((sp for sp in unexp_spans if abs(sp[0] - mass_val) <= match_tol_da), None)
    return (hit[1], hit[2]) if hit is not None else (None, None)


def _extract_row_observations(
    row: Mapping[str, str],
    catalog: PtmCatalog,
    match_tol_da: float,
) -> tuple[list[ShiftObservation], bool, int]:
    acc = (row.get("Protein accession") or "").strip()
    nterm_form = (row.get("Protein N-terminal form") or row.get("N-terminal form") or "").strip().upper()
    n_var = parse_optional_int(row.get("# Variable PTMs") or row.get("#variable PTMs"))
    first_res = parse_optional_int(row.get("First residue"))
    cleaned_pf = _strip_leading_nterm_marker(row.get("Proteoform") or "", nterm_form, n_var)

    observations: list[ShiftObservation] = []
    has_named_token = False
    unknown_count = 0
    unexp_spans = _unexpected_mod_spans(row.get("Unexpected modifications") or "", first_res)
    for match in _MOD_TOKEN_RE.finditer(cleaned_pf):
        site_text = (match.group(1) or match.group(2) or "").upper()
        residues = "".join(dict.fromkeys(c for c in site_text if c in AMINO_ACIDS))
        position = "N-term" if _is_true_nterm_match(cleaned_pf, match.start(), first_res) else "any"
        start_res, end_res = _site_interval(cleaned_pf, match, first_res)
        for raw_part in match.group(3).split(";"):
            part = raw_part.strip()
            if not part:
                continue
            named_entry = catalog.get_by_name(part)
            if named_entry is not None:
                has_named_token = True
                observations.append(
                    ShiftObservation(
                        mass_da=named_entry.mass_da, residue=residues, position=position,
                        protein=acc, start_residue=start_res, end_residue=end_res,
                    )
                )
                continue
            mass_val = parse_finite_float(part)
            if mass_val is None or is_artifact_mass_shift(mass_val):
                continue
            if not catalog.match_catalog(mass_val, tolerance_da=match_tol_da).matches:
                unknown_count += 1
            obs_start, obs_end = (
                (start_res, end_res)
                if start_res is not None
                else _fallback_unexp_span(unexp_spans, mass_val, match_tol_da)
            )
            observations.append(
                ShiftObservation(
                    mass_da=mass_val, residue=residues, position=position,
                    protein=acc, start_residue=obs_start, end_residue=obs_end,
                )
            )
    has_named = (n_var is not None and n_var > 0) or (n_var is None and has_named_token)
    return observations, has_named, unknown_count


def _row_is_localized(
    row: Mapping[str, str],
    has_obs: bool,
    miscore_threshold: float,
    miscore_enabled: bool,
) -> bool:
    n_var = parse_optional_int(row.get("# Variable PTMs") or row.get("#variable PTMs"))
    n_unexp = parse_optional_int(row.get("# Unexpected modifications") or row.get("#unexpected modifications"))
    miscore_raw = (row.get("MIScore") or "").strip()
    if (n_var or 0) > 0 and (n_unexp or 0) == 0:
        if not miscore_raw or miscore_raw == "-":
            return True
        return miscore_passes(miscore_raw, miscore_threshold)
    if not has_obs and (n_unexp or 0) == 0:
        return False
    return miscore_enabled and miscore_passes(miscore_raw, miscore_threshold)


def _candidate_payload(cluster: ShiftCluster, catalog: PtmCatalog) -> dict[str, Any]:
    if cluster.catalog_matches:
        pid = cluster.catalog_matches[0]
        entry = catalog.get(pid)
        return {
            "ptm_id": pid,
            "name": entry.name if entry is not None else pid,
            "mass_da": entry.mass_da if entry is not None else cluster.center_mass_da,
            "support": cluster.support,
            "residues": "".join(cluster.candidate_residues),
            "position": cluster.positions[0] if cluster.positions else "any",
            "unimod_id": entry.unimod_id if entry is not None else -1,
            "is_novel": False,
            "ambiguous": cluster.ambiguous,
            "alternative_ptm_ids": list(cluster.catalog_matches[1:]),
        }
    return {
        "ptm_id": None,
        "name": f"Custom_{cluster.center_mass_da:.2f}".replace(".", "p").replace("-", "neg"),
        "mass_da": cluster.center_mass_da,
        "support": cluster.support,
        "residues": "".join(cluster.candidate_residues),
        "position": cluster.positions[0] if cluster.positions else "any",
        "unimod_id": -1,
        "is_novel": True,
        "ambiguous": False,
        "alternative_ptm_ids": [],
    }


def _localization_record(
    metrics: Mapping[str, float],
    source_trial_id: str,
    artifact_rel: str,
    miscore_threshold: float,
) -> EvidenceRecord:
    return EvidenceRecord(
        evidence_id=f"{source_trial_id}:ptm_localization",
        kind="ptm_localization",
        source_trial_id=source_trial_id,
        payload={
            "proteoform_pass_count": int(metrics["proteoform_pass_count"]),
            "modified_proteoform_count": int(metrics["modified_proteoform_count"]),
            "named_ptm_count": int(metrics["named_ptm_count"]),
            "localized_ptm_count": int(metrics["localized_ptm_count"]),
            "localization_rate": float(metrics["localization_rate"]),
            "unknown_shift_count": int(metrics["unknown_shift_count"]),
            "miscore_threshold": float(miscore_threshold),
        },
        confidence=0.95 if metrics["proteoform_pass_count"] > 0 else 0.5,
        artifact_rel=artifact_rel,
    )


def _build_ptm_evidence(
    clusters: tuple[ShiftCluster, ...],
    metrics: Mapping[str, float],
    meta: tuple[str, str, float],
    catalog: PtmCatalog,
) -> tuple[EvidenceRecord, ...]:
    source_trial_id, artifact_rel, miscore_threshold = meta
    records: list[EvidenceRecord] = []
    for idx, cluster in enumerate(clusters):
        is_novel = len(cluster.catalog_matches) == 0
        conf = round(min(0.99, 0.5 + 0.1 * min(cluster.support, 5)), 4)
        records.append(
            EvidenceRecord(
                evidence_id=f"{source_trial_id}:ptm_cluster:{idx}:{cluster.center_mass_da:.3f}",
                kind="ptm_shift_cluster",
                source_trial_id=source_trial_id,
                payload={
                    "center_mass_da": cluster.center_mass_da,
                    "support": cluster.support,
                    "min_mass_da": cluster.min_mass_da,
                    "max_mass_da": cluster.max_mass_da,
                    "candidate_residues": list(cluster.candidate_residues),
                    "positions": list(cluster.positions),
                    "catalog_matches": list(cluster.catalog_matches),
                    "ambiguous": cluster.ambiguous,
                    "is_novel": is_novel,
                    "proteins": list(cluster.proteins),
                    "intervals": [
                        {"accession": acc, "start": start, "end": end}
                        for acc, start, end in cluster.intervals
                    ],
                },
                confidence=conf,
                artifact_rel=artifact_rel,
            )
        )
        records.append(
            EvidenceRecord(
                evidence_id=f"{source_trial_id}:ptm_candidate:{idx}:{cluster.center_mass_da:.3f}",
                kind="ptm_candidate",
                source_trial_id=source_trial_id,
                payload=_candidate_payload(cluster, catalog),
                confidence=conf,
                artifact_rel=artifact_rel,
            )
        )
    records.append(_localization_record(metrics, source_trial_id, artifact_rel, miscore_threshold))
    return tuple(records)


def _scan_ptm_rows(
    table: Any,
    catalog: PtmCatalog,
    match_tol_da: float,
) -> tuple[list[ShiftObservation], dict[str, list[str]], int, int]:
    all_obs: list[ShiftObservation] = []
    keys: dict[str, list[str]] = {"pass": [], "named": [], "loc": []}
    modified_count = 0
    unknown_total = 0
    for idx, row in enumerate(table.rows):
        if not row_passes_cutoff(row, table.cutoff_type, table.cutoff_value):
            continue
        rkey = stable_row_key(row, idx)
        keys["pass"].append(rkey)
        obs, has_named, unk = _extract_row_observations(row, catalog, match_tol_da)
        all_obs.extend(obs)
        unknown_total += unk
        n_var = parse_optional_int(row.get("# Variable PTMs") or row.get("#variable PTMs")) or 0
        n_unexp = parse_optional_int(row.get("# Unexpected modifications") or row.get("#unexpected modifications")) or 0
        if obs or n_var > 0 or n_unexp > 0:
            modified_count += 1
        if has_named:
            keys["named"].append(rkey)
        if _row_is_localized(row, bool(obs), table.miscore_threshold, table.miscore_enabled):
            keys["loc"].append(rkey)
    return all_obs, keys, modified_count, unknown_total


class PtmEvidenceParser:
    """Confined ResultParser extracting PTM shift clusters, localization metrics, and evidence."""

    def __init__(
        self,
        *,
        catalog: PtmCatalog | None = None,
        cluster_tol_da: float = 0.05,
        match_tol_da: float = 0.02,
        min_support: int = 2,
    ) -> None:
        self._catalog = catalog
        self._cluster_tol_da = cluster_tol_da
        self._match_tol_da = match_tol_da
        self._min_support = min_support

    def parse(self, artifact_path: Path, *, context: Mapping[str, Any] | None = None) -> ParsedResult:
        ctx = context or {}
        root = Path(ctx["root"]) if ctx.get("root") is not None else None
        source_trial_id = str(ctx.get("source_trial_id") or "pending")
        artifact_rel = str(ctx.get("artifact_rel") or artifact_path.name)
        catalog = self._catalog if self._catalog is not None else default_ptm_catalog()
        table = read_tsv_table(artifact_path, root=root, anchor=ctx.get("anchor"))
        all_obs, keys, modified_count, unknown_total = _scan_ptm_rows(table, catalog, self._match_tol_da)

        loc_rate = round(len(keys["loc"]) / modified_count, 6) if modified_count > 0 else 0.0
        metrics = {
            "proteoform_pass_count": float(len(keys["pass"])),
            "modified_proteoform_count": float(modified_count),
            "named_ptm_count": float(len(keys["named"])),
            "localized_ptm_count": float(len(keys["loc"])),
            "localization_rate": float(loc_rate if math.isfinite(loc_rate) else 0.0),
            "unknown_shift_count": float(unknown_total),
        }
        clusters = cluster_mass_shifts(
            all_obs,
            tolerance_da=self._cluster_tol_da,
            min_support=self._min_support,
            catalog=catalog,
            match_tol_da=self._match_tol_da,
        )
        evidence = _build_ptm_evidence(
            clusters, metrics, (source_trial_id, artifact_rel, table.miscore_threshold), catalog,
        )
        paired_keys = {
            "proteoform_pass_count": tuple(keys["pass"]),
            "named_ptm_count": tuple(keys["named"]),
            "localized_ptm_count": tuple(keys["loc"]),
        }
        return ParsedResult(
            metrics=metrics,
            paired_keys=paired_keys,
            evidence=evidence,
            raw={"cluster_count": len(clusters), "miscore_threshold": table.miscore_threshold},
        )
