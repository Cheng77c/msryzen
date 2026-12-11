"""Shared confined streaming TSV reader and finite-value parsers for search harness plugins."""
from __future__ import annotations

import csv
import math
import os
import re
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from topdown_agent.service import beneath_io

MAX_TSV_BYTES = 64 * 1024 * 1024
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
_BRACKET_RE = re.compile(r"\[([^\]]+)\]")
_NUM_PCT_RE = re.compile(r"([+-]?\d+(?:\.\d+)?)\s*(%)?")

_HEADER_KEYS: dict[str, str] = {
    "spectrum-level cutoff type": "spectrum_cutoff_type",
    "spectrum-level cutoff value": "spectrum_cutoff_value",
    "proteoform-level cutoff type": "proteoform_cutoff_type",
    "proteoform-level cutoff value": "proteoform_cutoff_value",
    "miscore threshold": "miscore_threshold",
    "localization with miscore": "miscore_enabled",
}


@dataclass(frozen=True, slots=True)
class TsvTable:
    """Parsed proteoform or PrSM TSV table with extracted cutoff metadata."""

    params: dict[str, Any]
    header: tuple[str, ...]
    rows: tuple[dict[str, str], ...]
    cutoff_type: str
    cutoff_value: float
    miscore_threshold: float
    miscore_enabled: bool = True


def parse_finite_float(raw: Any) -> float | None:
    """Parse *raw* into a finite float, returning None on missing, corrupt, or non-finite input."""
    if raw is None or isinstance(raw, bool):
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        val = float(text)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def parse_optional_int(raw: Any) -> int | None:
    """Parse *raw* into an integer, returning None on empty or malformed input."""
    if raw is None or isinstance(raw, bool):
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        return None


def _open_confined_regular_fd(
    artifact_path: Path,
    *,
    root: Path | None,
    anchor: str | Path | None,
    max_bytes: int,
) -> int:
    eff_root = root if root is not None else artifact_path.parent
    rel = beneath_io.rel_from_path(root, artifact_path) if root is not None else artifact_path.name

    def _open() -> int:
        if anchor is not None:
            with beneath_io.open_root(eff_root, anchor=anchor):
                pass
        fd = beneath_io.open_file(eff_root, rel, os.O_RDONLY | _O_NONBLOCK)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise beneath_io.BeneathPathError(f"TSV target is not a regular file: {artifact_path.name!r}")
            if st.st_size > max_bytes:
                raise ValueError(f"TSV file exceeds max allowed size ({st.st_size} > {max_bytes} bytes)")
        except BaseException:
            os.close(fd)
            raise
        return fd

    return int(beneath_io.call_with_anchor(anchor, _open))


def _stream_preamble_and_header(fh: Any) -> tuple[dict[str, str], list[str]]:
    params: dict[str, str] = {}
    for raw_line in fh:
        line = raw_line.rstrip("\r\n")
        if line.startswith("Data file name\t"):
            return params, line.split("\t")
        if "\t" in line:
            cols = line.split("\t")
            if "Protein accession" in cols or "Proteoform" in cols:
                return params, cols
            if "ProteinName" in cols and ("Scan" in cols or "SpecEValue" in cols or "EValue" in cols):
                return params, cols
        if line.startswith("*"):
            continue
        key_raw, sep, val_raw = line.partition(":")
        if not sep:
            key_raw, sep, val_raw = line.partition("\t")
        if sep:
            mapped = _HEADER_KEYS.get(key_raw.lstrip("# ").strip().lower())
            if mapped:
                params[mapped] = val_raw.strip()
    raise ValueError("TSV file missing recognizable column header")


def _resolve_cutoff(params: Mapping[str, str]) -> tuple[str, float, float, bool]:
    raw_type = (params.get("proteoform_cutoff_type") or params.get("spectrum_cutoff_type") or "FDR").strip().upper()
    cutoff_type = "EVALUE" if raw_type == "EVALUE" else "FDR"
    raw_val = params.get("proteoform_cutoff_value") or params.get("spectrum_cutoff_value")
    parsed_val = parse_finite_float(raw_val)
    cutoff_value = parsed_val if parsed_val is not None and parsed_val >= 0.0 else 0.01
    raw_mi = parse_finite_float(params.get("miscore_threshold"))
    miscore_threshold = raw_mi if raw_mi is not None and 0.0 < raw_mi <= 1.0 else 0.15
    raw_enabled = str(params.get("miscore_enabled", "true")).strip().lower()
    miscore_enabled = raw_enabled not in {"false", "0", "no", "off"}
    return cutoff_type, cutoff_value, miscore_threshold, miscore_enabled


def _is_nonempty_row(row: Mapping[str, Any]) -> bool:
    for k, v in row.items():
        if k == "_extra":
            continue
        if isinstance(v, str) and v.strip():
            return True
    return False


def read_tsv_table(
    artifact_path: Path,
    *,
    root: Path | None = None,
    anchor: str | Path | None = None,
    max_bytes: int = MAX_TSV_BYTES,
) -> TsvTable:
    """Safely stream and parse a regular proteoform/PrSM TSV using confined beneath_io."""
    fd = _open_confined_regular_fd(artifact_path, root=root, anchor=anchor, max_bytes=max_bytes)
    with os.fdopen(fd, "r", encoding="utf-8", errors="replace", newline="") as fh:
        params, header = _stream_preamble_and_header(fh)
        cutoff_type, cutoff_value, miscore_threshold, miscore_enabled = _resolve_cutoff(params)
        reader = csv.DictReader(
            fh,
            fieldnames=header,
            delimiter="\t",
            quoting=csv.QUOTE_NONE,
            restkey="_extra",
            restval="",
        )
        rows = tuple(
            {k: v for k, v in row.items() if k != "_extra" and isinstance(v, str)}
            for row in reader
            if _is_nonempty_row(row)
        )
    return TsvTable(
        params=dict(params),
        header=tuple(header),
        rows=rows,
        cutoff_type=cutoff_type,
        cutoff_value=cutoff_value,
        miscore_threshold=miscore_threshold,
        miscore_enabled=miscore_enabled,
    )


_QVALUE_COLS = ("Proteoform-level Q-value", "Q-value", "Spectrum-level Q-value", "QValue", "PepQValue")
_EVALUE_COLS = ("E-value", "EValue", "SpecEValue")


def row_passes_cutoff(row: Mapping[str, str], cutoff_type: str, cutoff_value: float) -> bool:
    """Return True if *row* is non-decoy and passes its declared finite cutoff fail-closed."""
    if not math.isfinite(cutoff_value) or cutoff_value < 0.0:
        return False
    acc = (row.get("Protein accession") or row.get("ProteinName") or "").strip()
    if acc.startswith(("DECOY_", "XXX_")):
        return False
    if cutoff_type == "EVALUE":
        ecol = next((c for c in _EVALUE_COLS if c in row), None)
        if ecol is None:
            return False
        val = parse_finite_float(row.get(ecol))
        return val is not None and 0.0 <= val <= cutoff_value
    qcol = next((c for c in _QVALUE_COLS if c in row), None)
    if qcol is not None:
        val = parse_finite_float(row.get(qcol))
        return val is not None and 0.0 <= val <= cutoff_value
    ecol = next((c for c in _EVALUE_COLS if c in row), None)
    if ecol is not None:
        val = parse_finite_float(row.get(ecol))
        return val is not None and 0.0 <= val <= cutoff_value
    return False


def stable_row_key(row: Mapping[str, str], row_idx: int) -> str:
    """Build a deterministic per-row pairing key for paired McNemar comparison."""
    scan = (row.get("Scan(s)") or row.get("Scan") or "").strip()
    acc = (row.get("Protein accession") or row.get("ProteinName") or "").strip()
    first = (row.get("First residue") or row.get("Start") or "").strip()
    last = (row.get("Last residue") or row.get("End") or "").strip()
    if scan:
        return f"scan:{scan}|{acc}|{first}-{last}"
    prsm_id = (row.get("Prsm ID") or row.get("Proteoform ID") or "").strip()
    if prsm_id:
        return f"id:{prsm_id}|{acc}|{first}-{last}"
    return f"row:{row_idx}|{acc}|{first}-{last}"


def _parse_prob(token: str) -> float | None:
    text = token.rsplit(":", 1)[-1].strip() if ":" in token else token.strip()
    match = _NUM_PCT_RE.fullmatch(text)
    if not match:
        return None
    val = parse_finite_float(match.group(1))
    if val is None or val < 0.0:
        return None
    prob = val / 100.0 if match.group(2) or val > 1.0 else val
    return prob if 0.0 <= prob <= 1.0 else None


def _group_passes(group_text: str, threshold: float) -> bool:
    scores = [p for tok in group_text.split(";") if (p := _parse_prob(tok)) is not None]
    return bool(scores) and max(scores) >= threshold


def miscore_passes(raw: str, threshold: float) -> bool:
    """Return True if all finite MIScore modification groups in *raw* meet *threshold*."""
    text = raw.strip()
    if not text or text in {"-", "NA", "N/A"}:
        return False
    brackets = _BRACKET_RE.findall(text)
    if brackets:
        return all(_group_passes(group, threshold) for group in brackets)
    parts = [p.strip() for p in text.split(";") if p.strip()]
    return bool(parts) and all(_group_passes(part, threshold) for part in parts)
