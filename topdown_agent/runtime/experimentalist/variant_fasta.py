"""Offline single-amino-acid substitution expansion for FASTA search databases.

FDR impact note:
    Adding variant sequences expands the target database against which the search
    engine generates shuffled decoys. At a fixed 1% target-decoy FDR, enlarging the
    target space by 1.1x-2x increases decoy competition and raises the score
    threshold required to pass, which can reduce baseline identifications when
    few spectra actually carry the expanded variants. This helper is therefore
    opt-in only when the user explicitly supplies a local variant table, performs
    no network lookups, and enforces per-protein, total, and optional expansion
    ratio caps.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

from topdown_agent.common.atomic import atomic_write

STANDARD_AA = frozenset("ACDEFGHIKLMNPQRSTVWY")

_AA3_TO_1: dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

_HGVS_RE = re.compile(r"^(?:p\.)?([A-Za-z]{1,3})(\d+)([A-Za-z*]{1,3})$")
_VCF_FIELD_RE = re.compile(r"(?:ANN|CSQ)=([^;\t]+)")

_ACCESSION_COLS = ("accession", "protein", "protein_accession", "entry")
_VARIANT_COLS = ("variant", "mutation", "substitution", "change", "hgvs_p")
_POS_COLS = ("position", "pos")
_REF_COLS = ("ref", "ref_aa", "wt")
_ALT_COLS = ("alt", "alt_aa", "mut")


@dataclass(frozen=True, slots=True)
class VariantSpec:
    """One validated single-amino-acid substitution specification."""

    accession: str
    position: int
    ref: str
    alt: str


@dataclass(frozen=True, slots=True)
class VariantBuildReport:
    """Summary counts from offline variant FASTA expansion."""

    base_proteins: int
    variants_written: int
    skipped_unmatched_protein: int
    skipped_ref_mismatch: int
    skipped_invalid: int
    truncated_by_cap: bool
    output_fasta: Path


def _normalize_aa(raw: str) -> str | None:
    token = raw.strip().upper()
    if len(token) == 1:
        return token if token in STANDARD_AA else None
    if len(token) == 3:
        return _AA3_TO_1.get(token)
    return None


def _parse_hgvs_variant(raw: str) -> tuple[int, str, str] | None:
    match = _HGVS_RE.match(raw.strip())
    if match is None:
        return None
    ref = _normalize_aa(match.group(1))
    pos = int(match.group(2))
    alt = _normalize_aa(match.group(3))
    if ref is None or alt is None or pos < 1 or ref == alt:
        return None
    return pos, ref, alt


def _build_variant_spec(acc: str, pos_raw: str, ref_raw: str, alt_raw: str) -> VariantSpec | None:
    accession = acc.strip()
    if not accession:
        return None
    try:
        pos = int(pos_raw.strip())
    except ValueError:
        return None
    ref = _normalize_aa(ref_raw)
    alt = _normalize_aa(alt_raw)
    if ref is None or alt is None or pos < 1 or ref == alt:
        return None
    return VariantSpec(accession=accession, position=pos, ref=ref, alt=alt)


def _extract_vcf_entry(entry: str) -> tuple[VariantSpec | None, bool]:
    parts = [p.strip() for p in entry.split("|")]
    parsed = None
    hgvs_idx = -1
    for idx, token in enumerate(parts):
        if token.startswith("p.") or _HGVS_RE.match(token):
            hgvs_idx = idx
            parsed = _parse_hgvs_variant(token)
            break
    if hgvs_idx < 0:
        return None, False
    if parsed is None:
        return None, True
    if hgvs_idx > 4 and parts[4]:
        acc = parts[4]
    else:
        candidates = [p for p in parts[:hgvs_idx] if p]
        acc = candidates[-1] if candidates else ""
    if not acc:
        return None, True
    return VariantSpec(accession=acc, position=parsed[0], ref=parsed[1], alt=parsed[2]), False


def _parse_vcf_info(info: str) -> tuple[list[VariantSpec], int]:
    specs: list[VariantSpec] = []
    invalid = 0
    for match in _VCF_FIELD_RE.finditer(info):
        for entry in match.group(1).split(","):
            spec, bad = _extract_vcf_entry(entry)
            if spec is not None:
                specs.append(spec)
            elif bad:
                invalid += 1
    return specs, invalid


def _parse_vcf_lines(lines: list[str]) -> tuple[list[VariantSpec], int]:
    specs: list[VariantSpec] = []
    invalid = 0
    for line in lines:
        if not line.strip() or line.startswith("#"):
            continue
        cols = line.split("\t")
        info = cols[7] if len(cols) > 7 else line
        line_specs, line_invalid = _parse_vcf_info(info)
        specs.extend(line_specs)
        invalid += line_invalid
    return specs, invalid


def _column_indices(header: list[str]) -> dict[str, int]:
    lowered = {col.strip().lower(): i for i, col in enumerate(header)}
    out: dict[str, int] = {}
    for key, names in (
        ("acc", _ACCESSION_COLS),
        ("var", _VARIANT_COLS),
        ("pos", _POS_COLS),
        ("ref", _REF_COLS),
        ("alt", _ALT_COLS),
    ):
        for name in names:
            if name in lowered:
                out[key] = lowered[name]
                break
    return out


def _row_to_spec(row: list[str], col_map: dict[str, int]) -> VariantSpec | None:
    if col_map:
        acc = row[col_map["acc"]] if "acc" in col_map and col_map["acc"] < len(row) else ""
        if "var" in col_map and col_map["var"] < len(row):
            parsed = _parse_hgvs_variant(row[col_map["var"]])
            return VariantSpec(acc.strip(), *parsed) if parsed and acc.strip() else None
        if all(k in col_map and col_map[k] < len(row) for k in ("pos", "ref", "alt")):
            return _build_variant_spec(acc, row[col_map["pos"]], row[col_map["ref"]], row[col_map["alt"]])
        return None
    if len(row) == 2:
        parsed = _parse_hgvs_variant(row[1])
        return VariantSpec(row[0].strip(), *parsed) if parsed and row[0].strip() else None
    if len(row) >= 4:
        return _build_variant_spec(row[0], row[1], row[2], row[3])
    return None


def _parse_delimited_lines(lines: list[str], delimiter: str) -> tuple[list[VariantSpec], int]:
    data_lines = [ln for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]
    if not data_lines:
        return [], 0
    rows = list(csv.reader(data_lines, delimiter=delimiter))
    col_map = _column_indices(rows[0])
    start_idx = 1 if ("acc" in col_map and ("var" in col_map or "pos" in col_map)) else 0
    specs: list[VariantSpec] = []
    invalid = 0
    for row in rows[start_idx:]:
        if not any(cell.strip() for cell in row):
            continue
        spec = _row_to_spec(row, col_map)
        if spec is None:
            invalid += 1
        else:
            specs.append(spec)
    return specs, invalid


def _load_variant_table(path: Path) -> tuple[list[VariantSpec], int]:
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    if path.suffix.lower() == ".vcf" or any(ln.startswith("##fileformat=VCF") for ln in lines[:10]):
        return _parse_vcf_lines(lines)
    delimiter = "," if path.suffix.lower() == ".csv" and "\t" not in text else "\t"
    return _parse_delimited_lines(lines, delimiter)


def parse_variant_table(path: Path | str) -> list[VariantSpec]:
    """Parse a local TSV, CSV, or annotated VCF variant table without network access."""
    specs, _ = _load_variant_table(Path(path))
    return specs


def parse_fasta_records(path: Path | str) -> list[tuple[str, str]]:
    """Read ``(header, sequence)`` pairs from a FASTA file and reject invalid inputs."""
    fasta_path = Path(path)
    lines = fasta_path.read_text(encoding="utf-8").splitlines()
    records: list[tuple[str, str]] = []
    header: str | None = None
    chunks: list[str] = []
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            if header is not None:
                records.append((header, "".join(chunks).upper()))
            header = line[1:].strip()
            chunks = []
        elif header is None:
            raise ValueError(f"FASTA input must start with a '>' header: {fasta_path}")
        else:
            chunks.append(line)
    if header is not None:
        records.append((header, "".join(chunks).upper()))
    if not records or any(not seq for _hdr, seq in records):
        raise ValueError(f"FASTA input contains no valid sequences: {fasta_path}")
    return records


def _fasta_lookup_keys(header: str) -> tuple[str, ...]:
    token = header.split()[0] if header.split() else ""
    if not token:
        return ()
    parts = [p for p in token.split("|") if p]
    return tuple(dict.fromkeys((token, *parts)))


def _index_fasta(records: list[tuple[str, str]]) -> dict[str, int]:
    index: dict[str, int] = {}
    for idx, (header, _seq) in enumerate(records):
        for key in _fasta_lookup_keys(header):
            index.setdefault(key, idx)
    return index


def _format_variant_header(base_header: str, spec: VariantSpec) -> str:
    parts = base_header.split(None, 1)
    token = parts[0]
    desc = f" {parts[1]}" if len(parts) > 1 else ""
    mut = f"{spec.ref}{spec.position}{spec.alt}"
    return f"var|{token}|{mut}{desc} [variant {mut}]"


def _write_fasta_atomic(path: Path, records: list[tuple[str, str]]) -> None:
    with atomic_write(path, mode=0o644) as stream:
        for header, seq in records:
            stream.write(f">{header}\n".encode())
            for start in range(0, len(seq), 60):
                stream.write((seq[start : start + 60] + "\n").encode())


def _effective_total_cap(
    base_count: int, max_total_variants: int, max_expansion_ratio: float | None,
) -> int:
    if max_expansion_ratio is None:
        return max_total_variants
    max_total_seqs = int(base_count * max_expansion_ratio)
    return min(max_total_variants, max(0, max_total_seqs - base_count))


def _apply_variant(
    seq: str, spec: VariantSpec,
) -> str | None:
    if spec.position > len(seq):
        return None
    if seq[spec.position - 1] != spec.ref:
        return None
    return f"{seq[: spec.position - 1]}{spec.alt}{seq[spec.position :]}"


def build_variant_fasta(
    fasta_path: Path | str,
    variant_table: Path | str,
    output_path: Path | str,
    *,
    max_variants_per_protein: int = 20,
    max_total_variants: int = 500,
    max_expansion_ratio: float | None = None,
) -> VariantBuildReport:
    """Expand single-amino-acid substitutions into a capped variant FASTA file."""
    if max_variants_per_protein < 1 or max_total_variants < 1:
        raise ValueError("max_variants_per_protein and max_total_variants must be >= 1")
    if max_expansion_ratio is not None and max_expansion_ratio <= 1.0:
        raise ValueError("max_expansion_ratio must be > 1.0")

    base_records = parse_fasta_records(fasta_path)
    specs, skipped_invalid = _load_variant_table(Path(variant_table))
    index = _index_fasta(base_records)
    total_cap = _effective_total_cap(len(base_records), max_total_variants, max_expansion_ratio)

    counts = _expand_records(base_records, specs, index, max_variants_per_protein, total_cap)
    variant_records, unmatched, mismatch, truncated = counts
    out = Path(output_path)
    _write_fasta_atomic(out, [*base_records, *variant_records])
    return VariantBuildReport(
        base_proteins=len(base_records),
        variants_written=len(variant_records),
        skipped_unmatched_protein=unmatched,
        skipped_ref_mismatch=mismatch,
        skipped_invalid=skipped_invalid,
        truncated_by_cap=truncated,
        output_fasta=out,
    )


def _expand_records(
    base_records: list[tuple[str, str]],
    specs: list[VariantSpec],
    index: dict[str, int],
    per_protein_cap: int,
    total_cap: int,
) -> tuple[list[tuple[str, str]], int, int, bool]:
    variant_records: list[tuple[str, str]] = []
    seen: set[tuple[int, int, str]] = set()
    per_protein: dict[int, int] = {}
    unmatched = mismatch = 0
    truncated = False
    for spec in specs:
        rec_idx = index.get(spec.accession)
        if rec_idx is None:
            unmatched += 1
            continue
        key = (rec_idx, spec.position, spec.alt)
        if key in seen:
            continue
        base_header, base_seq = base_records[rec_idx]
        mut_seq = _apply_variant(base_seq, spec)
        if mut_seq is None:
            mismatch += 1
            continue
        if len(variant_records) >= total_cap or per_protein.get(rec_idx, 0) >= per_protein_cap:
            truncated = True
            continue
        seen.add(key)
        per_protein[rec_idx] = per_protein.get(rec_idx, 0) + 1
        variant_records.append((_format_variant_header(base_header, spec), mut_seq))
    return variant_records, unmatched, mismatch, truncated


__all__ = [
    "STANDARD_AA",
    "VariantBuildReport",
    "VariantSpec",
    "build_variant_fasta",
    "parse_fasta_records",
    "parse_variant_table",
]
