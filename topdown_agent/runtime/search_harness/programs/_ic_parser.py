"""Confined IC TSV parser emitting PrSM and unique-protein paired keys."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..protocols import ParsedResult
from ._tsv_io import read_tsv_table, row_passes_cutoff, stable_row_key


class IcEvidenceParser:
    """Confined ResultParser extracting PrSM and unique-protein counts with paired keys from IC TSVs."""

    def parse(self, artifact_path: Path, *, context: Mapping[str, Any] | None = None) -> ParsedResult:
        ctx = context or {}
        root = Path(ctx["root"]) if ctx.get("root") is not None else None
        table = read_tsv_table(artifact_path, root=root, anchor=ctx.get("anchor"))
        pass_keys: list[str] = []
        proteins: set[str] = set()
        for idx, row in enumerate(table.rows):
            if not row_passes_cutoff(row, table.cutoff_type, table.cutoff_value):
                continue
            pass_keys.append(stable_row_key(row, idx))
            acc = (row.get("ProteinName") or row.get("Protein accession") or "").strip()
            if acc:
                proteins.add(acc)
        sorted_proteins = tuple(sorted(proteins))
        return ParsedResult(
            metrics={
                "prsm_pass_count": float(len(pass_keys)),
                "unique_proteins_pass": float(len(sorted_proteins)),
            },
            paired_keys={
                "prsm_pass_count": tuple(pass_keys),
                "unique_proteins_pass": sorted_proteins,
            },
            raw={"row_count": len(table.rows)},
        )


__all__ = ["IcEvidenceParser"]
