#!/usr/bin/env python3
"""Minimal sanitized 99-line analysis script snapshot modeled on a real overwritten assessment script."""
from __future__ import annotations

import csv
import gzip
import json
import math
import statistics
from pathlib import Path


def inspect_matrix_table(path: Path) -> dict:
    """Inspect a delimited intensity table and return summary metrics."""
    rows = 0
    columns: list[str] = []
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        columns = list(reader.fieldnames or [])
        for _ in reader:
            rows += 1
    return {
        "file": path.name,
        "rows": rows,
        "columns": len(columns),
    }


def summarize_numeric_column(values: list[float]) -> dict:
    """Compute basic non-missing distribution summary for a vector."""
    clean = [v for v in values if v is not None and not math.isnan(v) and v > 0]
    if not clean:
        return {"n": 0, "median": None, "iqr": None}
    ordered = sorted(clean)
    n = len(ordered)
    q1 = ordered[n // 4]
    q3 = ordered[(3 * n) // 4]
    return {
        "n": n,
        "median": statistics.median(ordered),
        "iqr": q3 - q1,
    }


def inspect_gzip_preview(path: Path, max_lines: int = 200) -> dict:
    """Stream up to max_lines from a gzipped text file without full load."""
    count = 0
    header = ""
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
        for idx, line in enumerate(handle):
            if idx == 0:
                header = line.rstrip("\n")
            count += 1
            if count >= max_lines:
                break
    return {"file": path.name, "preview_lines": count, "header": header}


def compare_filter_thresholds(matrix: dict[str, list[float]], min_valid: int) -> dict:
    """Compare entity counts and median intensity before and after valid-value filtering."""
    pre_values: list[float] = []
    post_values: list[float] = []
    kept = 0
    total = 0
    for row_vals in matrix.values():
        total += 1
        valid = [v for v in row_vals if v is not None and not math.isnan(v)]
        pre_values.extend(valid)
        if len(valid) >= min_valid:
            kept += 1
            post_values.extend(valid)
    return {
        "total_entities": total,
        "kept_entities": kept,
        "pre_summary": summarize_numeric_column(pre_values),
        "post_summary": summarize_numeric_column(post_values),
    }


def export_summary_tables(out_dir: Path, audit_rows: list[dict], summary_payload: dict) -> None:
    """Write consolidated summary TSV and JSON artifacts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tsv_path = out_dir / "summary-audit.tsv"
    if audit_rows:
        keys = list(audit_rows[0].keys())
        with tsv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=keys, delimiter="\t")
            writer.writeheader()
            writer.writerows(audit_rows)
    json_path = out_dir / "summary-metrics.json"
    json_path.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")


def main(base_dir: str) -> None:
    """Run local summary check across tabular inputs under base_dir."""
    root = Path(base_dir)
    audits = [inspect_matrix_table(p) for p in sorted(root.glob("*.tsv"))]
    payload = {"inputs_checked": len(audits)}
    export_summary_tables(root / "out", audits, payload)


if __name__ == "__main__":
    main(".")
