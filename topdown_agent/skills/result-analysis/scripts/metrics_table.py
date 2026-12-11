#!/usr/bin/env python3
"""Summarize comparable samples in a run group from its recorded metrics."""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from statistics import median
from typing import NamedTuple

script_dir = Path(__file__).resolve().parent
sys.path[:0] = [str(script_dir), str(script_dir.parents[1])]

from _scriptkit.envelope import OutPathError, emit_error, emit_ok, resolve_out_dir
from _write_table import write_table

FACTS_SCHEMA = 2
MAD_SCALE = 0.6744897501960817
FACT_METADATA = {"schema", "source", "file", "files", "coverage", "non_default_params"}


class SampleStep(NamedTuple):
    sample: str
    step: str
    values: dict[str, int | float]


class UnknownFacts(ValueError):
    """A step has a facts file outside the understood contract."""


def _read_object(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return value


def _optional_object(path: Path) -> dict:
    try:
        return _read_object(path)
    except (OSError, ValueError):
        return {}


def _fact_values(facts: dict, prefix: str = "") -> Iterator[tuple[str, int | float]]:
    for name, value in facts.items():
        if name in FACT_METADATA:
            continue
        metric = f"{prefix}{name}"
        if type(value) in {int, float} and math.isfinite(value):
            yield metric, value
        elif isinstance(value, dict):
            yield from _fact_values(value, f"{metric}.")


def _analysis_values(run_files: Path) -> dict[str, int | float]:
    # The current execution ID selects one receipt even when a directory was reused.
    execution = _optional_object(run_files / "execution.json")
    run_id = execution.get("run_id")
    if not isinstance(run_id, str) or not run_id or Path(run_id).name != run_id:
        return {}
    receipt = _optional_object(run_files / f"result-{run_id}.json")
    if receipt.get("schema") != 1 or receipt.get("run_id") != run_id:
        return {}
    try:
        metrics = receipt["result"]["metadata"]["analysis"]["metrics"]
        return {
            metric["id"]: metric["value"]
            for metric in metrics
            if isinstance(metric["id"], str)
            and type(metric["value"]) in {int, float}
            and math.isfinite(metric["value"])
        }
    except (KeyError, TypeError):
        return {}


def _completed_steps(run_dir: Path) -> Iterator[dict]:
    entries = _optional_object(run_dir / ".run" / "run.json").get("steps")
    if not isinstance(entries, list):
        return
    for entry in entries:
        if not isinstance(entry, dict) or entry.get("status") not in ("COMPLETED", "REUSED"):
            continue
        if (
            not entry.get("excluded")
            and isinstance(entry.get("output_dir"), str)
            and entry["output_dir"]
            and isinstance(entry.get("step_id"), str)
        ):
            yield entry


def _samples(run_dir: Path, selected: set[str]) -> list[SampleStep]:
    samples = []
    for entry in _completed_steps(run_dir):
        run_files = run_dir / entry["output_dir"] / ".run"
        path = run_files / "facts.json"
        if not path.is_file():
            continue
        try:
            facts = _read_object(path)
        except (OSError, ValueError) as exc:
            raise UnknownFacts(str(exc)) from exc
        if type(facts.get("schema")) is not int or facts["schema"] != FACTS_SCHEMA:
            raise UnknownFacts(f"{path}: expected schema {FACTS_SCHEMA}, got {facts.get('schema')!r}")
        metrics = dict(_fact_values(facts))
        metrics.update(_analysis_values(run_files))
        if selected:
            metrics = {metric: value for metric, value in metrics.items() if metric in selected}
        step, _, shard = entry["step_id"].partition("[")
        sample = entry.get("sample_key") or shard.removesuffix("]")
        samples.append(SampleStep(sample, step, metrics))
    return samples


def _statistics(samples: list[SampleStep]) -> dict:
    observations: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for record in samples:
        for metric, value in record.values.items():
            observations[record.step][metric].append(value)

    summary = {}
    for step, metrics in observations.items():
        summary[step] = {}
        for metric, values in metrics.items():
            center = median(values)
            mad = median(abs(value - center) for value in values)
            summary[step][metric] = {"n": len(values), "median": center, "mad": mad}
    return summary


def _scored_cells(value: int | float, summary: dict) -> tuple[object, ...]:
    if summary["n"] < 3 or summary["mad"] == 0:
        return value, "", ""
    z_score = MAD_SCALE * ((value - summary["median"]) / summary["mad"])
    return value, z_score, "true" if abs(z_score) > 3 else "false"


def _wide_rows(samples: list[SampleStep], metric_names: list[str], summary: dict) -> Iterator[list[object]]:
    for record in samples:
        row = [record.sample, record.step]
        for metric in metric_names:
            if metric in record.values:
                row.extend(_scored_cells(record.values[metric], summary[record.step][metric]))
            else:
                row.extend(("", "", ""))
        yield row


def main(argv: list[str] | None = None) -> int:
    """Read the current facts schema and write a wide sample-by-step TSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir", type=Path, required=True, help="Workflow group directory containing .run/run.json.",
    )
    parser.add_argument("--metrics", nargs="+", help="Only include these metric names (space or comma separated).")
    parser.add_argument(
        "--out-dir",
        default=str(Path(tempfile.gettempdir()) / "result-analysis"),
        help="Directory for metrics_table.tsv.",
    )
    args = parser.parse_args(argv)
    selected = set(",".join(args.metrics).replace(" ", "").split(",")) if args.metrics else set()
    try:
        out_dir = resolve_out_dir(args.out_dir)
    except OutPathError as exc:
        return emit_error("OUT_PATH_OUTSIDE_WORKSPACE", str(exc), "Use a workspace-relative directory or /tmp.")
    try:
        samples = _samples(args.run_dir, selected)
    except UnknownFacts as exc:
        return emit_error("FACTS_SCHEMA_UNKNOWN", str(exc), "Use a run with readable schema-2 facts.")
    if not samples:
        return emit_error("NO_FACTS_FOUND", "No step facts were found.", "Pass the directory of a completed run group.")

    summary = _statistics(samples)
    metrics = sorted({metric for record in samples for metric in record.values})
    columns = ["sample", "step"]
    for metric in metrics:
        columns.extend((metric, f"{metric}.robust_z", f"{metric}.outlier"))
    path = out_dir / "metrics_table.tsv"
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        write_table(path, columns, _wide_rows(samples, metrics, summary))
    except OSError as exc:
        return emit_error("OUTPUT_WRITE_FAILED", str(exc), "Choose a writable output directory.")

    warnings = []
    if any(stat["n"] < 3 for step in summary.values() for stat in step.values()):
        warnings.append({"code": "TOO_FEW_SAMPLES", "message": "Metrics with fewer than three values have no flags."})
    data = {"path": str(path), "statistics": summary, "warnings": warnings}
    return emit_ok(data, next="Compare within a step using the sample context and downstream results.")


if __name__ == "__main__":
    raise SystemExit(main())
