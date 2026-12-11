#!/usr/bin/env python3
"""Verify smoke run records and append an auditable integration_record entry (L5S s2.5).

Reads .run/status.json, .run/execution.json, and .run/facts.json from a copied
check-<n> record directory, validates products/rows/processed counts and optional
reference outputs, and writes trial-<n>.json + integration_record.jsonl.
"""
from __future__ import annotations

import argparse
import csv
import fnmatch
import json
import re
import sys
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _scriptkit.envelope import OutPathError, emit_error, emit_ok, resolve_out_dir

_IN_PROGRESS_STATES = frozenset({"PENDING", "QUEUED", "RUNNING", "STARTING"})
_FAILED_STATES = frozenset({"FAILED", "ERROR", "TIMEOUT", "CANCELLED"})
_TABULAR_EXTS = frozenset({".tsv", ".csv", ".txt", ".tab"})


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _rel_display(path: Path, ws: Path) -> str:
    try:
        return str(path.resolve().relative_to(ws.resolve()))
    except ValueError:
        return str(path)


def _count_tabular(path: Path) -> tuple[list[str] | None, int | None]:
    if path.suffix.lower() not in _TABULAR_EXTS or not path.is_file():
        return None, None
    delimiter = "," if path.suffix.lower() == ".csv" else "\t"
    try:
        with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            lines = [ln for ln in fh if ln.strip() and not ln.lstrip().startswith("#")]
    except OSError:
        return None, None
    if not lines:
        return [], 0
    rows = list(csv.reader(lines, delimiter=delimiter))
    return rows[0], max(0, len(rows) - 1)


def _merge_product_entry(by_name: dict[str, dict[str, Any]], item: dict[str, Any]) -> None:
    raw_path = str(item.get("file") or item.get("rel") or item.get("path") or "")
    if not raw_path:
        return
    cur = by_name.setdefault(
        Path(raw_path).name,
        {"file": raw_path, "data_rows": None, "bytes": 0, "columns": None},
    )
    row_val = item.get("data_rows", item.get("rows", item.get("records")))
    if row_val is not None:
        cur["data_rows"] = int(row_val)
    size_val = item.get("bytes", item.get("size_bytes"))
    if size_val is not None:
        cur["bytes"] = int(size_val)
    if isinstance(item.get("columns"), list):
        cur["columns"] = [str(c) for c in item["columns"]]


def _enrich_product_file(node_dir: Path, prod: dict[str, Any]) -> None:
    candidate = node_dir / prod["file"]
    if not candidate.is_file():
        candidate = node_dir / Path(prod["file"]).name
    if not candidate.is_file():
        return
    if prod["bytes"] == 0:
        prod["bytes"] = candidate.stat().st_size
    cols, data_rows = _count_tabular(candidate)
    if prod["columns"] is None and cols is not None:
        prod["columns"] = cols
    if prod["data_rows"] is None and data_rows is not None:
        prod["data_rows"] = data_rows


def _collect_products(
    node_dir: Path,
    obs: dict[str, Any],
    facts: dict[str, Any],
) -> list[dict[str, Any]]:
    by_name: dict[str, dict[str, Any]] = {}
    summary = facts.get("output_summary") if isinstance(facts.get("output_summary"), dict) else {}
    entries = [*(obs.get("outputs") or ()), *(summary.get("files") or ()), *(facts.get("products") or ())]
    for item in entries:
        if isinstance(item, dict):
            _merge_product_entry(by_name, item)
    for prod in by_name.values():
        _enrich_product_file(node_dir, prod)
    return list(by_name.values())


def _classify_failure_hint(exit_code: int | None, log_text: str) -> str:
    low = log_text.lower()
    if "read-only file system" in low:
        return "staging"
    if exit_code in (126, 127) or any(m in low for m in ("not found", "cannot execute", "no such file")):
        return "environment"
    if "license" in low or re.search(r"\bkey\b", low) is not None:
        return "license"
    if exit_code == 2 or any(m in low for m in ("usage:", "unknown option", "unrecognized option", "invalid option")):
        return "argv"
    return "argv"


def _gather_log_text(dot_run: Path, status: dict[str, Any], obs: dict[str, Any]) -> str:
    parts = [
        str(status.get("error_message") or ""),
        str(status.get("error_code") or ""),
        str(obs.get("stderr") or ""),
        str(obs.get("log_tail") or ""),
    ]
    for name in ("stderr.log", "stdout.log", "log.txt"):
        p = dot_run / name
        if p.is_file():
            try:
                parts.append(p.read_text(encoding="utf-8", errors="replace")[-4000:])
            except OSError:
                continue
    return "\n".join(parts)


def _find_meta_manifests(pack_dir: Path) -> list[Path]:
    if (pack_dir / "meta.yml").is_file():
        return [pack_dir / "meta.yml"]
    suite_dir = pack_dir if (pack_dir / "suite.yml").is_file() else None
    if suite_dir is None and pack_dir.is_dir():
        vers = [p for p in sorted(pack_dir.iterdir()) if p.is_dir() and (p / "suite.yml").is_file()]
        suite_dir = vers[0] if len(vers) == 1 else None
    if suite_dir is None or not (suite_dir / "tools").is_dir():
        return []
    return sorted(p / "meta.yml" for p in (suite_dir / "tools").iterdir() if p.is_dir() and (p / "meta.yml").is_file())


def _missing_required_patterns(pack_dir: Path | None, node_dir: Path, products: list[dict[str, Any]]) -> list[str]:
    if pack_dir is None:
        return []
    missing: list[str] = []
    for manifest in _find_meta_manifests(pack_dir):
        try:
            doc = yaml.safe_load(manifest.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError):
            continue
        if not isinstance(doc, dict):
            continue
        for out_spec in doc.get("outputs") or ():
            if not isinstance(out_spec, dict) or out_spec.get("required") is False:
                continue
            pattern = str(out_spec.get("pattern") or out_spec.get("glob") or "")
            if not pattern:
                continue
            matched = any(
                (fnmatch.fnmatch(p["file"], pattern) or fnmatch.fnmatch(Path(p["file"]).name, pattern))
                and (p.get("bytes", 0) > 0 or (node_dir / Path(p["file"]).name).is_file())
                for p in products
            )
            if not matched and not any(node_dir.glob(pattern)):
                missing.append(pattern)
    return missing


def _has_zero_records(facts: dict[str, Any], products: list[dict[str, Any]]) -> bool:
    summary = facts.get("output_summary") if isinstance(facts.get("output_summary"), dict) else {}
    if summary.get("has_zero_records") is True or summary.get("all_zero_records") is True:
        return True
    row_counts = [p["data_rows"] for p in products if p.get("data_rows") is not None]
    return bool(row_counts) and all(cnt == 0 for cnt in row_counts)


def _nothing_processed(facts: dict[str, Any]) -> bool:
    proc = facts.get("processed")
    if not isinstance(proc, list) or not proc:
        return False
    counts = [int(item.get("count", 0) or 0) for item in proc if isinstance(item, dict)]
    return bool(counts) and sum(counts) == 0


def _compare_reference(
    ref_path: Path,
    node_dir: Path,
    products: list[dict[str, Any]],
) -> dict[str, Any] | None:
    exp_cols, exp_rows = _count_tabular(ref_path)
    if exp_cols is None:
        return {"error": f"reference file {ref_path} could not be read as TSV/CSV"}
    act_cols: list[str] | None = None
    act_rows: int | None = None
    for prod in products:
        cand = node_dir / prod["file"]
        if not cand.is_file():
            cand = node_dir / Path(prod["file"]).name
        if cand.is_file() and cand.suffix.lower() in _TABULAR_EXTS:
            act_cols, act_rows = _count_tabular(cand)
            break
        if prod.get("columns") is not None:
            act_cols, act_rows = prod["columns"], prod.get("data_rows")
            break
    if act_cols is None:
        return {"expected_columns": exp_cols, "expected_rows": exp_rows, "actual_columns": None, "actual_rows": None}
    diffs: list[str] = []
    if act_cols != exp_cols:
        diffs.append(f"columns differ: expected {exp_cols}, got {act_cols}")
    if exp_rows is not None and act_rows != exp_rows:
        diffs.append(f"row count differs: expected {exp_rows}, got {act_rows}")
    if not diffs:
        return None
    return {
        "differences": diffs,
        "expected_columns": exp_cols,
        "actual_columns": act_cols,
        "expected_rows": exp_rows,
        "actual_rows": act_rows,
    }


def _resolve_integration_dir(run_dir: Path, out_dir: Path | None, ws: Path) -> Path:
    if out_dir is not None:
        return resolve_out_dir(out_dir, workspace=ws)
    target = run_dir.parent.parent if run_dir.name == ".run" else run_dir.parent
    return resolve_out_dir(target, workspace=ws)


def _write_records(
    integ_dir: Path,
    run_dir: Path,
    summary_payload: dict[str, Any],
    ws: Path,
) -> tuple[str, str]:
    integ_dir.mkdir(parents=True, exist_ok=True)
    match = re.match(r"^check-(\d+)$", run_dir.name)
    idx = int(match.group(1)) if match else len(list(integ_dir.glob("trial-*.json"))) + 1
    trial_path = integ_dir / f"trial-{idx}.json"
    while trial_path.exists():
        idx += 1
        trial_path = integ_dir / f"trial-{idx}.json"
    trial_path.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
    record_path = integ_dir / "integration_record.jsonl"
    line = {
        "job_id": summary_payload["job_id"],
        "argv": summary_payload["argv"],
        "exit_code": summary_payload["exit_code"],
        "products": summary_payload["products"],
        "verdict": summary_payload["verdict"],
    }
    with record_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(line) + "\n")
    return _rel_display(trial_path, ws), _rel_display(record_path, ws)


def _record_failure_data(
    paths: tuple[Path, Path, Path],
    base_data: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    integ_dir, node_dir, ws = paths
    _, rec_rel = _write_records(integ_dir, node_dir, {**base_data, "verdict": "failed"}, ws)
    return {**base_data, **(extra or {}), "record_path": rec_rel}


def _check_verdict_failure(
    args: argparse.Namespace,
    dot_run: Path,
    paths: tuple[Path, Path, Path],
    ctx: tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], str],
) -> int | None:
    _, node_dir, _ = paths
    status, obs, facts, base_data, st_val = ctx
    exit_code = base_data["exit_code"]
    if st_val in _FAILED_STATES or (exit_code is not None and exit_code != 0):
        hint = _classify_failure_hint(exit_code, _gather_log_text(dot_run, status, obs))
        return emit_error(
            "RUN_FAILED",
            f"tool run exited {exit_code} with status {st_val or 'FAILED'} (hint: {hint})",
            "inspect argv and tool logs under .run/, adjust meta.yml, and re-run check",
            data=_record_failure_data(paths, base_data, {"hint_class": hint}),
        )
    missing = _missing_required_patterns(args.pack, node_dir, base_data["products"])
    if missing:
        return emit_error(
            "REQUIRED_OUTPUT_MISSING",
            f"required output pattern(s) missing or empty: {', '.join(missing)}",
            "fix outputs[].pattern or run.argv.output in meta.yml and re-run check",
            data=_record_failure_data(paths, base_data, {"missing_patterns": missing}),
        )
    if _has_zero_records(facts, base_data["products"]):
        return emit_error(
            "ZERO_RECORDS",
            "tool exited 0 but its output table contains zero data rows",
            "review example inputs and result parameters in meta.yml, then re-run check",
            data=_record_failure_data(paths, base_data, {"hint_class": "usage_or_params"}),
        )
    if _nothing_processed(facts):
        return emit_error(
            "NOTHING_PROCESSED",
            "tool reported processing 0 input items",
            "verify input wiring and parameters match the example input",
            data=_record_failure_data(paths, base_data, {"hint_class": "usage_or_params"}),
        )
    if args.reference is not None:
        diff = _compare_reference(args.reference, node_dir, base_data["products"])
        if diff is not None:
            return emit_error(
                "REFERENCE_MISMATCH",
                "smoke output columns or row count differ from reference output",
                "inspect data.differences against meta.yml parameters and output parsing",
                data=_record_failure_data(paths, base_data, diff),
            )
    return None


def _evaluate_run(
    args: argparse.Namespace,
    node_dir: Path,
    dot_run: Path,
    integ_dir: Path,
    ws: Path,
) -> int:
    status = _load_json(dot_run / "status.json")
    execution = _load_json(dot_run / "execution.json")
    if status is None or execution is None:
        return emit_error(
            "RUN_NOT_FOUND",
            f"missing .run/status.json or .run/execution.json under {node_dir}",
            "run register_toolpack(action='check', ...) first and pass its check-<n> record directory",
            field="run_dir",
        )
    st_val = str(status.get("status") or "").upper()
    if st_val in _IN_PROGRESS_STATES:
        return emit_error(
            "RUN_NOT_FINISHED",
            f"run under {node_dir} has status {st_val!r}",
            "wait until the run reaches a terminal state before calling trial_report.py",
            field="run_dir",
        )
    facts = _load_json(dot_run / "facts.json") or {}
    obs = execution.get("observation") if isinstance(execution.get("observation"), dict) else {}
    job_id = str(
        execution.get("job_id") or execution.get("run_id")
        or status.get("job_id") or status.get("run_id") or ""
    )
    products = _collect_products(node_dir, obs, facts)
    base_data: dict[str, Any] = {
        "job_id": job_id,
        "argv": [str(a) for a in (execution.get("argv") or ())],
        "exit_code": obs.get("exit_code", status.get("exit_code")),
        "products": products,
        "processed": list(facts.get("processed") or ()),
    }
    paths = (integ_dir, node_dir, ws)
    failed_rc = _check_verdict_failure(args, dot_run, paths, (status, obs, facts, base_data, st_val))
    if failed_rc is not None:
        return failed_rc
    trial_rel, rec_rel = _write_records(integ_dir, node_dir, {**base_data, "verdict": "passed"}, ws)
    return emit_ok(
        {**base_data, "trial_path": trial_rel, "record_path": rec_rel},
        next="verification passed; ask the parent agent to run register_toolpack(action='register', path=...)",
    )


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Verify check-<n>/.run records and log integration_record.jsonl.")
    ap.add_argument("--run-dir", required=True, type=Path, help="Copied smoke record directory check-<n>/")
    ap.add_argument("--pack", type=Path, default=None, help="Optional draft pack directory to check required outputs")
    ap.add_argument("--reference", type=Path, default=None, help="Optional reference TSV/CSV for column/row checks")
    ap.add_argument("--out-dir", type=Path, default=None, help="Optional integration directory override")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    ws = Path.cwd().resolve()
    raw_dir = args.run_dir
    dot_run = raw_dir if raw_dir.name == ".run" else raw_dir / ".run"
    node_dir = dot_run.parent
    if not dot_run.is_dir():
        return emit_error(
            "RUN_NOT_FOUND",
            f"run record directory not found: {dot_run}",
            "run register_toolpack(action='check', ...) first to produce check-<n>/.run/",
            field="run_dir",
        )
    try:
        integ_dir = _resolve_integration_dir(raw_dir, args.out_dir, ws)
    except OutPathError as exc:
        return emit_error(
            "OUT_PATH_OUTSIDE_WORKSPACE",
            f"record directory is outside workspace: {exc}",
            "keep --run-dir and --out-dir inside the conversation workspace",
            field="out_dir",
        )
    return _evaluate_run(args, node_dir, dot_run, integ_dir, ws)


if __name__ == "__main__":
    raise SystemExit(main())
