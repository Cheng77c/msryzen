"""L1 process-level result checks reusing existing claiming, declarative, and log helpers."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .. import artifact_types, claiming, declarative, failure_words
from .models import (
    CheckLayer,
    CheckResult,
    CheckStatus,
    known_artifact_types,
    stat_regular_beneath,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class L1Input:
    """Inputs evaluated by the L1 process check engine."""

    spec: Any
    exit_code: int | None
    claimed: tuple[str, ...]
    output_root: Path
    stale: tuple[str, ...] = ()
    interrupted: tuple[int, int] | None = None
    signal_as_exit_code: bool = False
    log_lines: tuple[str, ...] | None = None
    table_paths: tuple[Path, ...] | None = None
    workspace_root: Path | None = None


def _l1(name: str, status: CheckStatus, reason: str, target: str | None = None) -> CheckResult:
    return CheckResult(layer=CheckLayer.L1, name=name, status=status, reason=reason, target=target)


def _is_nonempty_regular_beneath(output_root: Path, raw: str) -> bool:
    _, st, err = stat_regular_beneath(output_root, raw)
    return err is None and st is not None and st.st_size > 0


def _discover_table_paths(inp: L1Input) -> tuple[Path, ...]:
    if inp.table_paths is not None:
        return inp.table_paths
    types = known_artifact_types()
    found: list[Path] = []
    for raw in inp.claimed:
        decl = claiming.match_output_decl(inp.spec, raw, inp.output_root)
        if decl is None or getattr(decl, "allow_empty", False):
            continue
        type_id = str(getattr(decl, "type", "") or "")
        if ".tsv" not in artifact_types.extensions_of(types, type_id):
            continue
        if _is_nonempty_regular_beneath(inp.output_root, raw):
            found.append(Path(raw))
    return tuple(found)


def _verdict_to_results(inp: L1Input, verdict: claiming.Judgement) -> tuple[CheckResult, CheckResult]:
    if verdict.status != "completed" and verdict.error_code in ("NON_ZERO_EXIT", "LOST"):
        return (
            _l1("l1.exit_code", CheckStatus.FAILED, verdict.message),
            _l1("l1.required_outputs", CheckStatus.SKIPPED, "skipped because process exit failed"),
        )
    if verdict.status != "completed":
        exit_reason = "exit code 0" if inp.exit_code == 0 else f"exit code {inp.exit_code} accepted"
        return (
            _l1("l1.exit_code", CheckStatus.PASSED, exit_reason),
            _l1("l1.required_outputs", CheckStatus.FAILED, verdict.message),
        )
    exit_reason = verdict.warnings[0] if verdict.warnings else "exit code 0"
    return (
        _l1("l1.exit_code", CheckStatus.PASSED, exit_reason),
        _l1("l1.required_outputs", CheckStatus.PASSED, "required outputs present and non-empty"),
    )


def _check_exit_and_outputs(inp: L1Input) -> tuple[CheckResult, CheckResult]:
    try:
        verdict = claiming.judge(
            inp.spec,
            inp.exit_code,
            inp.claimed,
            inp.output_root,
            stale=inp.stale,
            interrupted=inp.interrupted,
            signal_as_exit_code=inp.signal_as_exit_code,
        )
    except Exception as exc:  # isolation point: L1 verdict check is fail-open and logged
        logger.exception("L1 exit/output judgement raised")
        return (
            _l1("l1.exit_code", CheckStatus.ERROR, f"checker error ({type(exc).__name__}): {exc}"),
            _l1("l1.required_outputs", CheckStatus.SKIPPED, "skipped because process judgement errored"),
        )
    return _verdict_to_results(inp, verdict)


def _check_one_table(path: Path) -> CheckResult:
    try:
        failure, notes = declarative.run_check("table.has_data_rows", path, {"min": 1}, {})
    except Exception as exc:  # isolation point: L1 table check is fail-open and logged
        logger.exception("L1 table row check raised on %s", path)
        return _l1(
            "l1.table_data_rows",
            CheckStatus.ERROR,
            f"checker error ({type(exc).__name__}): {exc}",
            str(path),
        )
    if failure is not None:
        return _l1("l1.table_data_rows", CheckStatus.FAILED, failure, str(path))
    reason = "; ".join(notes) if notes else "table has header and data rows"
    return _l1("l1.table_data_rows", CheckStatus.PASSED, reason, str(path))


def _check_tables(inp: L1Input) -> tuple[CheckResult, ...]:
    try:
        paths = _discover_table_paths(inp)
    except Exception as exc:  # isolation point: L1 table discovery is fail-open and logged
        logger.exception("L1 table discovery raised")
        return (_l1("l1.table_data_rows", CheckStatus.ERROR, f"checker error ({type(exc).__name__}): {exc}"),)
    if not paths:
        return (_l1("l1.table_data_rows", CheckStatus.SKIPPED, "no non-empty table outputs to check"),)
    return tuple(_check_one_table(path) for path in paths)


def _check_logs(inp: L1Input) -> CheckResult:
    has_sources = bool(getattr(inp.spec, "failure_sources", ()))
    if inp.log_lines is None and not has_sources:
        return _l1("l1.log_errors", CheckStatus.SKIPPED, "no log lines provided")
    lines = inp.log_lines or ()
    try:
        runtime_note = claiming.known_runtime_failure(inp.spec, "\n".join(lines))
        words = failure_words.tool_words(
            inp.spec,
            inp.output_root,
            lines,
            workspace_root=inp.workspace_root,
        )
    except Exception as exc:  # isolation point: L1 log check is fail-open and logged
        logger.exception("L1 log error scan raised")
        return _l1("l1.log_errors", CheckStatus.ERROR, f"checker error ({type(exc).__name__}): {exc}")
    findings = [part for part in (runtime_note, words) if part]
    if findings:
        return _l1("l1.log_errors", CheckStatus.FAILED, " | ".join(findings))
    return _l1("l1.log_errors", CheckStatus.PASSED, "no error patterns found in log")


def run_l1_checks(inp: L1Input) -> tuple[CheckResult, ...]:
    """Run all L1 process checks by delegating to existing service judgements."""
    exit_res, output_res = _check_exit_and_outputs(inp)
    table_results = _check_tables(inp)
    log_res = _check_logs(inp)
    return (exit_res, output_res, *table_results, log_res)
