"""Post-run verification evaluation and multi-step aggregation helpers."""
from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from itertools import zip_longest
from pathlib import Path
from typing import Any

from .. import claiming
from . import l1, l2, status
from .models import (
    CheckLayer,
    CheckResult,
    CheckStatus,
    DomainCheckInput,
    VerificationOutcome,
    VerificationReasonCode,
    VerificationStatus,
)

logger = logging.getLogger(__name__)

MAX_L2_FILES = 200
_MAX_REASONS = 5
_MAX_REASON_CHARS = 200
_STATUS_RANK: dict[str, int] = {
    VerificationStatus.UNVERIFIED.value: 0,
    VerificationStatus.FORMAT_VALID.value: 1,
    VerificationStatus.DOMAIN_VERIFIED.value: 2,
}
_VALID_CODES: frozenset[str] = frozenset(code.value for code in VerificationReasonCode)
_L1_FAIL_CODES: dict[str, VerificationReasonCode] = {
    "l1.exit_code": VerificationReasonCode.EXIT_FAILED,
    "l1.required_outputs": VerificationReasonCode.OUTPUT_MISSING,
    "l1.table_data_rows": VerificationReasonCode.TABLE_EMPTY,
    "l1.log_errors": VerificationReasonCode.LOG_ERROR,
}


def _clip(text: str) -> str:
    clean = " ".join(text.split())
    return clean if len(clean) <= _MAX_REASON_CHARS else clean[: _MAX_REASON_CHARS - 1] + "…"


def _make_reason(
    code: VerificationReasonCode,
    message: str,
    *,
    file_name: str | None = None,
    step: str | None = None,
) -> dict[str, str]:
    entry: dict[str, str] = {"code": code.value, "message": _clip(message)}
    if file_name:
        entry["file"] = file_name
    if step:
        entry["step"] = step
    return entry


def checker_error_verification(exc: BaseException) -> dict[str, Any]:
    """Build a fail-open unverified payload for an unexpected checker exception."""
    return {
        "status": VerificationStatus.UNVERIFIED.value,
        "reasons": [
            _make_reason(
                VerificationReasonCode.CHECKER_ERROR,
                f"checker error ({type(exc).__name__}): {exc}",
            ),
        ],
    }


def not_checked_verification(message: str, *, step: str | None = None) -> dict[str, Any]:
    """Build an unverified payload when a completed step lacks a verification record."""
    return {
        "status": VerificationStatus.UNVERIFIED.value,
        "reasons": [
            _make_reason(VerificationReasonCode.NOT_CHECKED, message, step=step),
        ],
    }


def _code_for_check(item: CheckResult) -> VerificationReasonCode:
    if item.status is CheckStatus.ERROR:
        return VerificationReasonCode.CHECKER_ERROR
    if item.layer is CheckLayer.L1:
        if item.status is CheckStatus.SKIPPED:
            return VerificationReasonCode.NOT_CHECKED
        return _L1_FAIL_CODES.get(item.name, VerificationReasonCode.EXIT_FAILED)
    if item.name == "l2.file_limit":
        return VerificationReasonCode.NOT_CHECKED
    if item.status is CheckStatus.SKIPPED:
        return VerificationReasonCode.UNCHECKED_TYPE
    return VerificationReasonCode.FORMAT_INVALID


def _format_item(item: CheckResult) -> dict[str, str]:
    file_name = (Path(item.target).name or item.target) if item.target else None
    return _make_reason(
        _code_for_check(item),
        item.reason or item.status.value,
        file_name=file_name,
    )


def _dedup_reasons(raw: Sequence[dict[str, str]]) -> list[dict[str, str]]:
    seen: set[tuple[str, str, str, str]] = set()
    out: list[dict[str, str]] = []
    for entry in raw:
        key = (entry["code"], entry.get("file", ""), entry.get("step", ""), entry["message"])
        if key not in seen:
            seen.add(key)
            out.append(entry)
            if len(out) >= _MAX_REASONS:
                break
    return out


def _collect_reasons(
    outcome: VerificationOutcome,
    l1_results: Sequence[CheckResult],
    l2_results: Sequence[CheckResult],
) -> list[dict[str, str]]:
    if outcome.status in (VerificationStatus.DOMAIN_VERIFIED, VerificationStatus.FORMAT_VALID):
        return []
    raw: list[dict[str, str]] = []
    if not outcome.l1_passed:
        l1_bad = [r for r in l1_results if r.status in (CheckStatus.FAILED, CheckStatus.ERROR)]
        l1_src = l1_bad or [r for r in l1_results if r.status is CheckStatus.SKIPPED]
        raw.extend(_format_item(r) for r in l1_src)
    if not outcome.l2_passed:
        l2_bad = [r for r in l2_results if r.status in (CheckStatus.FAILED, CheckStatus.ERROR, CheckStatus.SKIPPED)]
        if l2_bad:
            raw.extend(_format_item(r) for r in l2_bad)
        else:
            raw.append(_make_reason(VerificationReasonCode.NOT_CHECKED, "no claimed outputs to check"))
    return _dedup_reasons(raw) or [_make_reason(VerificationReasonCode.NOT_CHECKED, outcome.reason)]


def _select_l2_targets(
    typed_files: Sequence[tuple[str, str]],
) -> tuple[list[tuple[str, str]], int]:
    """Select up to ``MAX_L2_FILES`` entries round-robin by type so minority types stay covered."""
    if len(typed_files) <= MAX_L2_FILES:
        return list(typed_files), 0
    buckets: dict[str, list[tuple[str, str]]] = {}
    for pair in typed_files:
        buckets.setdefault(pair[0], []).append(pair)
    ordered = [pair for row in zip_longest(*buckets.values()) for pair in row if pair is not None]
    selected = ordered[:MAX_L2_FILES]
    return selected, len(typed_files) - len(selected)


def _l2_results_for(spec: Any, output_files: Sequence[str], output_root: Path) -> tuple[CheckResult, ...]:
    typed: list[tuple[str, str]] = []
    for raw_path in output_files:
        decl = claiming.match_output_decl(spec, raw_path, output_root)
        type_id = str(getattr(decl, "type", "") or "file")
        typed.append((type_id, raw_path))
    selected, skipped = _select_l2_targets(typed)
    results = [l2.run_l2_check(type_id, raw_path, root=output_root) for type_id, raw_path in selected]
    if skipped > 0:
        results.append(
            CheckResult(
                layer=CheckLayer.L2,
                name="l2.file_limit",
                status=CheckStatus.SKIPPED,
                reason=f"{skipped} additional output file(s) not checked (limit {MAX_L2_FILES})",
            ),
        )
    return tuple(results)


def evaluate_run_verification(
    l1_input: l1.L1Input,
    *,
    output_files: Sequence[str],
) -> dict[str, Any]:
    """Run L1 and L2 checks and return a fail-open serialized verification summary."""
    try:
        l1_results = l1.run_l1_checks(l1_input)
        l2_results = _l2_results_for(l1_input.spec, output_files, l1_input.output_root)
        outcome = status.determine_verification_status(
            l1_results,
            l2_results,
            DomainCheckInput(mapped=False),
        )
        return {
            "status": outcome.status.value,
            "reasons": _collect_reasons(outcome, l1_results, l2_results),
        }
    except Exception as exc:  # isolation point: post-run verification is fail-open and logged
        logger.exception("Post-run verification failed")
        return checker_error_verification(exc)


def _normalize_reason(raw: Any) -> dict[str, str] | None:
    if not isinstance(raw, Mapping):
        return None
    code = raw.get("code")
    msg = raw.get("message")
    if not isinstance(code, str) or code not in _VALID_CODES:
        return None
    if not isinstance(msg, str) or not msg.strip():
        return None
    entry: dict[str, str] = {"code": code, "message": _clip(msg)}
    file_val = raw.get("file")
    if isinstance(file_val, str) and file_val.strip():
        entry["file"] = file_val.strip()
    step_val = raw.get("step")
    if isinstance(step_val, str) and step_val.strip():
        entry["step"] = step_val.strip()
    return entry


def normalize_verification(raw: Any) -> dict[str, Any] | None:
    """Validate and normalize a persisted verification mapping, or return ``None``."""
    if not isinstance(raw, Mapping):
        return None
    st = raw.get("status")
    if not isinstance(st, str) or st not in _STATUS_RANK:
        return None
    if st != VerificationStatus.UNVERIFIED.value:
        return {"status": st, "reasons": []}
    raw_reasons = raw.get("reasons")
    reasons: list[dict[str, str]] = []
    if isinstance(raw_reasons, list):
        for item in raw_reasons:
            norm = _normalize_reason(item)
            if norm is not None:
                reasons.append(norm)
    return {"status": st, "reasons": _dedup_reasons(reasons)}


def summarize_verifications(
    items: Sequence[tuple[str | None, Mapping[str, Any]]],
) -> dict[str, Any] | None:
    """Aggregate per-step verification records using worst-of-three status."""
    valid: list[tuple[str | None, dict[str, Any]]] = []
    for label, raw in items:
        norm = normalize_verification(raw)
        if norm is not None:
            valid.append((label, norm))
    if not valid:
        return None
    worst_status = min((v["status"] for _, v in valid), key=lambda s: _STATUS_RANK[s])
    if worst_status != VerificationStatus.UNVERIFIED.value:
        return {"status": worst_status, "reasons": []}
    matching = [(lbl, v) for lbl, v in valid if v["status"] == worst_status]
    distinct_steps = {lbl for lbl, v in matching if lbl and v["reasons"]}
    tag_step = len(distinct_steps) > 1
    raw_reasons: list[dict[str, str]] = []
    for lbl, v in matching:
        for reason in v["reasons"]:
            if tag_step and lbl and "step" not in reason:
                raw_reasons.append({**reason, "step": lbl})
            else:
                raw_reasons.append(reason)
    return {"status": worst_status, "reasons": _dedup_reasons(raw_reasons)}
