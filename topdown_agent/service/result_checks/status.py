"""Three-level verification status judgement from L1-L3 check results."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .models import (
    CheckLayer,
    CheckResult,
    CheckStatus,
    DomainCheckInput,
    VerificationOutcome,
    VerificationReasonCode,
    VerificationStatus,
)


def _layer_passed(
    results: Sequence[CheckResult],
    layer: CheckLayer,
    *,
    allow_skipped: bool,
) -> tuple[bool, str]:
    if any(item.layer is not layer for item in results):
        raise ValueError(f"expected all check results to belong to layer {layer.value}")
    if not results:
        return False, f"{layer.value} has no check results"
    if any(item.status is CheckStatus.FAILED for item in results):
        return False, f"{layer.value} failed"
    if any(item.status is CheckStatus.ERROR for item in results):
        return False, f"{layer.value} errored"
    if not allow_skipped and any(item.status is CheckStatus.SKIPPED for item in results):
        return False, f"{layer.value} has skipped check(s)"
    if any(item.status is CheckStatus.PASSED for item in results):
        return True, f"{layer.value} passed"
    return False, f"{layer.value} skipped"


def _l4_passed(results: Sequence[Any] | None) -> tuple[bool, str]:
    if not results:
        return True, ""
    for item in results:
        layer = getattr(item, "layer", None)
        if layer != "L4":
            raise ValueError(f"expected all L4 check results to belong to layer L4, got {layer!r}")
    blocking = [item for item in results if not getattr(item, "advisory", False)]
    if not blocking:
        return True, ""
    if any(item.status is CheckStatus.FAILED for item in blocking):
        return False, "L4 failed"
    if any(item.status is CheckStatus.ERROR for item in blocking):
        return False, "L4 errored"
    if any(item.status is CheckStatus.SKIPPED for item in blocking):
        return False, "L4 has skipped check(s)"
    if any(item.status is CheckStatus.PASSED for item in blocking):
        return True, "L4 passed"
    return False, "L4 skipped"


def determine_verification_status(
    l1_results: Sequence[CheckResult],
    l2_results: Sequence[CheckResult],
    l3: DomainCheckInput | None = None,
    *,
    l4_results: Sequence[Any] | None = None,
) -> VerificationOutcome:
    """Compute the three-level verification status from L1, L2, optional L3, and optional L4 results.

    Explicit L1 exception: optional L1 sub-checks (table row checks when no table
    outputs exist, or log scanning when no logs were supplied) may be ``SKIPPED``
    without blocking L1, provided at least one L1 check passed and none failed or
    errored. L2, mapped L3, and declared L4 do not allow any ``SKIPPED`` result.
    """
    l1_ok, l1_note = _layer_passed(l1_results, CheckLayer.L1, allow_skipped=True)
    l2_ok, l2_note = _layer_passed(l2_results, CheckLayer.L2, allow_skipped=False)
    mapped = l3 is not None and l3.mapped
    l3_ok: bool | None = None
    l3_note = "artifact type is not mapped to a standard concept"
    if mapped and l3 is not None:
        l3_ok, l3_note = _layer_passed(l3.results, CheckLayer.L3, allow_skipped=False)
    l4_ok, l4_note = _l4_passed(l4_results)

    if not l1_ok:
        return VerificationOutcome(VerificationStatus.UNVERIFIED, l1_note, False, l2_ok, l3_ok)
    if not l2_ok:
        return VerificationOutcome(VerificationStatus.UNVERIFIED, f"L1 passed, but {l2_note}", True, False, l3_ok)
    if not mapped:
        if not l4_ok:
            return VerificationOutcome(VerificationStatus.UNVERIFIED, f"L1-L2 passed, but {l4_note}", True, True, None)
        return VerificationOutcome(VerificationStatus.FORMAT_VALID, f"L1-L2 passed; {l3_note}", True, True, None)
    if not l3_ok:
        return VerificationOutcome(VerificationStatus.UNVERIFIED, f"L1-L2 passed, but {l3_note}", True, True, False)
    if not l4_ok:
        return VerificationOutcome(VerificationStatus.UNVERIFIED, f"L1-L3 passed, but {l4_note}", True, True, True)
    return VerificationOutcome(VerificationStatus.DOMAIN_VERIFIED, "L1-L3 passed", True, True, True)


def serialize_l4_results(results: Sequence[Any]) -> list[dict[str, Any]]:
    """Serialize L4 check outcomes for persistence in run execution metadata."""
    return [
        {
            "name": r.name,
            "status": r.status.value,
            "reason": r.reason,
            **({"target": r.target} if r.target else {}),
            **({"advisory": True} if getattr(r, "advisory", False) else {}),
        }
        for r in results
    ]


def _l4_reason_entry(item: Any) -> dict[str, str]:
    code = (
        VerificationReasonCode.NOT_CHECKED.value
        if item.status is CheckStatus.SKIPPED
        else VerificationReasonCode.CHECKER_ERROR.value
    )
    text = f"L4 check {item.name}: {item.reason or item.status.value}"
    clean = " ".join(text.split())
    msg = clean if len(clean) <= 200 else clean[:199] + "…"
    entry: dict[str, str] = {"code": code, "message": msg}
    target = getattr(item, "target", None)
    if isinstance(target, str) and target.strip():
        entry["file"] = Path(target).name or target
    return entry


def apply_l4_to_verification(
    verification: Mapping[str, Any] | None,
    l4_results: Sequence[Any],
) -> dict[str, Any]:
    """Incorporate L4 check outcomes into a serialized verification summary via ``determine_verification_status``."""
    base = dict(verification) if isinstance(verification, Mapping) else {
        "status": VerificationStatus.UNVERIFIED.value,
        "reasons": [],
    }
    if not l4_results:
        return base
    st = str(base.get("status") or VerificationStatus.UNVERIFIED.value)
    l1_pass = (CheckResult(CheckLayer.L1, "l1.summary", CheckStatus.PASSED),)
    l2_pass = (CheckResult(CheckLayer.L2, "l2.summary", CheckStatus.PASSED),)
    l3_in = (
        DomainCheckInput(mapped=True, results=(CheckResult(CheckLayer.L3, "l3.summary", CheckStatus.PASSED),))
        if st == VerificationStatus.DOMAIN_VERIFIED.value
        else DomainCheckInput(mapped=False)
    )
    if st == VerificationStatus.UNVERIFIED.value:
        l1_pass = (CheckResult(CheckLayer.L1, "l1.summary", CheckStatus.FAILED),)
    outcome = determine_verification_status(l1_pass, l2_pass, l3_in, l4_results=l4_results)
    if outcome.status is not VerificationStatus.UNVERIFIED:
        return {"status": outcome.status.value, "reasons": []}
    reasons = list(base.get("reasons") or ())
    for item in l4_results:
        if getattr(item, "advisory", False):
            continue
        if item.status is not CheckStatus.PASSED and len(reasons) < 5:
            reasons.append(_l4_reason_entry(item))
    return {"status": outcome.status.value, "reasons": reasons[:5]}
