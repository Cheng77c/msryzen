"""Availability and presentation policy for workflow templates."""
from __future__ import annotations

import json
from pathlib import Path

_POLICY_PATH = Path(__file__).resolve().parents[2] / "templates" / "policy.json"


def _load_unsupported_reasons(path: Path = _POLICY_PATH) -> dict[str, str]:
    raw = json.loads(path.read_text(encoding="utf-8")) or {}
    reasons = raw.get("unsupported_reasons") or {}
    return {str(k): str(v).strip() for k, v in reasons.items()}


# Keep these templates in the migration corpus for parity/regression evidence,
# but never advertise or execute them as runnable presets.
UNSUPPORTED_TEMPLATE_REASONS: dict[str, str] = _load_unsupported_reasons()


# Runtime hints for runnable long templates (none now: the two glyco-o-dia
# templates that carried one are unsupported, DEC-044).
TEMPLATE_RUNTIME_HINTS: dict[str, dict[str, str]] = {}


# Requirements learned from the two remaining data-boundary migrations. They
# are enforced when a named template is submitted with dataset_context.
TEMPLATE_DATA_REQUIREMENTS: dict[str, dict[str, object]] = {
    "fp-chemprot-pal": {
        "experiment": "PAL",
        "high_resolution_ms2": True,
        "ms2_analyzer": "Orbitrap",
    },
    "fp-nonspecific-hla-tmt10": {
        "labeling_prefixes": ["tmt"],
    },
}


def unsupported_reason(template_id: str) -> str | None:
    return UNSUPPORTED_TEMPLATE_REASONS.get(template_id)
