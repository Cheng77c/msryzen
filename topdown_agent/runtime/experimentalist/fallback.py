"""FallbackExecutor — per-category timeout fallback actions.

STUB for Phase P6. See design §7 + requirements §F2.7.

Action table:
- propose_knowledge_entry       → AUTO_REJECT
- swap_fasta / change_decoy /
  change_cutoff_mode            → AUTO_REJECT_AND_MARK_UNCOMPARABLE
- propose_spec_default          → AUTO_REJECT
- cancel_other_run              → AUTO_REJECT
- out_of_range_sweep            → DOWNGRADE_TO_BOUNDARY
- long_walltime_job             → DOWNGRADE_SUBSAMPLE
- context_escalated_high        → AUTO_PAUSE_RUN
- llm_self_assessed_high        → AUTO_REJECT
"""
from __future__ import annotations

from enum import Enum


class FallbackAction(Enum):
    AUTO_REJECT = "auto_reject"
    AUTO_REJECT_AND_MARK_UNCOMPARABLE = "auto_reject_and_mark_uncomparable"
    DOWNGRADE_TO_BOUNDARY = "downgrade_to_boundary"
    DOWNGRADE_SUBSAMPLE = "downgrade_subsample"
    AUTO_PAUSE_RUN = "auto_pause_run"


class FallbackExecutor:
    """STUB — full implementation in P6."""

    async def execute(self, *args, **kwargs):  # noqa: ARG002
        raise NotImplementedError("FallbackExecutor.execute — implement in P6")
