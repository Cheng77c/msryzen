"""Configurable optimization metric for the LLM sweep.

The agent maximizes ``OPTIMIZE_METRIC``. Default is proteoform_pass_count
(PFM); set env OPTIMIZE_METRIC=ptm_masses_recovered to drive the agent toward
discovering as many distinct known PTM masses as possible (a diversity
objective rather than a count objective).

Read once at import — the runner process exports the env before launch, the
same way STAGES_MODE is handled.
"""
from __future__ import annotations

import os

OPTIMIZE_METRIC: str = os.environ.get("OPTIMIZE_METRIC", "proteoform_pass_count").strip()

_LABELS = {
    "proteoform_pass_count": "PFM (count of proteoforms passing 1% FDR)",
    "ptm_masses_recovered": "number of DISTINCT known PTM masses recovered "
                            "(blind unexpected-shift discovery)",
}
METRIC_LABEL: str = _LABELS.get(OPTIMIZE_METRIC, OPTIMIZE_METRIC)

__all__ = ["OPTIMIZE_METRIC", "METRIC_LABEL"]
