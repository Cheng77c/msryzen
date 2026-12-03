"""Backward-compat re-export shim.

The v1⇄v2 draft_dag normaliser was moved down to ``topdown_agent.runtime``
so business-layer callers (agent/) can use it without a reverse import into
this frontend-facing api layer. See ``topdown_agent/runtime/dag_normaliser.py``
for the implementation and docs.

API-layer callers (api/dag.py, api/drafts.py) keep importing from here.
"""
from __future__ import annotations

from topdown_agent.runtime.dag_normaliser import (
    append_tab,
    flatten_to_v1,
    make_empty_tab,
    make_tab,
    make_v2_snapshot,
    normalise_draft_dag,
)

__all__ = [
    "append_tab",
    "flatten_to_v1",
    "make_empty_tab",
    "make_tab",
    "make_v2_snapshot",
    "normalise_draft_dag",
]
