"""P2-M2 fix round 2, item 3: an edited pinned run carries a structured reuse_drift."""
from __future__ import annotations

import pytest

from tests.agent.test_scope_reuse_compare import (  # noqa: F401  (fixtures)
    EDGES, TAB, TID, adapter, canvas, seed, store,
)


@pytest.mark.asyncio
async def test_a_pinned_run_with_an_edited_parameter_has_reuse_drift(adapter, store):
    await seed(store, b_params={"mz_error": 0.02})
    steps = canvas(b={"mz_error": 0.01})
    steps[1]["pinned_run"] = {"node_id": "nodeB", "output_files": []}
    report = await adapter.preview_dag_execution(
        steps, EDGES, thread_id=TID, tab_id=TAB, target_step_id="C", scope="forward")
    drift = report["reuse_drift"]
    assert [(d["step_id"], d["code"], d["param"]) for d in drift] == [("B", "params_changed", "mz_error")]
    # the words are said once
    assert len([w for w in report["warnings"] if "mz_error" in w["message"]]) == 1


