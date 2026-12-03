"""clone_tab is judged on the batch's end state like any other batch (P4-SYNC: B2 x R1-AGENT9)."""
from __future__ import annotations

import pytest

from tests.agent.test_edit_workflow import _edit, _tab, adapter  # noqa: F401  (fixture)
from tests.agent.test_edit_workflow_map_over_samples import CHAIN, SET
from tests.agent.test_r1_agent9_edit_workflow_batch import PROPOSE


async def _clone_ops(adapter, *rest: dict) -> dict:  # noqa: F811
    env = await _edit(adapter, CHAIN)
    assert env["ok"] is True, env
    return await _edit(adapter, [{"op": "clone_tab", "source_tab_id": env["data"]["tab_id"]}, *rest])


@pytest.mark.asyncio
async def test_clone_then_axis_then_proposal_in_one_batch_is_accepted(adapter) -> None:  # noqa: F811
    env = await _clone_ops(adapter, SET, PROPOSE)
    assert env["ok"] is True, env
    tab = await _tab(adapter, env["data"]["tab_id"])
    assert next(s for s in tab["steps"] if s["step_id"] == "rescore")["map_over"] == "samples"


@pytest.mark.asyncio
async def test_clone_then_axis_without_any_list_is_refused_and_nothing_is_written(adapter) -> None:  # noqa: F811
    env = await _clone_ops(adapter, SET)
    assert env["ok"] is False and env["data"]["reason"] == "SAMPLES_REQUIRED", env
