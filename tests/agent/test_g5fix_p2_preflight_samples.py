"""FIX-P2 ② (G5-2 trace review, cluster SAMPLES_REQUIRED/UNCONFIRMED, 12 tasks): the preflight an
``edit_workflow`` call returns reads the sample list the tab references.

It was computed from the tab's steps alone, without the tab's ``samples`` reference, so after
``set_samples`` had been applied (``"enabled": 4``) the same response still warned SAMPLES_REQUIRED
("没有引用样本清单") for every ``map_over: samples`` step (dp-samples-tsv r1 msg 10, b0-tpl-lfq-v2,
dp-append-samples, r0-self-td-two ...). The preflight now says what is true: nothing about a
missing list once one is referenced; SAMPLES_UNCONFIRMED while the referenced version waits for
the user; SAMPLES_REQUIRED still when no list is referenced (⑰).
"""
from __future__ import annotations

import pytest

from tests.agent.test_edit_workflow import _edit, adapter  # noqa: F401  (fixture)
from tests.agent.test_edit_workflow_map_over_samples import CHAIN, SET, _tab_with_list
from topdown_agent.runtime import sample_manifest as sm

FILES = {"HeLa.rep1": "HeLa.rep1.mzML", "HeLa.rep2": "HeLa.rep2.mzML"}


def _codes(env: dict) -> list[str]:
    pre = env["data"]["preflight"]
    return [w["code"] for w in pre.get("warnings") or []] + [e["code"] for e in pre.get("errors") or []]


@pytest.mark.asyncio
async def test_a_confirmed_list_set_in_the_batch_is_seen_by_its_own_preflight(adapter) -> None:  # noqa: F811
    tab_id, _ = await _tab_with_list(adapter, FILES, confirm=True)
    env = await _edit(adapter, [SET], tab_id)
    assert env["ok"] is True, env
    codes = _codes(env)
    assert "SAMPLES_REQUIRED" not in codes and "SAMPLES_UNCONFIRMED" not in codes, codes


@pytest.mark.asyncio
async def test_set_samples_and_map_over_in_one_batch_reads_the_list(adapter) -> None:  # noqa: F811
    tab_id, rec = await _tab_with_list(adapter, FILES, confirm=True)
    env = await _edit(adapter, [{"op": "set_samples", "manifest_id": rec["manifest_id"],
                                 "version": rec["version"]}, SET], tab_id)
    assert env["ok"] is True, env
    assert "SAMPLES_REQUIRED" not in _codes(env), _codes(env)


@pytest.mark.asyncio
async def test_an_unconfirmed_list_is_named_as_unconfirmed_not_as_missing(adapter) -> None:  # noqa: F811
    tab_id, rec = await _tab_with_list(adapter, FILES, confirm=False)
    env = await _edit(adapter, [SET], tab_id)
    assert env["ok"] is True, env
    codes = _codes(env)
    assert "SAMPLES_REQUIRED" not in codes and "SAMPLES_UNCONFIRMED" in codes, codes
    # once the user confirms, the next preflight has nothing to say about the list
    await sm.decide(adapter._jm._store, rec["manifest_id"], rec["version"], to=sm.CONFIRMED, actor="user")
    again = await _edit(adapter, [{"op": "set_params", "step_id": "rescore", "params": {}}], tab_id)
    assert "SAMPLES_UNCONFIRMED" not in _codes(again) and "SAMPLES_REQUIRED" not in _codes(again)


@pytest.mark.asyncio
async def test_without_a_referenced_list_the_preflight_still_says_it_is_missing(adapter) -> None:  # noqa: F811
    """⑰: the warning is not simply gone — the same tab's steps with no list referenced keep it."""
    from tests.agent.test_edit_workflow import TID, _tab
    tab_id, _ = await _tab_with_list(adapter, FILES, confirm=True)
    await _edit(adapter, [SET], tab_id)
    tab = await _tab(adapter, tab_id)
    report = await adapter.preview_dag_execution(tab["steps"], tab["edges"], thread_id=TID)
    assert "SAMPLES_REQUIRED" in [w["code"] for w in report["warnings"]], report["warnings"]
