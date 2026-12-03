"""A `connect` into a step whose slot is explicitly bound only orders the two: say so."""
from __future__ import annotations

import pytest

from tests.agent.test_edit_workflow import _edit, adapter  # noqa: F401
from topdown_agent.runtime.dag_plan import connect_warnings
from topdown_agent.service.specs import TOOL_SPECS

CODE = "EDGE_SHADOWED_BY_BINDING"


def _codes(env: dict, index: int) -> list[str]:
    return [w["code"] for w in env["data"]["applied"][index].get("warnings", [])]


async def _tab(adapter, *, bind: str | None, extra: list[dict] | None = None) -> str:
    ops = [{"op": "add_step", "step_id": "convert", "tool": "msconvert"},
           {"op": "add_step", "step_id": "search", "tool": "sage"},
           {"op": "add_step", "step_id": "dbstep", "tool": "philosopher-database"}]
    if bind:
        ops.append({"op": "bind_input", "step_id": "search", "role": "spectra", "source": bind})
    env = await _edit(adapter, ops + (extra or []))
    assert env["ok"] is True, env
    return env["data"]["tab_id"]


@pytest.mark.asyncio
async def test_connect_into_a_workflow_bound_slot_warns(adapter) -> None:
    tab = await _tab(adapter, bind="workflow.raw")
    env = await _edit(adapter, [{"op": "connect", "from": "convert", "to": "search"}], tab)
    assert env["ok"] is True, env
    assert _codes(env, 0) == [CODE]
    msg = env["data"]["applied"][0]["warnings"][0]["message"]
    assert "先后顺序" in msg and "workflow.raw" in msg


@pytest.mark.asyncio
async def test_binding_to_the_upstream_step_does_not_warn(adapter) -> None:
    tab = await _tab(adapter, bind="convert")
    env = await _edit(adapter, [{"op": "connect", "from": "convert", "to": "search"}], tab)
    assert CODE not in _codes(env, 0)


@pytest.mark.asyncio
async def test_bind_after_connect_warns(adapter) -> None:
    tab = await _tab(adapter, bind=None,
                     extra=[{"op": "connect", "from": "convert", "to": "search"}])
    env = await _edit(adapter, [
        {"op": "bind_input", "step_id": "search", "role": "spectra", "source": "workflow.raw"}], tab)
    assert env["ok"] is True, env
    assert _codes(env, 0) == [CODE]
    ok = await _edit(adapter, [
        {"op": "bind_input", "step_id": "search", "role": "spectra", "source": "convert"}], tab)
    assert CODE not in _codes(ok, 0)


@pytest.mark.asyncio
async def test_unrelated_source_product_does_not_warn(adapter) -> None:
    tab = await _tab(adapter, bind="workflow.raw")
    env = await _edit(adapter, [{"op": "connect", "from": "dbstep", "to": "search"}], tab)
    assert CODE not in _codes(env, 0)


def _warns(dst: dict) -> bool:
    src = {"step_id": "a", "tool": "msconvert"}
    return any(w["code"] == CODE for w in connect_warnings(src, dst, TOOL_SPECS))


def test_slot_without_type_info_cannot_be_judged_by_extension() -> None:
    """DEC-396: an unknown slot cannot be judged from tool-wide extensions."""
    bound = {"nonexistent": {"from": "workflow.raw"}}
    assert not _warns({"step_id": "b", "tool": "sage", "inputs": bound})
    assert not _warns({"step_id": "b", "tool": "philosopher-database", "inputs": bound})


def test_undecidable_target_is_silent() -> None:
    assert not _warns({"step_id": "b", "tool": "no-such-tool",
                       "inputs": {"spectra": {"from": "workflow.raw"}}})
