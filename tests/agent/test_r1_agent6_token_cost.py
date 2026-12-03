"""R1-AGENT6: what the agent reads is paid for again on every later model call.

G2-RERUN, ``b0-fail-wrongfasta-v2`` #2: 29 model calls, 1,311,922 tokens (#1: 18 calls, 719,749;
#3: 22 calls, 824,711). Every call carries ~26K tokens of system prompt and tool schemas, so the
bill is the number of calls first and the length of what stays in the context second. Three things
the agent reads made it pay more than it had to, each pinned here:

* ``edit_workflow`` echoed every parameter of the step at its default (5-7K characters, three or
  four times a run, kept in the context to the end).
* ``show_result`` told the agent to call ``describe`` before first use and to call ``catalog`` for a
  list the description already carries (2 calls, 8K tokens kept).
* ``update_plan`` told the agent to call it after every step (4 calls in #2, none in #1 and #3).
"""
from __future__ import annotations

import json

import pytest

from tests.agent.test_edit_workflow import _edit, adapter  # noqa: F401  (adapter is a fixture)
from topdown_agent.agent.tools.plan import build_plan_tools
from topdown_agent.agent.tools.ui_blocks import build_ui_block_tools


def _description(builder, name: str) -> str:
    return next(t for t in builder(None) if t.name == name).description


# ── edit_workflow: the view of a step ───────────────────────────────────────────

_FILE_SIZE_BOUND = 2500


@pytest.mark.asyncio
async def test_an_edit_returns_only_the_parameters_that_are_not_at_their_default(adapter) -> None:  # noqa: F811
    env = await _edit(adapter, [
        {"op": "add_step", "step_id": "closed_search", "tool": "msfragger-closed",
         "params": {"database_path": "/x/proteins.fasta"}},
    ])
    assert env["ok"] is True, env
    view = env["data"]["effective_view"]["closed_search"]
    assert view["database_path"] == {"by": "agent", "value": "/x/proteins.fasta"}
    assert all(v["by"] != "default" for v in view.values()), view
    assert env["data"]["defaults_omitted"]["closed_search"] > 50
    assert len(json.dumps(env, ensure_ascii=False)) < _FILE_SIZE_BOUND * 2, len(json.dumps(env))
    assert len(json.dumps(env["data"]["effective_view"], ensure_ascii=False)) < _FILE_SIZE_BOUND


@pytest.mark.asyncio
async def test_an_empty_set_params_still_reads_every_parameter(adapter) -> None:  # noqa: F811
    await _edit(adapter, [{"op": "add_step", "step_id": "s", "tool": "msfragger-closed"}])
    env = await _edit(adapter, [{"op": "set_params", "step_id": "s", "params": {}}])
    view = env["data"]["effective_view"]["s"]
    assert view["digest_min_length"]["by"] == "default" and len(view) > 50
    assert "defaults_omitted" not in env["data"]


# ── show_result, update_plan ────────────────────────────────────────────────────

def test_show_result_does_not_send_the_agent_to_catalog_and_describe_first() -> None:
    text = _description(build_ui_block_tools, "show_result")
    assert "before your first use" not in text and "instead of guessing the shape" not in text
    # the list is in the description already, and a rejected show comes back with the schema
    assert "The components:" in text and "catalog" not in text
    assert "only after" in text


def test_update_plan_does_not_ask_for_a_call_after_every_step() -> None:
    text = _description(build_plan_tools, "update_plan")
    assert "每完成一步就再调一次" not in text
    assert "同一条回复" in text and "收尾" in text
