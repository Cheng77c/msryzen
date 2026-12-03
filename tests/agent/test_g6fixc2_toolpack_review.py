"""Completion-review facts from registration and workflow records."""
from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from topdown_agent.agent import continuation, run_wake
from topdown_agent.runtime.models import InputSpec, InputType
from tests.helpers.state import make_job_store, seed_thread


PACKS = ("alpha_pack", "beta_pack", "gamma_pack")
VERSION = "1.2.3"


def _call(name, args, ident, result):
    return [AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": ident}]),
            ToolMessage(name=name, tool_call_id=ident, content=json.dumps(result))]


def _registration(name, *, ok=True, smoke=False):
    result = ({"ok": True, "kind": "toolpack_registered", "data": {
        "tool": {"name": name, "version": VERSION, "enabled": True},
        "enabled": True, "draft_path": f".msryzen/toolpacks/{name}", "draft_removed": True,
        "smoke": {"ran": smoke, "ok": True if smoke else None}}}
        if ok else {"ok": False, "error_code": "TOOLPACK_INVALID", "data": {}})
    return _call("register_toolpack", {"path": f".msryzen/toolpacks/{name}"}, f"reg-{name}", result)


def _workflow(group, status="COMPLETED", *, ok=True):
    return _call("run_workflow", {"action": "start", "wait": status == "COMPLETED"},
                 f"call-{group}", {"ok": ok, "kind": "run_result" if status == "COMPLETED" else "submission",
                                    "status": status, "data": {"job_group_id": group}})


def _node(name, group, sample, *, status="COMPLETED", version=VERSION, ident=None,
          actual_input=None, sample_file=None):
    primary = actual_input or f"/project/inputs/{sample}.raw"
    inputs = [InputSpec(path=primary, input_type=InputType.PRIMARY, name=sample),
              InputSpec(path="/project/inputs/reference.fasta", input_type=InputType.EXTERNAL, name="reference")]
    meta = {"execution": {"inputs": [i.path for i in inputs], "observation": {
        "status": "completed" if status == "COMPLETED" else status.lower(),
        "env": {"tool": name, "tool_version": version}}}}
    if sample_file is not None:
        meta["sample_file"] = sample_file
    return SimpleNamespace(node_id=ident or f"{group}-{name}-{sample}", job_group_id=group,
                           tool=name, status=status, inputs=inputs, metadata=meta)


class Store:
    def __init__(self, nodes):
        self.nodes = nodes

    async def list_toolpack_review_nodes(self, job_group_id, tools, limit):
        return [n for n in self.nodes if n.job_group_id == job_group_id and n.tool in tools][:limit]

    async def get_node(self, node_id):
        return next((n for n in self.nodes if n.node_id == node_id), None)


async def _payload(tmp_path, messages, nodes):
    facts = continuation.evidence(messages, "Register the packages and run all requested inputs.", [], str(tmp_path))
    enrich = getattr(continuation, "toolpack_review_facts", None)
    if enrich is not None:
        facts.update(await enrich(messages, Store(nodes), str(tmp_path)))
    prompt = continuation.review_prompt(facts, AIMessage(content="The requested runs are complete."), {})
    return json.loads(prompt[1].content)


def _review_that_reopened_completed_work(payload):
    """A deterministic reproduction of the missing-facts review failure."""
    registered = {p["name"]: p for p in payload.get("registered_toolpacks", [])}
    return [name for name in PACKS
            if name not in registered or registered[name]["completed_runs"] < 4
            or registered[name]["real_input_count"] < 3]


@pytest.mark.asyncio
async def test_store_query_limits_and_filters_completed_workflow_nodes(tmp_path):
    from topdown_agent.runtime.models import NodeFact

    async with await make_job_store(tmp_path) as store:
        await seed_thread(store, "thread")
        await store.ensure_lineage_root("root", "/project/inputs/s.raw", thread_id="thread")
        for idx, name in enumerate([PACKS[0], PACKS[1], PACKS[0]]):
            await store.insert_node(NodeFact(node_id=f"node-{idx}", root_id="root", parent_node_id=None,
                                             job_group_id="group", tool=name, status="COMPLETED"))
        method = getattr(store, "list_toolpack_review_nodes", None)
        assert method is not None, "the completion review has no bounded group query"
        rows = await method("group", [PACKS[0]], 2)
        assert [row.tool for row in rows] == [PACKS[0], PACKS[0]]
        assert len(await method("group", [PACKS[0]], 1)) == 1
        assert not await method("other", [PACKS[0]], 2)
