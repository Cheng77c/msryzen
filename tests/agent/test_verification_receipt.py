"""Tests for surfacing structured verification status in model-visible receipts and wakes."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from topdown_agent.agent import run_wake, wake
from topdown_agent.agent.tools.run_workflow import build_run_workflow_tools
from topdown_agent.runtime.models import NodeFact


class _FakeStore:
    def __init__(self, nodes: list[NodeFact], *, extras: dict[str, NodeFact] | None = None) -> None:
        self._nodes = nodes
        self._by_id = {n.node_id: n for n in nodes}
        if extras:
            self._by_id.update(extras)

    async def get_graph_doc(self, _thread_id: str) -> dict:
        return {
            "active_tab_id": "tab-1",
            "tabs": [{"tab_id": "tab-1", "panel": "bottom-up", "steps": [{"step_id": "s1", "tool": "demo"}]}],
        }

    async def get_run(self, **_kwargs) -> dict | None:
        return None

    async def get_decisions(self, _run_id: str) -> list:
        return []

    async def list_nodes_by_job_group(self, _job_group_id: str) -> list[NodeFact]:
        return list(self._nodes)

    async def get_node(self, node_id: str) -> NodeFact | None:
        return self._by_id.get(node_id)

    async def has_completed_run(self, **_kwargs) -> bool:
        return True

    async def latest_run_for_tab(self, **_kwargs) -> None:
        return None


def _node(
    node_id: str,
    step_id: str,
    *,
    verification: dict | None = None,
    reused_from: str | None = None,
    output_dir: str | None = "/tmp/out",
) -> NodeFact:
    meta: dict[str, object] = {"workflow_step_id": step_id}
    if verification is not None:
        meta["execution"] = {"verification": verification}
    if reused_from is not None:
        meta["reused_from"] = reused_from
        output_dir = None
    return NodeFact(
        node_id=node_id,
        root_id="root-1",
        parent_node_id=None,
        job_group_id="grp-1",
        tool="demo-tool",
        status="COMPLETED",
        output_dir=output_dir,
        output_files=["/tmp/out/a.mzML"],
        metadata=meta,
    )


def _make_adapter(store: _FakeStore, nodes: list[NodeFact]) -> SimpleNamespace:
    async def _submit_oneshot(**_kwargs):
        async def _done():
            return SimpleNamespace(
                job_group_id="grp-1",
                status="COMPLETED",
                output_dir="/tmp/out",
                failed_at=None,
                steps=[
                    SimpleNamespace(
                        step_id=n.metadata.get("workflow_step_id"),
                        tool=n.tool,
                        node_id=n.node_id,
                        status=n.status,
                        error=None,
                        output_files=n.output_files,
                    )
                    for n in nodes
                ],
            )

        return (
            {"job_group_id": "grp-1", "node_id": nodes[0].node_id, "output_dir": "/tmp/out"},
            asyncio.create_task(_done()),
        )

    return SimpleNamespace(
        _jm=SimpleNamespace(_store=store, _workspace_root=None),
        window_hint=lambda _tid: None,
        preview_scoped_run=AsyncMock(return_value={"run": [{"step_id": "s1"}], "reused": {}}),
        submit_dag_oneshot=_submit_oneshot,
        query_job_group=AsyncMock(return_value=nodes),
        get_workspace_for_thread=AsyncMock(return_value=None),
    )


@pytest.mark.asyncio
async def test_run_workflow_receipt_includes_structured_verification() -> None:
    node = _node(
        "n1",
        "s1",
        verification={"status": "format_valid", "reasons": []},
    )
    store = _FakeStore([node])
    adapter = _make_adapter(store, [node])
    tool = next(t for t in build_run_workflow_tools(adapter) if t.name == "run_workflow")  # type: ignore[arg-type] — fake adapter for unit test

    raw = await tool.ainvoke(
        {"action": "start", "tab_id": "tab-1", "wait": True},
        {"configurable": {"thread_id": "t-1"}},
    )
    env = json.loads(raw)

    assert env["ok"] is True
    assert env["status"] == "COMPLETED"
    assert env["data"]["verification"] == {
        "status": "format_valid",
        "reasons": [],
    }


@pytest.mark.asyncio
async def test_run_workflow_receipt_aggregates_worst_verification_and_resolves_alias() -> None:
    origin = _node(
        "n-origin",
        "s1",
        verification={"status": "format_valid", "reasons": []},
    )
    alias = _node("n-alias", "s1", reused_from="n-origin")
    bad_step = _node(
        "n-bad",
        "s2",
        verification={
            "status": "unverified",
            "reasons": [
                {
                    "code": "format_invalid",
                    "file": "broken.mzML",
                    "message": "missing closing </mzML> tag",
                },
            ],
        },
    )
    store = _FakeStore([alias, bad_step], extras={"n-origin": origin})
    adapter = _make_adapter(store, [alias, bad_step])
    tool = next(t for t in build_run_workflow_tools(adapter) if t.name == "run_workflow")  # type: ignore[arg-type] — fake adapter for unit test

    raw = await tool.ainvoke(
        {"action": "start", "tab_id": "tab-1", "wait": True},
        {"configurable": {"thread_id": "t-1"}},
    )
    env = json.loads(raw)

    assert env["data"]["verification"]["status"] == "unverified"
    assert any(
        r["code"] == "format_invalid" and r.get("file") == "broken.mzML"
        for r in env["data"]["verification"]["reasons"]
    )


@pytest.mark.asyncio
async def test_run_workflow_receipt_marks_missing_completed_step_record_as_not_checked() -> None:
    verified = _node(
        "n-ok",
        "s1",
        verification={"status": "format_valid", "reasons": []},
    )
    missing_record = _node("n-unchecked", "s2", verification=None)
    store = _FakeStore([verified, missing_record])
    adapter = _make_adapter(store, [verified, missing_record])
    tool = next(t for t in build_run_workflow_tools(adapter) if t.name == "run_workflow")  # type: ignore[arg-type] — fake adapter for unit test

    raw = await tool.ainvoke(
        {"action": "start", "tab_id": "tab-1", "wait": True},
        {"configurable": {"thread_id": "t-1"}},
    )
    env = json.loads(raw)

    assert env["data"]["verification"]["status"] == "unverified"
    assert any(
        r["code"] == "not_checked" and r.get("step") == "s2"
        for r in env["data"]["verification"]["reasons"]
    )


@pytest.mark.asyncio
async def test_run_workflow_receipt_omits_verification_for_legacy_nodes_without_record() -> None:
    node = _node("n-legacy", "s1", verification=None)
    store = _FakeStore([node])
    adapter = _make_adapter(store, [node])
    tool = next(t for t in build_run_workflow_tools(adapter) if t.name == "run_workflow")  # type: ignore[arg-type] — fake adapter for unit test

    raw = await tool.ainvoke(
        {"action": "start", "tab_id": "tab-1", "wait": True},
        {"configurable": {"thread_id": "t-1"}},
    )
    env = json.loads(raw)

    assert "verification" not in env["data"]


@pytest.mark.asyncio
async def test_wake_envelope_and_fact_rendering_preserve_verification(tmp_path: Path) -> None:
    node = _node(
        "n1",
        "s1",
        verification={
            "status": "unverified",
            "reasons": [
                {
                    "code": "unchecked_type",
                    "file": "out.pbf",
                    "message": "no format checker registered",
                },
            ],
        },
        output_dir=str(tmp_path),
    )
    store = _FakeStore([node])

    env = await run_wake._envelope_from_store(lambda: store, {"job_id": "grp-1", "submitted": "Run"})
    assert env["data"]["verification"] == {
        "status": "unverified",
        "reasons": [
            {
                "code": "unchecked_type",
                "file": "out.pbf",
                "message": "no format checker registered",
            },
        ],
    }

    enriched = await run_wake._enrich_workflow_facts(
        {"job_id": "grp-1", "job_group_id": "grp-1", "job_kind": "workflow", "thread_id": "t-1"},
        lambda: store,
        {"state": "COMPLETED", "job_group_id": "grp-1"},
    )
    assert enriched["verification"] == env["data"]["verification"]

    plan = wake.WakePlan(deliver="run", mode="continue", objective=False)
    rendered = wake.render_wake_message(
        plan,
        {
            "event": "final",
            "job_id": "grp-1",
            "job_kind": "workflow",
            "status": "COMPLETED",
            "verification": enriched["verification"],
        },
        lang="en",
        objective=None,
    )
    assert "unverified" in rendered["content"]
    assert "no format checker registered" in rendered["content"]
