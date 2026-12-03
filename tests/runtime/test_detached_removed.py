"""Regression tests verifying DETACHED removal and interrupted summary support (L3-S3d)."""
from __future__ import annotations

from types import SimpleNamespace
from typing import get_args
from unittest.mock import AsyncMock

import pytest

import topdown_agent.runtime as runtime_pkg
from topdown_agent.agent import adapter as adapter_mod
from topdown_agent.agent import errors as agent_errors
from topdown_agent.agent import run_wake
from topdown_agent.agent import state as agent_state
from topdown_agent.runtime import decision, facts_batch, job_monitor, models, param_suggester, tree_builder
from topdown_agent.runtime import draft_manager as dm_mod
from topdown_agent.runtime.models import JobRef, NodeFact, NodeLineageError, NodeStatus, RecoveryReport
from topdown_agent.service import dag_status, run_summary


def test_detached_symbols_and_sets_removed() -> None:
    assert "DETACHED" not in get_args(NodeStatus)
    assert not hasattr(models, "DetachedNodeError")
    assert not hasattr(runtime_pkg, "DetachedNodeError")
    assert not hasattr(RecoveryReport(), "detached")
    assert not hasattr(agent_errors, "ParentDetachedError")
    assert "DETACHED" not in agent_state.TERMINAL_NODE_STATUSES
    assert "DETACHED" not in run_wake._ENDED_WORDS
    assert "DETACHED" not in decision.FAILED_STATES
    assert "DETACHED" not in facts_batch._DONE_FAILED
    assert "DETACHED" not in param_suggester._INELIGIBLE_STATUSES
    assert "DETACHED" not in tree_builder._UNRESOLVED_FAILURE_STATES
    assert "DETACHED" not in tree_builder._ERROR_STATES
    assert not hasattr(tree_builder, "DETACH_REASON")
    assert "DETACHED" not in dag_status.NODE_STATES
    assert "detached" not in dag_status.NODE_STATES.values()
    assert "detached" not in run_summary._STATUS
    assert run_summary.status_of("interrupted") == "interrupted"


def test_dag_status_aggregate_has_no_detached_priority() -> None:
    assert dag_status.aggregate(["detached"]) == "unknown"


@pytest.mark.asyncio
async def test_reconcile_once_without_recovery_report_detached() -> None:
    jm = SimpleNamespace(
        reconcile_orphans=AsyncMock(
            return_value=RecoveryReport(lost=["n1"], force_failed=["n2"], recovered_completed=["n3"])
        )
    )
    report = await job_monitor.reconcile_once(jm)
    assert report.lost == ["n1"]
    assert report.force_failed == ["n2"]
    assert report.recovered_completed == ["n3"]


@pytest.mark.asyncio
async def test_draft_manager_allows_failed_ancestor_without_detached_check() -> None:
    draft = NodeFact(
        node_id="draft-1", root_id="r1", parent_node_id="anc-1", job_group_id=None,
        tool="toppic", status="DRAFT",
    )
    failed_anc = NodeFact(
        node_id="anc-1", root_id="r1", parent_node_id=None, job_group_id=None,
        tool="topfd", status="FAILED",
    )
    legacy_anc = SimpleNamespace(
        node_id="anc-legacy", root_id="r1", parent_node_id=None, job_group_id=None,
        tool="topfd", status="DETACHED",
    )
    store = SimpleNamespace(
        get_node=AsyncMock(return_value=draft),
        list_ancestors=AsyncMock(side_effect=[[failed_anc], [legacy_anc], [failed_anc]]),
    )
    ref = JobRef(job_id="draft-1", node_id="draft-1", root_id="r1", output_dir="/tmp/out", log_path=None, mode="job")
    jm = SimpleNamespace(submit_from_draft=AsyncMock(return_value=ref))
    mgr = dm_mod.DraftManager(store, jm)

    assert await mgr.run_draft("draft-1") == ref
    # Neither run_draft nor _collect_draft_chain treats DETACHED specially anymore.
    assert await mgr._collect_draft_chain("draft-1") == ["draft-1"]

    draft_anc = NodeFact(
        node_id="anc-draft", root_id="r1", parent_node_id=None, job_group_id=None,
        tool="topfd", status="DRAFT",
    )
    store.list_ancestors = AsyncMock(return_value=[draft_anc])
    with pytest.raises(NodeLineageError, match="DRAFT"):
        await mgr.run_draft("draft-1")


@pytest.mark.asyncio
async def test_adapter_restart_interruption_lines_ignores_detached_without_lost() -> None:
    lost_node = NodeFact(
        node_id="lost-1111", root_id="r1", parent_node_id=None, job_group_id="g1",
        tool="msconvert", status="FAILED", submitted_at="2026-05-01T00:00:00Z", error_code="LOST",
    )
    legacy_node = SimpleNamespace(
        node_id="dead-2222", root_id="r1", parent_node_id=None, job_group_id="g1",
        tool="topfd", status="DETACHED", submitted_at="2026-05-01T00:01:00Z",
        error_code=None, metadata={},
    )
    store = SimpleNamespace(
        list_root_generations_by_thread=AsyncMock(return_value=[("r1", 1, 1)]),
        list_roots_by_thread=AsyncMock(return_value=["r1"]),
        list_nodes_by_root=AsyncMock(return_value=[lost_node, legacy_node]),
    )
    dummy = SimpleNamespace(
        _jm=SimpleNamespace(_store=store),
        _interruption_cache={},
        _failure_node_cache={},
    )

    lines = await adapter_mod.AgentAdapter._restart_interruption_lines(dummy, "t1", set())
    assert len(lines) == 1
    assert "lost-111" in lines[0][0]
    assert lines[0][1] == ["lost-1111"]

    failures = await adapter_mod.AgentAdapter._unresolved_node_failure_lines(dummy, "t1")
    assert all("detach_reason" not in line for line in failures)
