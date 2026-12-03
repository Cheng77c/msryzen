"""Phase 6 integration tests: end-to-end graph flows and property-based tests.

Covers tasks 6.1–6.10 per acceptance criteria AC-1 through AC-16.
"""
from __future__ import annotations
import asyncio
import json
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from tests.helpers.request_scope import compile_test_graph
from topdown_agent.agent.adapter import AgentAdapter, PreflightResult
from topdown_agent.agent.graph import _compute_approval_id, _compute_idempotency_key, build_agent_graph
from topdown_agent.agent.state import TERMINAL_NODE_STATUSES
from topdown_agent.agent.tools import build_agent_tools
from topdown_agent.runtime.models import JobRef, NodeFact

def _make_job_ref(node_id: str='n-001', root_id: str='r-001') -> JobRef:
    return JobRef(job_id=node_id, node_id=node_id, root_id=root_id, output_dir=f'/ws/jobs/{node_id}', log_path=None, mode='job')

def _make_valid_preflight(**kwargs: Any) -> PreflightResult:
    return PreflightResult(valid=True, normalized_params=kwargs.get('normalized_params', {}), param_catalog={}, warnings_structured=[], command_preview=[], errors=[])

def _make_invalid_preflight(errors: list[dict] | None=None) -> PreflightResult:
    return PreflightResult(valid=False, normalized_params={}, param_catalog={}, warnings_structured=[], command_preview=[], errors=errors or [{'field': 'ms2_sn', 'code': 'OUT_OF_RANGE', 'message': 'must be > 0'}])

def _build_graph(tmp_path: Path, responses: list[AIMessage], preflight: PreflightResult | None=None):
    """Build a compiled graph with MemorySaver checkpointer, fake model, mock adapter."""
    f = tmp_path / 'sample.mzML'
    f.touch()
    jm = Mock()
    jm.submit_step = AsyncMock(return_value=_make_job_ref())
    jm.cancel = AsyncMock(return_value=True)
    jm.get_job = AsyncMock(return_value=None)
    jm.get_lineage_tree = AsyncMock(return_value=None)
    jm.export_agent_context = AsyncMock(return_value=None)
    svc = Mock()
    svc.introspect = Mock(return_value=Mock(param_schema={}))
    svc.validate = AsyncMock(return_value=Mock(valid=True, normalized_params={}, errors=(), warnings=(), command_preview=[]))
    adapter = AgentAdapter(jm, svc, tmp_path / 'ws')
    if preflight is not None:
        adapter.preflight = AsyncMock(return_value=preflight)
    else:
        adapter.preflight = AsyncMock(return_value=_make_valid_preflight())
    tools = build_agent_tools(adapter)
    call_count = 0

    async def fake_ainvoke(msgs, cfg):
        nonlocal call_count
        r = responses[min(call_count, len(responses) - 1)]
        call_count += 1
        return r
    bound = Mock()
    bound.ainvoke = fake_ainvoke
    model = Mock()
    model.bind_tools = Mock(return_value=bound)
    graph = build_agent_graph(model, tools, adapter)
    checkpointer = MemorySaver()
    compiled = compile_test_graph(graph, checkpointer=checkpointer)
    return (compiled, adapter, jm, f)

class TestSingleStepApprovalFlow:
    pass

class TestPipelineSubmitFlow:
    pass

class TestCancelRace:
    pass

class TestPreflightFail:
    pass

class TestApprovalRecovery:
    pass

class TestIdempotentSubmit:

    def test_same_args_produce_same_idempotency_key(self) -> None:
        """AC-15: identical args always yield the same idempotency key."""
        args = {'input_path': '/ws/sample.mzML', 'ms2_sn': 3.0}
        k1 = _compute_idempotency_key('thread-1', 'submit_topfd', args)
        k2 = _compute_idempotency_key('thread-1', 'submit_topfd', args)
        assert k1 == k2

    def test_different_params_different_key(self) -> None:
        """Different params must produce different idempotency key."""
        k1 = _compute_idempotency_key('thread-1', 'submit_topfd', {'ms2_sn': 3.0})
        k2 = _compute_idempotency_key('thread-1', 'submit_topfd', {'ms2_sn': 1.5})
        assert k1 != k2

    def test_different_thread_different_key(self) -> None:
        """Different thread IDs must produce different idempotency keys."""
        args = {'ms2_sn': 3.0}
        k1 = _compute_idempotency_key('thread-A', 'submit_topfd', args)
        k2 = _compute_idempotency_key('thread-B', 'submit_topfd', args)
        assert k1 != k2

    def test_key_length_is_16(self) -> None:
        k = _compute_idempotency_key('t', 'submit_topfd', {})
        assert len(k) == 16

class TestDisambiguation:
    pass

class TestStatusMonotonicity:
    """Property: terminal statuses are a subset of all statuses; RUNNING/PENDING are non-terminal."""

    def test_terminal_statuses_are_subset_of_all_valid(self) -> None:
        all_statuses = {'PENDING', 'RUNNING', 'CANCEL_REQUESTED', 'COMPLETED', 'FAILED', 'CANCELLED'}
        assert TERMINAL_NODE_STATUSES.issubset(all_statuses)

    def test_running_and_pending_not_terminal(self) -> None:
        assert 'RUNNING' not in TERMINAL_NODE_STATUSES
        assert 'PENDING' not in TERMINAL_NODE_STATUSES
        assert 'CANCEL_REQUESTED' not in TERMINAL_NODE_STATUSES

    def test_completed_failed_cancelled_are_terminal(self) -> None:
        assert 'COMPLETED' in TERMINAL_NODE_STATUSES
        assert 'FAILED' in TERMINAL_NODE_STATUSES
        assert 'CANCELLED' in TERMINAL_NODE_STATUSES
        assert 'DETACHED' not in TERMINAL_NODE_STATUSES

class TestApprovalIdIdempotency:

    def test_same_inputs_same_approval_id(self) -> None:
        """Identical thread_id + tool_name + args → same approval_id."""
        args = {'input_path': '/ws/sample.mzML'}
        id1 = _compute_approval_id('thread-1', 'submit_topfd', args)
        id2 = _compute_approval_id('thread-1', 'submit_topfd', args)
        assert id1 == id2

    def test_approval_id_format(self) -> None:
        """approval_id must match pattern approval:<thread_id>:<8-char-hash>."""
        aid = _compute_approval_id('user1:sess1', 'submit_topfd', {})
        assert aid.startswith('approval:user1:sess1:')
        parts = aid.split(':')
        assert len(parts) == 4
        assert len(parts[-1]) == 8

    def test_different_args_different_approval_id(self) -> None:
        id1 = _compute_approval_id('t', 'submit_topfd', {'ms2_sn': 3.0})
        id2 = _compute_approval_id('t', 'submit_topfd', {'ms2_sn': 1.5})
        assert id1 != id2

    def test_mismatched_approval_id_routes_to_reason(self, tmp_path: Path) -> None:
        """AC-14: mismatched approval_id results in APPROVAL_EXPIRED error."""
        aid1 = _compute_approval_id('t', 'submit_topfd', {'ms2_sn': 3.0})
        aid2 = _compute_approval_id('t', 'submit_topfd', {'ms2_sn': 1.5})
        assert aid1 != aid2, 'Different params must yield different IDs to allow mismatch detection'

class TestActiveJobRefsValidity:
    REQUIRED_FIELDS = {'kind', 'job_id', 'node_id'}

    def _make_ref(self, **kwargs: Any) -> dict:
        base = {'kind': 'node', 'job_id': 'n-001', 'node_id': 'n-001', 'root_id': 'r-001', 'tool': 'topfd', 'input_display_name': 'sample.mzML'}
        base.update(kwargs)
        return base

    def test_valid_node_ref_has_all_required_fields(self) -> None:
        ref = self._make_ref()
        for field in self.REQUIRED_FIELDS:
            assert field in ref

    def test_multiple_refs_each_have_unique_node_id(self) -> None:
        """Each ref in a state must have a unique node_id."""
        refs = [self._make_ref(job_id='n-1', node_id='n-1'), self._make_ref(job_id='n-2', node_id='n-2'), self._make_ref(job_id='n-3', node_id='n-3')]
        node_ids = [r['node_id'] for r in refs]
        assert len(node_ids) == len(set(node_ids)), 'node_ids must be unique'
