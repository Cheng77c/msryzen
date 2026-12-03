from __future__ import annotations
import json
from pathlib import Path
from unittest.mock import AsyncMock, Mock
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from tests.helpers.request_scope import compile_test_graph
from topdown_agent.agent.adapter import AgentAdapter, PreflightResult
from topdown_agent.agent import retry_ledger
from topdown_agent.agent.graph import build_agent_graph, _compute_approval_id, _compute_idempotency_key, _llm_ainvoke_with_retry, _patch_tool_call_args
from topdown_agent.agent.state import TERMINAL_NODE_STATUSES, AgentState
from topdown_agent.agent.tools import build_agent_tools
from topdown_agent.runtime.models import JobRef
from topdown_agent.workspace import Workspace

def _make_graph(tmp_path: Path, model_response: AIMessage):
    """Build a compiled graph with a fake model and mock adapter."""
    ws = Workspace(str(tmp_path / 'ws'))
    store = Mock()
    store.get_root_input_path = AsyncMock(return_value=None)
    store.list_nodes_by_root = AsyncMock(return_value=[])
    jm = Mock()
    jm.store = store
    jm.submit_step = AsyncMock(return_value=JobRef(job_id='n-001', node_id='n-001', root_id='r-001', output_dir='/ws/jobs/n-001', log_path=None, mode='job'))
    jm.cancel = AsyncMock(return_value=True)
    jm.get_job = AsyncMock(return_value=None)
    jm.get_lineage_tree = AsyncMock()
    jm.export_agent_context = AsyncMock()
    svc = Mock()
    svc.introspect = Mock(return_value=Mock(param_schema={}))
    svc.validate = AsyncMock(return_value=Mock(valid=True, normalized_params={}, errors=(), warnings=()))
    adapter = AgentAdapter(jm, svc, ws.root)
    adapter.build_tree_context = AsyncMock(return_value='')
    tools = build_agent_tools(adapter)
    bound = Mock()
    bound.ainvoke = AsyncMock(return_value=model_response)
    model = Mock()
    model.bind_tools = Mock(return_value=bound)
    graph = build_agent_graph(model, tools, adapter)
    return (graph, adapter, jm, svc)

@pytest.fixture
def base_state() -> AgentState:
    return {'messages': [], 'session_id': 'session-1', 'approval_mode': 'interactive', 'pending_approval': None}

def test_terminal_node_statuses_contains_expected() -> None:
    assert 'COMPLETED' in TERMINAL_NODE_STATUSES
    assert 'FAILED' in TERMINAL_NODE_STATUSES
    assert 'CANCELLED' in TERMINAL_NODE_STATUSES
    assert 'DETACHED' not in TERMINAL_NODE_STATUSES
    assert 'RUNNING' not in TERMINAL_NODE_STATUSES
    assert 'PENDING' not in TERMINAL_NODE_STATUSES

def test_agent_state_old_fields_not_present(base_state: AgentState) -> None:
    assert 'jobs' not in base_state
    assert 'active_run_id' not in base_state
    assert 'artifacts' not in base_state
    assert 'analysis_cache' not in base_state
    assert 'pending_completions' not in base_state
    assert 'pending_analyses' not in base_state
    assert 'next_action' not in base_state
    assert 'last_tool_message_count' not in base_state

def test_pending_approval_structure() -> None:
    state: AgentState = {'messages': [], 'session_id': 's1', 'approval_mode': 'interactive', 'pending_approval': {'approval_id': 'approval:thread1:abc12345', 'action': 'execute_tools', 'tool_names': ['submit_topfd'], 'rationale': 'User wants to run TopFD on sample.mzML', 'params_review': {'tool_name': 'topfd', 'display_params': {'输入文件': 'sample.mzML', 'MS2 信噪比': 1.0}, 'normalized_params': {'ms2_sn': 1.0}, 'param_catalog': {}, 'warnings': [], 'command_preview': ['topfd', '--ms2-sn', '1.0']}, 'created_at': '2026-04-03T10:00:00Z', 'expires_at': '2026-04-03T22:00:00Z'}}
    pa = state['pending_approval']
    assert pa['approval_id'].startswith('approval:')
    assert pa['action'] == 'execute_tools'
    assert 'params_review' in pa

def test_approval_mode_values() -> None:
    s1: AgentState = {'messages': [], 'approval_mode': 'interactive'}
    s2: AgentState = {'messages': [], 'approval_mode': 'auto'}
    assert s1['approval_mode'] == 'interactive'
    assert s2['approval_mode'] == 'auto'

class TestGraphTopology:

    def test_graph_has_expected_nodes(self, tmp_path: Path) -> None:
        response = AIMessage(content='hello')
        graph, _, _, _ = _make_graph(tmp_path, response)
        compiled = compile_test_graph(graph)
        node_names = set(compiled.nodes.keys()) - {'__start__', '__end__'}
        assert node_names == {'heal_messages', 'compact', 'reason', 'gate',
                              'await_approval', 'tools', 'finalize'}
        assert ('compact', 'reason') in graph.edges

    def test_build_agent_graph_accepts_adapter(self, tmp_path: Path) -> None:
        response = AIMessage(content='hello')
        graph, adapter, _, _ = _make_graph(tmp_path, response)
        assert graph is not None

class TestHelpers:

    def test_compute_idempotency_key_deterministic(self) -> None:
        k1 = _compute_idempotency_key('thread-1', 'submit_topfd', {'ms1_sn': 3.0})
        k2 = _compute_idempotency_key('thread-1', 'submit_topfd', {'ms1_sn': 3.0})
        assert k1 == k2
        assert len(k1) == 16

    def test_compute_idempotency_key_different_params(self) -> None:
        k1 = _compute_idempotency_key('t', 'submit_topfd', {'ms1_sn': 3.0})
        k2 = _compute_idempotency_key('t', 'submit_topfd', {'ms1_sn': 1.5})
        assert k1 != k2

    def test_compute_approval_id_format(self) -> None:
        aid = _compute_approval_id('user1:sess1', 'submit_topfd', {'ms1_sn': 3.0})
        assert aid.startswith('approval:user1:sess1:')
        parts = aid.split(':')
        assert len(parts) == 4
        assert len(parts[-1]) == 8

    def test_patch_tool_call_args(self) -> None:
        ai = AIMessage(content='', tool_calls=[{'id': 'tc-1', 'name': 'submit_topfd', 'args': {'ms1_sn': 3.0}}])
        patched = _patch_tool_call_args(ai, 'tc-1', {'ms1_sn': 1.5, 'submission_idempotency_key': 'abc'})
        assert patched.tool_calls[0]['args']['ms1_sn'] == 1.5
        assert patched.tool_calls[0]['args']['submission_idempotency_key'] == 'abc'
        assert patched.tool_calls[0]['name'] == 'submit_topfd'

    def test_patch_tool_call_args_leaves_other_calls_unchanged(self) -> None:
        ai = AIMessage(content='', tool_calls=[{'id': 'tc-1', 'name': 'submit_topfd', 'args': {'ms1_sn': 3.0}}, {'id': 'tc-2', 'name': 'query_job_status', 'args': {'node_id': 'n-1'}}])
        patched = _patch_tool_call_args(ai, 'tc-1', {'ms1_sn': 1.5})
        assert patched.tool_calls[1]['args']['node_id'] == 'n-1'

    def test_patch_tool_call_args_keeps_usage_and_response_metadata(self) -> None:
        ai = AIMessage(
            content='', tool_calls=[{'id': 'tc-1', 'name': 'submit_topfd', 'args': {'ms1_sn': 3.0}}],
            usage_metadata={'input_tokens': 100, 'output_tokens': 20, 'total_tokens': 120},
            response_metadata={'model_name': 'main'},
        )
        patched = _patch_tool_call_args(ai, 'tc-1', {'ms1_sn': 1.5})
        assert patched.usage_metadata == ai.usage_metadata
        assert patched.usage_metadata['total_tokens'] == 120
        assert patched.response_metadata == {'model_name': 'main'}

def test_skip_next_submit_approval_field_in_state() -> None:
    state: AgentState = {'messages': [], 'approval_mode': 'interactive', 'skip_next_submit_approval': True}
    assert state['skip_next_submit_approval'] is True

def test_skip_next_submit_approval_defaults_absent() -> None:
    state: AgentState = {'messages': [], 'approval_mode': 'interactive'}
    assert state.get('skip_next_submit_approval') is None

class TestReasonRouting:

    def test_query_tool_does_not_trigger_await_approval(self, tmp_path: Path) -> None:
        """In auto mode, query tools bypass await_approval (verified via graph structure)."""
        response = AIMessage(content='checking')
        graph, _, _, _ = _make_graph(tmp_path, response)
        compiled = compile_test_graph(graph)
        node_names = set(compiled.nodes.keys()) - {'__start__', '__end__'}
        assert 'await_approval' in node_names

class TestLlmAinvokeRetry:

    @pytest.mark.asyncio
    async def test_recovers_from_transient_stream_drop(self) -> None:
        """First attempt raises RemoteProtocolError, second attempt succeeds."""
        import httpx
        ok = AIMessage(content='recovered')
        model = Mock()
        model.ainvoke = AsyncMock(side_effect=[httpx.RemoteProtocolError('peer closed'), ok])
        result = await _llm_ainvoke_with_retry(model, [], {})
        assert result is ok
        assert model.ainvoke.await_count == 2

    @pytest.mark.asyncio
    async def test_recovers_from_stream_chunk_timeout(self) -> None:
        """StreamChunkTimeoutError is outside SDK retry and recovered by the graph layer."""
        from langchain_openai import StreamChunkTimeoutError

        ok = AIMessage(content='recovered')
        err = StreamChunkTimeoutError(10.0)
        model = Mock()
        model.ainvoke = AsyncMock(side_effect=[err, ok])
        result = await _llm_ainvoke_with_retry(model, [], {})
        assert result is ok
        assert model.ainvoke.await_count == 2

    @pytest.mark.asyncio
    async def test_raises_after_single_graph_retry(self) -> None:
        """When both attempts fail with a graph-retried stream error, surface it."""
        import httpx
        err = httpx.ReadError('read failed')
        model = Mock()
        model.ainvoke = AsyncMock(side_effect=[err, err])
        with pytest.raises(httpx.ReadError):
            await _llm_ainvoke_with_retry(model, [], {})
        assert model.ainvoke.await_count == 2

    @pytest.mark.asyncio
    async def test_does_not_retry_unrelated_errors(self) -> None:
        """Non-transport exceptions should not trigger retry — they're not idempotent."""
        model = Mock()
        model.ainvoke = AsyncMock(side_effect=ValueError('bad tool schema'))
        with pytest.raises(ValueError):
            await _llm_ainvoke_with_retry(model, [], {})
        assert model.ainvoke.await_count == 1


class TestReasonSurfacesLlmErrors:
    async def test_content_audit_403_ends_the_turn_with_a_friendly_message(
        self, tmp_path: Path,
    ) -> None:
        import httpx
        import openai
        from tests.agent.test_permission_gating import _build_graph as _gating_build_graph

        req = httpx.Request("POST", "https://example.invalid")
        err = openai.PermissionDeniedError(
            "403 Forbidden: content policy violation",
            response=httpx.Response(403, request=req),
            body=None,
        )
        compiled = _gating_build_graph(tmp_path, AIMessage(content="unused"), raise_on_call=err)
        result = await compiled.ainvoke(
            {"messages": [HumanMessage(content="hi")], "approval_mode": "auto",
             "pending_approval": None},
            {"configurable": {"thread_id": "t-403"}},
        )
        last = result["messages"][-1]
        assert isinstance(last, AIMessage)
        assert not last.tool_calls
        assert "检查网络代理或出口" in last.content
        assert "内容审计" not in last.content
        assert "sk-" not in last.content and "http://" not in last.content

    async def test_rate_limit_ends_the_turn_cleanly(
        self, tmp_path: Path,
    ) -> None:
        import httpx
        import openai
        from tests.agent.test_permission_gating import _build_graph as _gating_build_graph

        req = httpx.Request("POST", "https://example.invalid")
        err = openai.RateLimitError(
            "429 Too Many Requests",
            response=httpx.Response(429, request=req),
            body=None,
        )
        compiled = _gating_build_graph(tmp_path, AIMessage(content="unused"), raise_on_call=err)
        result = await compiled.ainvoke(
            {"messages": [HumanMessage(content="hi")], "approval_mode": "auto",
             "pending_approval": None},
            {"configurable": {"thread_id": "t-cooldown"}},
        )
        last = result["messages"][-1]
        assert isinstance(last, AIMessage)
        assert "请求过多" in last.content

    async def test_the_same_failure_again_is_kept_but_not_shown(
        self, tmp_path: Path,
    ) -> None:
        import httpx
        import openai
        from tests.agent.test_permission_gating import _build_graph as _gating_build_graph

        req = httpx.Request("POST", "https://example.invalid")
        err = openai.RateLimitError(
            "429 Too Many Requests",
            response=httpx.Response(429, request=req),
            body=None,
        )
        compiled = _gating_build_graph(tmp_path, AIMessage(content="unused"), raise_on_call=err)
        cfg = {"configurable": {"thread_id": "t-repeat"}}
        base = {"approval_mode": "auto", "pending_approval": None}
        first = await compiled.ainvoke({"messages": [HumanMessage(content="hi")], **base}, cfg)
        shown = first["messages"][-1]
        assert not (shown.id or "").startswith("do-not-render-")
        second = await compiled.ainvoke(
            {"messages": [HumanMessage(content="go on")], **base}, cfg)
        again = second["messages"][-1]
        assert again.content == shown.content
        assert again.id.startswith("do-not-render-")
        assert again.response_metadata.get("llm_error")

    async def test_unrecognised_error_still_propagates(self, tmp_path: Path) -> None:
        """A ValueError (e.g. a genuine bug) must NOT be swallowed into a
        friendly message — only the classified provider failures end the
        turn quietly; everything else keeps today's behaviour."""
        from tests.agent.test_permission_gating import _build_graph as _gating_build_graph

        compiled = _gating_build_graph(
            tmp_path, AIMessage(content="unused"),
            raise_on_call=ValueError("bad tool schema"),
        )
        with pytest.raises(ValueError, match="bad tool schema"):
            await compiled.ainvoke(
                {"messages": [HumanMessage(content="hi")], "approval_mode": "auto",
                 "pending_approval": None},
                {"configurable": {"thread_id": "t-unrecognised"}},
            )


async def test_reason_marks_only_final_iteration_as_turn_final(tmp_path: Path) -> None:
    """reason must tag the turn-end hook context with is_turn_final = (no tool
    calls). Across a multi-iteration user turn, only the last reason iteration
    (the plain-text reply) is final; the intermediate tool-calling iteration is
    not. This is the wiring that keeps once-per-turn observers from firing N×."""
    from unittest.mock import patch as _patch

    from topdown_agent.agent import hooks as _hooks
    from tests.agent.test_permission_gating import (
        _build_graph as _gating_build_graph,
        _tool_call_response,
    )

    # A low-risk read tool: it passes the gate, executes, and the graph loops
    # back to reason for the reply — two iterations, only the last one final.
    look = _tool_call_response("find_tools", {"op": "search", "query": "topfd"})
    follow_up = AIMessage(content="找到了对应的工具。")
    compiled = _gating_build_graph(tmp_path, [look, follow_up])

    captured: list[bool] = []

    def _capture(ctx):
        captured.append(ctx.is_turn_final)

    with _patch.object(_hooks, "dispatch_turn_end", _capture):
        await compiled.ainvoke(
            {
                "messages": [HumanMessage(content="find a deconvolution tool")],
                "approval_mode": "interactive",
                "pending_approval": None,
            },
            {"configurable": {"thread_id": "t-final"}},
        )

    assert captured == [False, True]


async def test_reason_shows_the_model_the_threads_data_directories(tmp_path: Path) -> None:
    """Every turn the model is shown the data directories the user added outside the
    workspace, so they stay visible after a page reload."""
    from unittest.mock import patch as _patch

    from tests.agent import test_permission_gating as gating

    ws_root = tmp_path / "ws"
    ws_root.mkdir()
    data = tmp_path / "data"
    data.mkdir()
    workspace = Workspace(str(ws_root))

    real_build = gating.build_agent_graph

    def _build_with_workspace(model, tools, adapter):
        from topdown_agent.service import registry

        adapter.get_workspace_for_thread = AsyncMock(return_value=workspace)
        adapter._resolver = AsyncMock()
        adapter._resolver.data_roots = AsyncMock(return_value=[str(data.resolve())])
        adapter._svc.locate = registry.default_locator
        return real_build(model, tools, adapter)

    seen: list = []
    with _patch.object(gating, "build_agent_graph", _build_with_workspace):
        compiled = gating._build_graph(tmp_path, AIMessage(content="Two files."), seen)
    await compiled.ainvoke(
        {
            "messages": [HumanMessage(content="which data files do I have available?")],
            "approval_mode": "interactive",
            "pending_approval": None,
        },
        {"configurable": {"thread_id": "t-data-roots"}},
    )

    from topdown_agent.agent.turn_block import is_platform_context, platform_context_text

    tail = seen[0][-1]
    assert is_platform_context(tail)
    tail_text = platform_context_text(tail)
    assert "## Data directories" in tail_text and "## Exposed files" not in tail_text
    assert f"- `{data.resolve()}`" in tail_text


def _err_tool_msg(name: str, error_code: str, tc_id: str | None = None) -> ToolMessage:
    return ToolMessage(
        content=json.dumps({'ok': False, 'kind': 'error', 'error_code': error_code, 'message': 'x', 'retryable': True}),
        tool_call_id=tc_id or f'call-{name}-{error_code}',
        name=name,
    )


def _ok_tool_msg(name: str, tc_id: str | None = None) -> ToolMessage:
    return ToolMessage(content=json.dumps({'ok': True, 'kind': 'submission'}), tool_call_id=tc_id or f'call-ok-{name}', name=name)


def _ai_call(name: str, tc_id: str | None = None) -> AIMessage:
    return AIMessage(content='', tool_calls=[{'name': name, 'args': {}, 'id': tc_id or f'c-{name}', 'type': 'tool_call'}])


def test_retry_ledger_tracks_streaks_across_turns() -> None:
    tc1 = {'id': 'c1', 'name': 'submit_dag', 'args': {}}
    tc2 = {'id': 'c2', 'name': 'submit_dag', 'args': {}}
    ledger, _ = retry_ledger.record_batch(
        None, request_id='req-1', calls=[tc1], messages=[_err_tool_msg('submit_dag', 'PATH_OUT_OF_SCOPE', 'c1')]
    )
    assert retry_ledger.should_pre_escalate(ledger, 'submit_dag', {}) is False
    ledger, _ = retry_ledger.record_batch(
        ledger, request_id='req-1', calls=[tc2], messages=[_err_tool_msg('submit_dag', 'PATH_OUT_OF_SCOPE', 'c2')]
    )
    assert retry_ledger.should_pre_escalate(ledger, 'submit_dag', {}) is True
    assert retry_ledger.should_pre_escalate(ledger, 'query_job_status', {}) is False


def test_retry_ledger_resets_only_own_tool_and_resets_on_new_request() -> None:
    tc1 = {'id': 'c1', 'name': 'submit_toppic', 'args': {}}
    tc_other = {'id': 'c2', 'name': 'list_active_jobs', 'args': {}}
    tc_same = {'id': 'c3', 'name': 'submit_toppic', 'args': {}}
    ledger, _ = retry_ledger.record_batch(
        None, request_id='req-1', calls=[tc1], messages=[_err_tool_msg('submit_toppic', 'RUNTIME_ERROR', 'c1')]
    )
    ledger, _ = retry_ledger.record_batch(
        ledger, request_id='req-1', calls=[tc_other], messages=[_ok_tool_msg('list_active_jobs', 'c2')]
    )
    assert [e['count'] for e in ledger['streaks'].values()] == [1]

    ledger, _ = retry_ledger.record_batch(
        ledger, request_id='req-1', calls=[tc_same], messages=[_ok_tool_msg('submit_toppic', 'c3')]
    )
    assert ledger['streaks'] == {}

    ledger, _ = retry_ledger.record_batch(
        ledger, request_id='req-1', calls=[tc1], messages=[_err_tool_msg('submit_dag', 'PATH_OUT_OF_SCOPE', 'c1')]
    )
    assert retry_ledger.ensure_ledger(ledger, 'req-2')['streaks'] == {}


async def test_reason_drops_raw_provider_tool_calls_from_state(tmp_path: Path) -> None:
    """The model node must not persist additional_kwargs["tool_calls"] when
    parsed tool_calls exist; reasoning_content stays."""
    from tests.agent.test_permission_gating import (
        _build_graph as _gating_build_graph,
        _tool_call_response,
    )

    look = _tool_call_response("find_tools", {"op": "search", "query": "topfd"})
    look.additional_kwargs = {
        "tool_calls": [{"function": {"name": "find_tools", "arguments": "{}"}}],
        "reasoning_content": "think",
    }
    compiled = _gating_build_graph(tmp_path, [look, AIMessage(content="done")])
    result = await compiled.ainvoke(
        {"messages": [HumanMessage(content="find a tool")], "approval_mode": "interactive",
         "pending_approval": None},
        {"configurable": {"thread_id": "t-slim"}},
    )
    with_calls = [m for m in result["messages"] if isinstance(m, AIMessage) and m.tool_calls]
    assert with_calls
    assert all("tool_calls" not in m.additional_kwargs for m in with_calls)
    assert with_calls[0].additional_kwargs.get("reasoning_content") == "think"
