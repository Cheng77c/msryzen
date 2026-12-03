"""Read-only review probes: synthetic files and deterministic model responses."""
import json
from unittest.mock import AsyncMock, Mock
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from topdown_agent.agent import hooks, run_wake
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.graph import build_agent_graph
from topdown_agent.agent.tools.file_ops import build_file_tools
from tests.helpers.state import state_env
from tests.helpers.request_scope import compile_test_graph

CFG = {'configurable': {'thread_id': 'rvA1', 'ui_lang': 'en'}, 'recursion_limit': 150}

class Model:
    def __init__(self, replies, review):
        self.replies = iter(replies)
        self.review = review
        self.calls = []
        self.reviews = 0
    def bind_tools(self, *args, **kwargs):
        return self
    def bind(self, **kwargs):
        return self
    async def ainvoke(self, messages, config=None, **kwargs):
        if any('Ordinary task completion review' in str(m.content) for m in messages):
            self.reviews += 1
            return AIMessage(content=json.dumps(self.review))
        self.calls.append(messages)
        return next(self.replies, AIMessage(content='The requested operation is finished.'))

def call(name, args, ident):
    return AIMessage(content='', tool_calls=[{'name': name, 'args': args, 'id': ident}])

def state(request):
    return {'messages': [HumanMessage(content=request, id='request')], 'approval_mode': 'auto'}

def complete(paths):
    return {'status': 'complete', 'requires_action': True, 'deliverables': paths,
            'remaining': [], 'next_step': '', 'blocker': '', 'attempted': []}

@pytest.fixture
async def build(tmp_path, monkeypatch, file_workspace):
    state_env(monkeypatch, tmp_path)
    monkeypatch.setenv('STUDIO_CHAT_CONTINUATION_MAX_RESUMES', '5')
    monkeypatch.setattr(hooks, 'dispatch_turn_end', lambda *a, **k: None)
    monkeypatch.setattr(run_wake, 'pending_for', lambda tid: False)
    adapter = AgentAdapter(Mock(), Mock(), tmp_path)
    await file_workspace(adapter, CFG["configurable"]["thread_id"])
    for name in ('build_tree_context_cached', 'build_recent_user_ops_block', 'build_canvas_summary',
                 'build_unresolved_failures_block', 'build_active_sweeps_block'):
        setattr(adapter, name, AsyncMock(return_value=''))
    adapter.get_workspace_for_thread = AsyncMock(return_value=None)
    def make(replies, review):
        model = Model(replies, review)
        graph = compile_test_graph(
            build_agent_graph(model, build_file_tools(adapter), adapter),
            checkpointer=MemorySaver(),
        )
        return graph, model
    return make

async def test_completed_move_does_not_recreate_source(build, tmp_path):
    (tmp_path / 'source.txt').write_text('keep this content')
    graph, model = build([call('move_file', {'source_path': 'source.txt', 'destination_path': 'dest.txt'}, 'move'),
                          AIMessage(content='Moved source.txt to dest.txt.')], complete(['dest.txt']))
    result = await graph.ainvoke(state('Move `source.txt` to `dest.txt`; the old path should no longer exist.'), CFG)
    assert (tmp_path / 'dest.txt').read_text() == 'keep this content'
    assert not (tmp_path / 'source.txt').exists()
    assert len(model.calls) == 2, 'completed move was reopened to create the intentionally absent source'
    assert result['messages'][-1].content == 'Moved source.txt to dest.txt.'

async def test_unchanged_reads_do_not_count_as_new_progress(build, tmp_path):
    (tmp_path / 'input.txt').write_text('unchanged')
    replies = []
    for i in range(9):
        replies += [call('read_file', {'file_path': 'input.txt'}, f'read-{i}'), AIMessage(content='Output still remains.')]
    review = {'status': 'continue', 'remaining': ['write output.txt'], 'next_step': 'write output.txt',
              'deliverables': ['output.txt'], 'blocker': '', 'attempted': ['read unchanged input']}
    graph, model = build(replies, review)
    await graph.ainvoke(state('Read `input.txt` and write a summary to `output.txt`.'), CFG)
    assert len(model.calls) <= 4, 'identical reads consumed the count bound instead of stopping on no progress'

async def test_rejected_read_arguments_do_not_count_as_progress(build, tmp_path):
    (tmp_path / 'input.txt').write_text('unchanged')
    replies = []
    for i in range(9):
        replies += [call('read_file', {'file_path': 'input.txt', 'extra': True}, f'read-{i}'), AIMessage(content='Output still remains.')]
    review = {'status': 'continue', 'remaining': ['write output.txt'], 'next_step': 'write output.txt',
              'deliverables': ['output.txt'], 'blocker': '', 'attempted': ['read input']}
    graph, model = build(replies, review)
    await graph.ainvoke(state('Read `input.txt` and write a summary to `output.txt`.'), CFG)
    assert len(model.calls) <= 4, 'rejected calls with no execution advanced the progress guard'

async def test_model_selection_failure_is_a_user_facing_error(build, monkeypatch, tmp_path):
    from topdown_agent.models import factory

    adapter = AgentAdapter(Mock(), Mock(), tmp_path)
    for name in ('build_tree_context_cached', 'build_recent_user_ops_block', 'build_canvas_summary',
                 'build_unresolved_failures_block', 'build_active_sweeps_block'):
        setattr(adapter, name, AsyncMock(return_value=''))
    adapter.get_workspace_for_thread = AsyncMock(return_value=None)
    factory.activate(None, state_dir=tmp_path / 'state', env_getter=lambda _n: None)
    graph = compile_test_graph(build_agent_graph(None, build_file_tools(adapter), adapter), checkpointer=MemorySaver())
    result = await graph.ainvoke(state('Please greet me.'), CFG)
    assert result['messages'][-1].response_metadata.get('llm_error') == 'ModelCallError'
