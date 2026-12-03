"""Unit tests for TreeBuilder — YAML context and frontend DTO generation."""
from __future__ import annotations
from pathlib import Path
import pytest
import pytest_asyncio
import yaml
from topdown_agent.runtime.models import NodeFact
from topdown_agent.runtime.store import JobStore
from topdown_agent.runtime.tree_builder import TreeBuilder
from tests.helpers.state import make_job_store, seed_thread

@pytest_asyncio.fixture
async def store(tmp_path: Path) -> JobStore:
    s = await make_job_store(tmp_path)
    yield s
    await s.close()

@pytest_asyncio.fixture
async def builder(store: JobStore) -> TreeBuilder:
    return TreeBuilder(store)

async def _seed_tree(store: JobStore, thread_id: str='t-1') -> None:
    """Seed a tree: raw → msconvert(n1) → topfd(n2) → toppic(n3), plus a branch topfd(n4)."""
    await seed_thread(store, thread_id)
    await store.ensure_lineage_root('r1', '/data/sample_01.raw', thread_id=thread_id)
    await store.insert_node(NodeFact(node_id='n1', root_id='r1', parent_node_id=None, job_group_id=None, tool='msconvert', status='COMPLETED', params={'peakPicking': True}, metadata={'output': 'sample_01_centroid.mzML'}))
    await store.insert_node(NodeFact(node_id='n2', root_id='r1', parent_node_id='n1', job_group_id=None, tool='topfd', status='COMPLETED', params={'max_charge': 30, 'snr': 1.0}, metadata={'feature_count': 8423}, agent_note='SNR=1.0 feature数量较多但噪声可能偏高'))
    await store.insert_node(NodeFact(node_id='n3', root_id='r1', parent_node_id='n2', job_group_id=None, tool='toppic', status='COMPLETED', params={'error_tolerance': 15}, metadata={'proteoform_count': 312}))
    await store.insert_node(NodeFact(node_id='n4', root_id='r1', parent_node_id='n1', job_group_id=None, tool='topfd', status='RUNNING', params={'max_charge': 50, 'snr': 3.0}))

@pytest.mark.asyncio
async def test_build_agent_context_empty(builder: TreeBuilder) -> None:
    result = await builder.build_agent_context_for_roots([])
    assert result == ''

@pytest.mark.asyncio
async def test_agent_yaml_is_lean_skeleton(builder: TreeBuilder, store: JobStore) -> None:
    # The agent tree is a lean skeleton: id/tool/status/output_files/structure
    # only. params, analysis result, agent_note and full error are pulled on
    # demand via export_job_context and must NOT appear in the injected YAML.
    await seed_thread(store, 't-lean')
    await store.ensure_lineage_root('r1', '/data/s.raw', thread_id='t-lean')
    await store.insert_node(NodeFact(
        node_id='n1', root_id='r1', parent_node_id=None, job_group_id=None,
        tool='topfd', status='COMPLETED',
        params={'max_charge': 50, 'snr': 3.0},
        metadata={'feature_count': 8423, 'proteoform_count': 312},
        agent_note='SNR=3.0 偏高',
        output_files=['/jobs/r1/n1/out.msalign'],
        error_message='boom',
    ))
    out = await builder.build_agent_context_for_roots(['r1'])
    # kept (navigation + submit essentials)
    assert 'topfd' in out and 'COMPLETED' in out
    assert 'out.msalign' in out          # output_files stays
    # dropped (heavy / on-demand)
    assert 'max_charge' not in out       # params gone
    assert 'feature_count' not in out    # result stats gone
    assert 'proteoform_count' not in out
    assert 'SNR=3.0' not in out          # agent_note gone
    assert 'boom' not in out             # COMPLETED node: no error reason shown


@pytest.mark.asyncio
async def test_agent_yaml_keeps_failed_node_structural_only(builder: TreeBuilder, store: JobStore) -> None:
    # The tree stays purely structural: a FAILED node shows status=FAILED so the
    # agent knows WHICH node broke, but the error reason lives in the dedicated
    # cross-subsystem '## 待处理的失败' digest, not the tree.
    await seed_thread(store, 't-err')
    await store.ensure_lineage_root('r1', '/data/s.raw', thread_id='t-err')
    await store.insert_node(NodeFact(
        node_id='n1', root_id='r1', parent_node_id=None, job_group_id=None,
        tool='toppic', status='FAILED', error_code='RUNTIME_ERROR',
        error_message='toppic crashed: bad FASTA header',
    ))
    out = await builder.build_agent_context_for_roots(['r1'])
    assert 'FAILED' in out                        # status shows which node broke
    assert 'RUNTIME_ERROR' not in out             # reason NOT in tree
    assert 'bad FASTA header' not in out          # reason NOT in tree


@pytest.mark.asyncio
async def test_build_frontend_trees_sorted_by_activity(builder: TreeBuilder, store: JobStore) -> None:
    await seed_thread(store, 't-sort')
    await store.ensure_lineage_root('r-old', '/data/old.raw', thread_id='t-sort')
    await store.insert_node(NodeFact(node_id='old-n1', root_id='r-old', parent_node_id=None, job_group_id=None, tool='msconvert', status='COMPLETED', submitted_at='2026-01-01T00:00:00Z', finished_at='2026-01-01T00:01:00Z'))
    await store.ensure_lineage_root('r-new', '/data/new.raw', thread_id='t-sort')
    await store.insert_node(NodeFact(node_id='new-n1', root_id='r-new', parent_node_id=None, job_group_id=None, tool='msconvert', status='RUNNING', submitted_at='2026-04-10T00:00:00Z', started_at='2026-04-10T00:00:01Z'))
    trees = await builder.build_frontend_trees_for_roots(['r-old', 'r-new'])
    assert len(trees) == 2
    assert trees[0].root_id == 'r-new'
    assert trees[1].root_id == 'r-old'

@pytest.mark.asyncio
async def test_build_frontend_trees_by_thread(builder: TreeBuilder, store: JobStore) -> None:
    await _seed_tree(store, thread_id='thread-abc')
    trees = await builder.build_frontend_trees_by_thread('thread-abc')
    assert len(trees) == 1
    assert trees[0].root_id == 'r1'
    trees2 = await builder.build_frontend_trees_by_thread('other-thread')
    assert trees2 == []
from topdown_agent.runtime.tree_builder import _is_failure_resolved, _is_tree_active, _overall_status_label, _last_tool_in_tree

def _nf(
    node_id: str,
    status: str,
    submitted_at: str,
    tool: str | None='topfd',
    parent_node_id: str | None = None,
) -> NodeFact:
    return NodeFact(node_id=node_id, root_id='rX', parent_node_id=parent_node_id, job_group_id=None, tool=tool, status=status, submitted_at=submitted_at)

def test_is_failure_resolved_no_failures() -> None:
    nodes = [_nf('n1', 'COMPLETED', '2026-04-20T10:00:00Z')]
    assert _is_failure_resolved(nodes) is True

def test_is_failure_resolved_unresolved() -> None:
    nodes = [_nf('n1', 'COMPLETED', '2026-04-20T09:00:00Z'), _nf('n2', 'FAILED', '2026-04-20T10:00:00Z')]
    assert _is_failure_resolved(nodes) is False

def test_is_failure_resolved_unrelated_later_completed_does_not_resolve() -> None:
    nodes = [_nf('n1', 'FAILED', '2026-04-20T09:00:00Z'), _nf('n2', 'COMPLETED', '2026-04-20T10:00:00Z')]
    assert _is_failure_resolved(nodes) is False

def test_is_failure_resolved_by_later_child_completed() -> None:
    nodes = [_nf('n1', 'FAILED', '2026-04-20T09:00:00Z'), _nf('n2', 'COMPLETED', '2026-04-20T10:00:00Z', parent_node_id='n1')]
    assert _is_failure_resolved(nodes) is True

def test_is_failure_resolved_lost_failed_unresolved() -> None:
    nodes = [_nf('n1', 'FAILED', '2026-04-20T09:00:00Z')]
    nodes[0].error_code = 'LOST'
    assert _is_failure_resolved(nodes) is False

def test_is_tree_active_running() -> None:
    nodes = [_nf('n1', 'RUNNING', '2026-04-20T09:00:00Z')]
    assert _is_tree_active(nodes) is True

def test_is_tree_active_all_completed() -> None:
    nodes = [_nf('n1', 'COMPLETED', '2026-04-20T09:00:00Z')]
    assert _is_tree_active(nodes) is False

def test_is_tree_active_unresolved_failure() -> None:
    nodes = [_nf('n1', 'FAILED', '2026-04-20T09:00:00Z')]
    assert _is_tree_active(nodes) is True

def test_is_tree_active_resolved_failure_is_inactive() -> None:
    nodes = [_nf('n1', 'FAILED', '2026-04-20T09:00:00Z'), _nf('n2', 'COMPLETED', '2026-04-20T10:00:00Z', parent_node_id='n1')]
    assert _is_tree_active(nodes) is False

def test_overall_status_label_mix() -> None:
    nodes = [_nf('n1', 'COMPLETED', '2026-04-20T09:00:00Z'), _nf('n2', 'COMPLETED', '2026-04-20T09:30:00Z'), _nf('n3', 'RUNNING', '2026-04-20T10:00:00Z')]
    label = _overall_status_label(nodes)
    assert '2 COMPLETED' in label
    assert '1 RUNNING' in label

def test_overall_status_label_dismissed_failure() -> None:
    nodes = [_nf('n1', 'FAILED', '2026-04-20T09:00:00Z'), _nf('n2', 'COMPLETED', '2026-04-20T10:00:00Z', parent_node_id='n1')]
    label = _overall_status_label(nodes)
    assert 'FAILED(dismissed)' in label

def test_last_tool_returns_most_recent() -> None:
    nodes = [_nf('n1', 'COMPLETED', '2026-04-20T09:00:00Z', tool='msconvert'), _nf('n2', 'COMPLETED', '2026-04-20T10:00:00Z', tool='topfd')]
    assert _last_tool_in_tree(nodes) == 'topfd'

@pytest.mark.asyncio
async def test_hybrid_mixes_full_and_collapsed(builder: TreeBuilder, store: JobStore) -> None:
    await _seed_tree(store, thread_id='t-hybrid')
    await seed_thread(store, 't-hybrid')
    await store.ensure_lineage_root('r-done', '/data/done.raw', thread_id='t-hybrid')
    await store.insert_node(NodeFact(node_id='d1', root_id='r-done', parent_node_id=None, job_group_id=None, tool='msconvert', status='COMPLETED', submitted_at='2026-04-20T09:00:00Z'))
    yaml_text = await builder.build_agent_context_hybrid(['r1', 'r-done'], focus_root_id=None)
    parsed = yaml.safe_load(yaml_text)
    trees = parsed['trees']
    assert len(trees) == 2
    full_tree = next((t for t in trees if t.get('root_id') == 'r1'))
    collapsed = next((t for t in trees if t.get('root_id') == 'r-done'))
    assert 'branches' in full_tree
    assert collapsed.get('collapsed') is True
    assert 'output_files' not in collapsed
    assert collapsed['display_name'] == 'done.raw'
    assert collapsed['node_count'] == 1
    assert collapsed['last_tool'] == 'msconvert'

@pytest.mark.asyncio
async def test_hybrid_demotes_active_trees_over_budget(builder: TreeBuilder, store: JobStore) -> None:
    # Three active (RUNNING) trees of varying recency. A tiny budget forces the
    # oldest ones to collapse while the most-recent + focus stay full.
    for i, ts in enumerate(['2026-01-01T00:00:00Z', '2026-02-01T00:00:00Z', '2026-03-01T00:00:00Z']):
        rid = f'r{i}'
        await seed_thread(store, 't-budget')
        await store.ensure_lineage_root(rid, f'/data/s{i}.raw', thread_id='t-budget')
        await store.insert_node(NodeFact(node_id=f'{rid}-n1', root_id=rid, parent_node_id=None, job_group_id=None, tool='topfd', status='RUNNING', submitted_at=ts, params={'max_charge': 30}))

    out = await builder.build_agent_context_hybrid(['r0', 'r1', 'r2'], focus_root_id='r0', max_chars=250)
    parsed = yaml.safe_load(out)
    by_id = {t.get('root_id'): t for t in parsed['trees']}
    # focus (oldest) is never demoted; the most-recent active also survives;
    # at least one middle tree collapses to fit budget.
    assert by_id['r0'].get('collapsed') is not True            # focus stays full
    assert any(t.get('collapsed') for t in parsed['trees'])     # something degraded
    assert 'expand_tree' in out                                 # degradation note present


@pytest.mark.asyncio
async def test_hybrid_under_budget_unchanged(builder: TreeBuilder, store: JobStore) -> None:
    # A small session stays byte-identical to the no-budget render (no note).
    await _seed_tree(store, thread_id='t-small')
    out = await builder.build_agent_context_hybrid(['r1'], focus_root_id=None, max_chars=48_000)
    assert 'expand_tree(root_id)' not in out
    assert 'collapsed' not in out


@pytest.mark.asyncio
async def test_hybrid_focus_tree_forced_full(builder: TreeBuilder, store: JobStore) -> None:
    await seed_thread(store, 't-f')
    await store.ensure_lineage_root('r-focus', '/data/focus.raw', thread_id='t-f')
    await store.insert_node(NodeFact(node_id='f1', root_id='r-focus', parent_node_id=None, job_group_id=None, tool='msconvert', status='COMPLETED', submitted_at='2026-04-20T09:00:00Z'))
    yaml_text = await builder.build_agent_context_hybrid(['r-focus'], focus_root_id='r-focus')
    parsed = yaml.safe_load(yaml_text)
    tree = parsed['trees'][0]
    assert 'branches' in tree
    assert tree.get('collapsed') is not True

@pytest.mark.asyncio
async def test_hybrid_failed_unresolved_forced_full(builder: TreeBuilder, store: JobStore) -> None:
    await seed_thread(store, 't-f2')
    await store.ensure_lineage_root('r-failed', '/data/failed.raw', thread_id='t-f2')
    await store.insert_node(NodeFact(node_id='fail1', root_id='r-failed', parent_node_id=None, job_group_id=None, tool='msconvert', status='FAILED', submitted_at='2026-04-20T09:00:00Z', error_message='boom'))
    yaml_text = await builder.build_agent_context_hybrid(['r-failed'], focus_root_id=None)
    parsed = yaml.safe_load(yaml_text)
    tree = parsed['trees'][0]
    assert 'branches' in tree
    assert tree.get('collapsed') is not True

@pytest.mark.asyncio
async def test_hybrid_failed_resolved_gets_collapsed(builder: TreeBuilder, store: JobStore) -> None:
    await seed_thread(store, 't-f3')
    await store.ensure_lineage_root('r-retry', '/data/retry.raw', thread_id='t-f3')
    await store.insert_node(NodeFact(node_id='r1', root_id='r-retry', parent_node_id=None, job_group_id=None, tool='msconvert', status='FAILED', submitted_at='2026-04-20T09:00:00Z'))
    await store.insert_node(NodeFact(node_id='r2', root_id='r-retry', parent_node_id='r1', job_group_id=None, tool='msconvert', status='COMPLETED', submitted_at='2026-04-20T10:00:00Z'))
    yaml_text = await builder.build_agent_context_hybrid(['r-retry'], focus_root_id=None)
    parsed = yaml.safe_load(yaml_text)
    tree = parsed['trees'][0]
    assert tree.get('collapsed') is True


@pytest.mark.asyncio
async def test_hybrid_unrelated_completed_does_not_resolve_failure(builder: TreeBuilder, store: JobStore) -> None:
    await seed_thread(store, 't-f4')
    await store.ensure_lineage_root('r-unrelated', '/data/retry.raw', thread_id='t-f4')
    await store.insert_node(NodeFact(node_id='r1', root_id='r-unrelated', parent_node_id=None, job_group_id=None, tool='msconvert', status='FAILED', submitted_at='2026-04-20T09:00:00Z'))
    await store.insert_node(NodeFact(node_id='r2', root_id='r-unrelated', parent_node_id=None, job_group_id=None, tool='topfd', status='COMPLETED', submitted_at='2026-04-20T10:00:00Z'))
    yaml_text = await builder.build_agent_context_hybrid(['r-unrelated'], focus_root_id=None)
    parsed = yaml.safe_load(yaml_text)
    tree = parsed['trees'][0]
    assert tree.get('collapsed') is not True

@pytest.mark.asyncio
async def test_hybrid_empty_roots(builder: TreeBuilder) -> None:
    assert await builder.build_agent_context_hybrid([], focus_root_id=None) == ''
