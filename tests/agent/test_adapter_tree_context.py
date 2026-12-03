"""Adapter threshold routing + hybrid tree context (Phase 2)."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
import pytest_asyncio
import yaml

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.runtime.models import NodeFact
from topdown_agent.runtime.store import JobStore


@pytest_asyncio.fixture
async def store(tmp_path: Path) -> JobStore:  # type: ignore[misc]
    s = await make_job_store(tmp_path)
    yield s
    await s.close()


@pytest_asyncio.fixture
async def adapter(tmp_path: Path, store: JobStore) -> AgentAdapter:  # type: ignore[misc]
    jm = MagicMock()
    jm._store = store
    svc = MagicMock()
    return AgentAdapter(jm, svc, tmp_path / "ws")


async def _seed(store: JobStore, thread_id: str, root_id: str, path: str, n_nodes: int,
                status: str = "COMPLETED", tool: str = "topfd",
                submit_base: str = "2026-04-20T10:00:00Z") -> None:
    await seed_thread(store, thread_id)
    await store.ensure_lineage_root(root_id, path, thread_id=thread_id)
    for i in range(n_nodes):
        await store.insert_node(NodeFact(
            node_id=f"{root_id}-n{i}",
            root_id=root_id,
            parent_node_id=None,
            job_group_id=None,
            tool=tool,
            status=status,
            submitted_at=f"2026-04-20T10:00:{i:02d}Z",
        ))


@pytest.mark.asyncio
async def test_empty_thread_returns_empty(adapter: AgentAdapter) -> None:
    assert await adapter.build_tree_context_cached("") == ""
    assert await adapter.build_tree_context_cached("no-such-thread") == ""


@pytest.mark.asyncio
async def test_at_threshold_uses_full_path(adapter: AgentAdapter, store: JobStore) -> None:
    # Exactly 20 nodes → full rendering.
    await _seed(store, "t-full", "r1", "/data/a.raw", 20, status="COMPLETED")
    yaml_text = await adapter.build_tree_context_cached("t-full")
    parsed = yaml.safe_load(yaml_text)
    # Full mode produces the nested `branches:` structure.
    tree = parsed["trees"][0]
    assert "branches" in tree
    assert tree.get("collapsed") is not True


@pytest.mark.asyncio
async def test_above_threshold_triggers_hybrid(adapter: AgentAdapter, store: JobStore) -> None:
    # 21 completed nodes across two trees → hybrid; nothing is active → all collapse
    # (focus_root_id is None).
    await _seed(store, "t-hybrid", "r1", "/data/a.raw", 11, status="COMPLETED")
    await _seed(store, "t-hybrid", "r2", "/data/b.raw", 10, status="COMPLETED")
    yaml_text = await adapter.build_tree_context_cached("t-hybrid")
    parsed = yaml.safe_load(yaml_text)
    trees = parsed["trees"]
    assert all(t.get("collapsed") is True for t in trees)
    assert all("output_files" not in t for t in trees)


@pytest.mark.asyncio
async def test_above_threshold_running_tree_stays_full(
    adapter: AgentAdapter, store: JobStore,
) -> None:
    await _seed(store, "t-mix", "r1", "/data/a.raw", 15, status="COMPLETED")
    await _seed(store, "t-mix", "r2", "/data/b.raw", 6, status="RUNNING", tool="msconvert")
    yaml_text = await adapter.build_tree_context_cached("t-mix")
    parsed = yaml.safe_load(yaml_text)
    trees = {t.get("root_id"): t for t in parsed["trees"]}
    assert trees["r1"].get("collapsed") is True
    assert "branches" in trees["r2"]


@pytest.mark.asyncio
async def test_selected_node_forces_its_tree_full(
    adapter: AgentAdapter, store: JobStore,
) -> None:
    await _seed(store, "t-focus", "r1", "/data/a.raw", 15, status="COMPLETED")
    await _seed(store, "t-focus", "r2", "/data/b.raw", 7, status="COMPLETED")
    # r2 is completed-only → would normally collapse; focus should override.
    focus_node = "r2-n0"
    yaml_text = await adapter.build_tree_context_cached(
        "t-focus", selected_node_id=focus_node,
    )
    parsed = yaml.safe_load(yaml_text)
    trees = {t.get("root_id"): t for t in parsed["trees"]}
    assert "branches" in trees["r2"]
    assert trees["r1"].get("collapsed") is True


@pytest.mark.asyncio
async def test_invalid_selected_node_falls_back_cleanly(
    adapter: AgentAdapter, store: JobStore,
) -> None:
    await _seed(store, "t-bad", "r1", "/data/a.raw", 25, status="COMPLETED")
    yaml_text = await adapter.build_tree_context_cached(
        "t-bad", selected_node_id="no-such-node",
    )
    parsed = yaml.safe_load(yaml_text)
    trees = parsed["trees"]
    # No focus + all completed → everything collapses; must not raise.
    assert all(t.get("collapsed") is True for t in trees)


@pytest.mark.asyncio
async def test_token_budget_kwarg_still_accepted(
    adapter: AgentAdapter, store: JobStore,
) -> None:
    await _seed(store, "t-legacy", "r1", "/data/a.raw", 3, status="COMPLETED")
    # Legacy positional/keyword still works (no crash).
    yaml_text = await adapter.build_tree_context_cached("t-legacy", token_budget=500)
    assert "trees" in yaml_text


@pytest.mark.asyncio
async def test_cache_hit_avoids_rebuild(
    adapter: AgentAdapter, store: JobStore,
) -> None:
    await _seed(store, "t-cache", "r1", "/data/a.raw", 25, status="COMPLETED")
    first = await adapter.build_tree_context_cached("t-cache")
    second = await adapter.build_tree_context_cached("t-cache")
    assert first == second


@pytest.mark.asyncio
async def test_unresolved_failures_block_lists_unresolved_node(
    adapter: AgentAdapter, store: JobStore,
) -> None:
    tid = "t-fail"
    # unresolved failure (no later COMPLETED in its tree)
    await seed_thread(store, tid)
    await store.ensure_lineage_root("r1", "/d/a.raw", thread_id=tid)
    await store.insert_node(NodeFact(
        node_id="r1-n1", root_id="r1", parent_node_id=None, job_group_id=None,
        tool="toppic", status="FAILED", error_code="RUNTIME_ERROR",
        error_message="bad FASTA header\nstacktrace...", submitted_at="2026-04-20T10:00:00Z"))
    # resolved failure → must NOT appear. Since 2b793643 a failure is resolved
    # only by its own retry branch (a later COMPLETED that descends or forks
    # from it); an unrelated sibling COMPLETED no longer counts.
    await store.ensure_lineage_root("r2", "/d/b.raw", thread_id=tid)
    await store.insert_node(NodeFact(
        node_id="r2-n1", root_id="r2", parent_node_id=None, job_group_id=None,
        tool="topfd", status="FAILED", error_code="X", error_message="old",
        submitted_at="2026-04-20T09:00:00Z"))
    await store.insert_node(NodeFact(
        node_id="r2-n2", root_id="r2", parent_node_id=None, job_group_id=None,
        tool="topfd", status="COMPLETED", submitted_at="2026-04-20T11:00:00Z",
        metadata={"forked_from": "r2-n1"}))

    block = await adapter.build_unresolved_failures_block(tid)
    assert "待处理的失败" in block
    assert "r1-n1" in block and "RUNTIME_ERROR" in block and "bad FASTA header" in block
    assert "stacktrace" not in block                 # truncated to first line
    assert "export_job_context" not in block          # that tool is gone (N7)
    assert ".run/status.json" in block
    assert "r2-n1" not in block                       # resolved → excluded


@pytest.mark.asyncio
async def test_unresolved_failures_block_empty_when_healthy(
    adapter: AgentAdapter, store: JobStore,
) -> None:
    tid = "t-ok"
    await seed_thread(store, tid)
    await store.ensure_lineage_root("r1", "/d/a.raw", thread_id=tid)
    await store.insert_node(NodeFact(
        node_id="r1-n1", root_id="r1", parent_node_id=None, job_group_id=None,
        tool="topfd", status="COMPLETED", submitted_at="2026-04-20T10:00:00Z"))
    assert await adapter.build_unresolved_failures_block(tid) == ""


@pytest.mark.asyncio
async def test_active_sweeps_block_lists_running(
    adapter: AgentAdapter, store: JobStore,
) -> None:
    from topdown_agent.runtime.experimentalist.store import ExperimentalistStore
    tid = "t-sweep"
    await seed_thread(store, tid)
    es = ExperimentalistStore(store)
    await es.insert_run("sw_run", "{}", state="RUNNING", thread_id=tid)
    await es.insert_run("sw_done", "{}", state="COMPLETED", thread_id=tid)
    await es.insert_run("sw_abort", "{}", state="ABORTED", thread_id=tid)

    block = await adapter.build_active_sweeps_block(tid)
    assert "进行中的 AutoSearch" in block
    assert "sw_run" in block and "RUNNING" in block
    assert "sw_done" not in block        # COMPLETED is not "in flight"
    assert "sw_abort" not in block       # ABORTED belongs to the failures block

    # the ABORTED one surfaces in the unresolved-failures digest instead
    failures = await adapter.build_unresolved_failures_block(tid)
    assert "sw_abort" in failures and "ABORTED" in failures
    assert "sw_run" not in failures      # RUNNING is not a failure


@pytest.mark.asyncio
async def test_active_sweeps_block_empty_when_none(
    adapter: AgentAdapter, store: JobStore,
) -> None:
    from topdown_agent.runtime.experimentalist.store import ExperimentalistStore
    await seed_thread(store, "t-q")
    await ExperimentalistStore(store).insert_run(
        "sw_x", "{}", state="COMPLETED", thread_id="t-q")
    assert await adapter.build_active_sweeps_block("t-q") == ""


@pytest.mark.asyncio
async def test_recent_user_ops_block_is_bounded(
    adapter: AgentAdapter, store: JobStore,
) -> None:
    # The ops block must not let a long session's history pile up in context:
    # bounded by count (_OPS_BLOCK_LIMIT) and chars (_OPS_BLOCK_MAX_CHARS).
    from topdown_agent.runtime.user_ops_log import UserOpsLog
    log = UserOpsLog(store)
    tid = "t-ops"
    for i in range(40):
        await log.record(tid, "draft_edit", f"node-{i}", {"i": i, "pad": "x" * 80})
    block = await adapter.build_recent_user_ops_block(tid)
    # char-bounded
    assert len(block) <= adapter._OPS_BLOCK_MAX_CHARS + 200
    # newest kept (node-39 present, oldest node-0 absent)
    assert "node-39" in block
    assert "node-0\"" not in block and '"node-0"' not in block
    # overflow signalled
    assert "trimmed" in block


@pytest.mark.asyncio
async def test_aborted_sweep_shows_stop_reason_from_results_json(
    adapter: AgentAdapter, store: JobStore, tmp_path: Path,
) -> None:
    # An ABORTED run's stop_reason lives in {outputs_dir}/results.json — the
    # digest must read and surface it inline (not just the comparability flag).
    import json
    from topdown_agent.runtime.experimentalist.store import ExperimentalistStore
    out = tmp_path / "sw_run_dir"
    out.mkdir()
    (out / "results.json").write_text(
        json.dumps({"stop_reason": "no_gain_for_3_cycles"}), encoding="utf-8")
    await seed_thread(store, "t-sr")
    await ExperimentalistStore(store).insert_run(
        "sw_aborted", "{}", state="ABORTED", thread_id="t-sr", outputs_dir=str(out))

    block = await adapter.build_unresolved_failures_block("t-sr")
    assert "sw_aborted" in block
    assert "no_gain_for_3_cycles" in block          # real stop_reason inlined
    # cached by run_id: second read is identical (and didn't re-read the file)
    assert adapter._sweep_stop_reason_cache["sw_aborted"] == "no_gain_for_3_cycles"


# ── AG-4 (PF-55): a restart-interrupted (LOST) step stays on the agent's page ──

def _n(nid: str, tool: str, status: str, t: str, **kw) -> NodeFact:
    return NodeFact(node_id=nid, root_id="r1", parent_node_id=None, job_group_id=None,
                    tool=tool, status=status, submitted_at=f"2026-04-20T{t}Z", **kw)


async def _seed2(store: JobStore, tid: str, *nodes: NodeFact) -> None:
    await seed_thread(store, tid)
    await store.ensure_lineage_root("r1", "/d/a.raw", thread_id=tid)
    for n in nodes:
        await store.insert_node(n)


def _lost(nid="lost0001", t="10:00:00"):
    return _n(nid, "maxquant", "FAILED", t, error_code="LOST",
              error_message="backend restarted",
              metadata={"workflow_step_id": "search", "tab_id": "tab-1"})


@pytest.mark.asyncio
async def test_lost_step_stays_listed_after_it_is_superseded(adapter, store) -> None:
    await _seed2(store, "t1", _lost(),
                _n("redo0002", "maxquant", "COMPLETED", "11:00:00",
                   metadata={"workflow_step_id": "search", "forked_from": "lost0001"}))
    block = await adapter.build_unresolved_failures_block("t1")
    assert "lost0001"[:8] in block and "maxquant" in block
    assert "重启" in block and "最终回复" in block and "产物" in block
    assert "redo0002"[:8] in block and "已接替" in block


@pytest.mark.asyncio
async def test_lost_step_unhandled_is_marked_so(adapter, store) -> None:
    await _seed2(store, "t2", _lost())
    block = await adapter.build_unresolved_failures_block("t2")
    assert "lost0001" in block and "最终回复" in block and "尚未" in block


@pytest.mark.asyncio
async def test_disclosed_interruption_is_not_listed_again(adapter, store) -> None:
    await _seed2(store, "t3", _lost(),
                 _n("redo0002", "maxquant", "COMPLETED", "11:00:00",
                    metadata={"workflow_step_id": "search", "forked_from": "lost0001"}))
    assert "lost0001" in await adapter.build_unresolved_failures_block("t3")
    assert await adapter.build_unresolved_failures_block("t3", disclosed={"lost0001"}) == ""
    assert adapter._listed_interruptions["t3"] == []


@pytest.mark.asyncio
async def test_continue_turn_still_lists_until_a_reply_closes_it(adapter, store) -> None:
    """The user says 'continue' after the restart: no reply has shown the
    interruption yet, so the next turn lists it again; once a reply closes a
    turn that listed it, it is gone. A turn with no reply text records nothing."""
    from langchain_core.messages import AIMessage
    from topdown_agent.agent import graph as g
    await _seed2(store, "t3b", _lost())
    ledger: set = set()
    await adapter.build_unresolved_failures_block("t3b", disclosed=ledger)
    listed = list(adapter._listed_interruptions["t3b"])
    assert listed == ["lost0001"]                                     # full ids, not prefixes
    ctx = {}
    assert g._ledger_update({}, ctx, listed, AIMessage(content="  ")) == {}   # no reply: not disclosed
    upd = g._ledger_update({}, ctx, listed, AIMessage(content="已中断并重跑"))
    assert upd["context"]["disclosed_interruptions"] == ["lost0001"]
    # 'continue' before any reply: ledger unchanged, still listed
    assert "lost0001" in await adapter.build_unresolved_failures_block("t3b", disclosed=ledger)
    # after the closing reply: gone
    after = await adapter.build_unresolved_failures_block(
        "t3b", disclosed=set(upd["context"]["disclosed_interruptions"]))
    assert "被重启中断" not in after and "最终回复" not in after   # (the plain failure digest may remain)
    # a thread older than the ledger (no key at all) lists everything
    assert "lost0001" in await adapter.build_unresolved_failures_block("t3b", disclosed=set())


@pytest.mark.asyncio
async def test_no_step_id_does_not_make_unrelated_success_a_successor(adapter, store) -> None:
    await _seed2(store, "t3c",
                 _n("lost0001", "maxquant", "FAILED", "10:00:00", error_code="LOST"),
                 _n("unrel007", "maxquant", "COMPLETED", "11:00:00"))
    block = await adapter.build_unresolved_failures_block("t3c")
    assert "unrel007" not in block and "尚未接替" in block


@pytest.mark.asyncio
async def test_retry_chain_keeps_the_failed_middle_step(adapter, store) -> None:
    await _seed2(store, "t4", _lost(),
                _n("retry003", "maxquant", "FAILED", "10:30:00", error_code="X",
                   metadata={"workflow_step_id": "search", "tab_id": "tab-1"}),
                _n("again004", "maxquant", "COMPLETED", "11:00:00",
                   metadata={"workflow_step_id": "search", "tab_id": "tab-1"}))
    block = await adapter.build_unresolved_failures_block("t4")
    assert "retry003" in block and "again004" in block and "已接替" in block
    assert "尚未接替" not in block


@pytest.mark.asyncio
async def test_retry_that_failed_last_is_not_superseded(adapter, store) -> None:
    await _seed2(store, "t5", _lost(),
                _n("retry003", "maxquant", "COMPLETED", "10:30:00",
                   metadata={"workflow_step_id": "search", "tab_id": "tab-1"}),
                _n("again004", "maxquant", "FAILED", "11:00:00", error_code="X",
                   metadata={"workflow_step_id": "search", "tab_id": "tab-1"}))
    block = await adapter.build_unresolved_failures_block("t5")
    assert "尚未" in block


@pytest.mark.asyncio
async def test_unrelated_branch_success_is_not_the_successor(adapter, store) -> None:
    await _seed2(store, "t6", _lost(),
                _n("other005", "topfd", "COMPLETED", "10:10:00",
                   metadata={"workflow_step_id": "convert"}),
                _n("same0006", "maxquant", "COMPLETED", "10:20:00",
                   metadata={"workflow_step_id": "other-step"}))
    block = await adapter.build_unresolved_failures_block("t6")
    assert "other005" not in block and "same0006" not in block and "尚未" in block


@pytest.mark.asyncio
async def test_a_bad_record_does_not_hide_the_others(adapter, store) -> None:
    await _seed2(store, "t7",
                _n("bad00007", "maxquant", "FAILED", "09:00:00", error_code="LOST").__class__(
                    node_id="bad00007", root_id="r1", parent_node_id=None, job_group_id=None,
                    tool="maxquant", status="FAILED", error_code="LOST", submitted_at="garbage"),
                _lost())
    block = await adapter.build_unresolved_failures_block("t7")
    assert "lost0001" in block


@pytest.mark.asyncio
async def test_unresolved_lost_is_listed_once(adapter, store) -> None:
    await _seed2(store, "t8", _lost())
    block = await adapter.build_unresolved_failures_block("t8")
    assert block.count("lost0001") == 1


@pytest.mark.asyncio
async def test_ordinary_resolved_failure_gets_no_interruption_note(adapter, store) -> None:
    await _seed2(store, "t9",
                _n("bad", "topfd", "FAILED", "10:00:00", error_code="RUNTIME_ERROR", error_message="x"),
                _n("ok", "topfd", "COMPLETED", "11:00:00", metadata={"forked_from": "bad"}))
    assert await adapter.build_unresolved_failures_block("t9") == ""


def test_blank_text_blocks_are_not_a_reply() -> None:
    from langchain_core.messages import AIMessage
    from topdown_agent.agent import graph as g
    for content in ([{"type": "text", "text": ""}], [{"type": "text", "text": " "}, ""], [], None):
        assert g._ledger_update({}, {}, ["x"], AIMessage(content=content or "")) == {}
    ok = g._ledger_update({}, {"disclosed_interruptions": ["a"]}, ["x"],
                          AIMessage(content=[{"type": "text", "text": "已交代"}]))
    assert ok["context"]["disclosed_interruptions"] == ["a", "x"]      # union, nothing dropped


@pytest.mark.asyncio
async def test_long_lists_are_shown_earliest_first_and_all_get_recorded(
    adapter, store, monkeypatch,
) -> None:
    """More interruptions than the budget (and lines cut short): each turn shows
    the earliest not yet disclosed, records exactly those ids, none starves."""
    from topdown_agent.agent import adapter as am
    monkeypatch.setattr(am, "FAILURE_LINES_MAX", 3)
    monkeypatch.setattr(am, "FAILURE_LINE_CHARS", 30)
    await _seed2(store, "t-starve", *[
        _n(f"lost{i:04d}", "maxquant", "FAILED", f"10:0{i}:00", error_code="LOST",
           metadata={"workflow_step_id": f"s{i}"}) for i in range(1, 7)])
    ledger: set[str] = set()
    order: list[str] = []
    for _ in range(4):
        await adapter.build_unresolved_failures_block("t-starve", disclosed=ledger)
        shown = adapter._listed_interruptions["t-starve"]
        order += [i for i in shown if i not in ledger]
        ledger |= set(shown)
    assert order == [f"lost{i:04d}" for i in range(1, 7)]               # earliest first, all six
