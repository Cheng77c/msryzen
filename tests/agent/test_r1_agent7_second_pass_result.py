"""R1-AGENT7 fix1：第二趟结束后，run_workflow 的结果按最新一趟汇总。

dp-batch-failure（A100）：排除 Trt_2 后运行已 COMPLETED，结果却把旧的 FAILED 节点算进去，
agent 于是写「仍以失败结束」。被决策排除的样本列为已排除、不算失败；第一趟失败、之后重试成功的算成功。"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from topdown_agent.runtime.models import NodeFact
from tests.runtime.test_group_cancel_and_tables import env  # noqa: F401
from tests.runtime.test_p3a4_adapter import _final, _ref, _running, _stub_second_pass
from tests.agent.test_run_workflow import adapter  # noqa: F401
from tests.helpers.state import seed_thread

TH = "t-test"

CFG = {"configurable": {"thread_id": "th"}}


async def _nodes(env, group: str) -> None:
    store = env["store"]
    await seed_thread(store, TH)
    await store.ensure_lineage_root("r1", "/f.raw", thread_id=TH)
    for nid, key, status in (("n-a", "A", "COMPLETED"), ("n-b", "B", "FAILED")):
        await store.insert_node(NodeFact(
            node_id=nid, root_id="r1", parent_node_id=None, job_group_id=group, tool="msconvert",
            params={}, status=status, error_code="OUTPUT_VALIDATION_FAILED" if status == "FAILED" else None,
            metadata={"sample_key": key, "workflow_step_id": f"convert[{key}]"}))


@pytest.mark.asyncio
async def test_a_run_finished_after_exclusion_is_completed_and_names_the_left_out_sample(
    env, monkeypatch,
) -> None:
    from topdown_agent.agent.tools.run_workflow import build_run_workflow_tools
    run_id = await _running(env)
    await _nodes(env, "g-ad")
    await env["adapter"]._stop_for_decision(run_id, _ref("g-ad", fail=True), True)

    async def ok(kw):
        return _ref("g-ad", fail=False)
    _stub_second_pass(env, monkeypatch, ok)
    (t,) = build_run_workflow_tools(env["adapter"])
    out = json.loads(await t.coroutine(
        action="exclude_and_continue", id="g-ad", exclude=["B"], config=CFG))
    assert (await _final(env["store"], "g-ad"))["state"] == "COMPLETED"
    assert out["status"] == "COMPLETED" and out["ok"] is True, out
    assert out["data"]["excluded_samples"] == ["B"]
    assert "excluded, not failures): B" in out["message"]


def _latest_pass_view(*a):
    from topdown_agent.agent.tools.run_workflow import _latest_pass_view as f
    return f(*a)


def _n(nid, key, status, at, step=None):
    return SimpleNamespace(node_id=nid, status=status, submitted_at=at,
                           metadata={"sample_key": key, "workflow_step_id": step or f"convert[{key}]"})


def _s(nid, label, status):
    return {"step_id": label, "node_id": nid, "status": status, "error": None, "tool": "msconvert",
            "output_files": []}


def test_view_drops_the_excluded_samples_nodes_steps_and_failed_at() -> None:
    nodes = [_n("a", "A", "COMPLETED", "1"), _n("b", "B", "FAILED", "2")]
    steps = [_s("a", "convert[A]", "COMPLETED"), _s("b", "convert[B]", "FAILED")]
    kept, st, failed_at, left = _latest_pass_view(nodes, steps, "convert[B]", {"B"})
    assert [n.node_id for n in kept] == ["a"] and [s["node_id"] for s in st] == ["a"]
    assert failed_at is None and left == ["B"]


def test_view_counts_a_shard_retried_to_success_by_its_newest_node() -> None:
    nodes = [_n("b1", "B", "FAILED", "2"), _n("b2", "B", "COMPLETED", "3"), _n("a", "A", "COMPLETED", "1")]
    kept, _st, _fa, left = _latest_pass_view(nodes, [], None, {"Z"})
    assert sorted(n.node_id for n in kept) == ["a", "b2"] and left == []


def test_view_keeps_a_real_failure_of_a_sample_that_was_not_excluded() -> None:
    nodes = [_n("a", "A", "FAILED", "1"), _n("b", "B", "FAILED", "2")]
    steps = [_s("a", "convert[A]", "FAILED"), _s("b", "convert[B]", "FAILED")]
    kept, st, failed_at, left = _latest_pass_view(nodes, steps, "convert[A]", {"B"})
    assert [n.node_id for n in kept] == ["a"] and failed_at == "convert[A]" and left == ["B"]


async def _node(store, nid, key, status, group="g-ad"):
    await store.insert_node(NodeFact(
        node_id=nid, root_id="r1", parent_node_id=None, job_group_id=group, tool="msconvert",
        params={}, status=status, error_code="OUTPUT_VALIDATION_FAILED" if status == "FAILED" else None,
        metadata={"sample_key": key, "workflow_step_id": f"convert[{key}]"}))


@pytest.mark.asyncio
async def test_a_run_finished_after_retry_only_is_completed_by_the_newest_node(env, monkeypatch) -> None:
    """Review FABLE-1 #1：只重试失败样本时没有排除集，第一趟的 FAILED 节点仍在运行组里；
    第二趟给 B 插入了新的 COMPLETED 节点，结果要按最新节点汇总。"""
    from topdown_agent.agent.tools.run_workflow import build_run_workflow_tools
    run_id = await _running(env)
    await seed_thread(env["store"], TH)
    await env["store"].ensure_lineage_root("r1", "/f.raw", thread_id=TH)
    await _node(env["store"], "n-a", "A", "COMPLETED")
    await _node(env["store"], "n-b", "B", "FAILED")
    await env["adapter"]._stop_for_decision(run_id, _ref("g-ad", fail=True), True)

    async def ok(kw):
        await _node(env["store"], "n-b2", "B", "COMPLETED")
        return _ref("g-ad", fail=False)
    _stub_second_pass(env, monkeypatch, ok)
    (t,) = build_run_workflow_tools(env["adapter"])
    out = json.loads(await t.coroutine(action="retry_failed", id="g-ad", config=CFG))
    assert (await _final(env["store"], "g-ad"))["state"] == "COMPLETED"
    assert out["status"] == "COMPLETED" and out["ok"] is True, out["message"][:300]
    assert "excluded_samples" not in out["data"]


# ── P4-INTEGRATE (MERGE.md point 3): a multi-tab batch sums each tab up by its latest pass ─────

@pytest.fixture
def raw(tmp_path):
    p = tmp_path / "a.raw"
    p.write_text("x")
    return str(p)


@pytest.mark.asyncio
async def test_a_batch_sums_each_tab_by_its_latest_pass(adapter, monkeypatch, raw) -> None:
    """B3's tab_ids start reports through the same ``_finished`` as a single start: the tab whose
    failed sample was excluded in a later pass is COMPLETED (and names the left-out sample); the
    tab whose other sample really failed stays FAILED. One batch, two different summaries."""
    import asyncio

    from topdown_agent.agent import run_wake
    from tests.agent.test_run_workflow import _run
    from tests.agent.test_run_workflow_multitab import _Submits, _variants

    a, b = await _variants(adapter, 2)
    finish = asyncio.Event()
    _Submits(adapter, monkeypatch, finish=finish)
    monkeypatch.setattr(run_wake, "available", lambda: False)
    nodes = {   # group -> nodes: tab a lost B (excluded later), tab b lost A (not excluded)
        "grp-1": [_n("a1", "A", "COMPLETED", "1"), _n("b1", "B", "FAILED", "2")],
        "grp-2": [_n("a2", "A", "FAILED", "1"), _n("b2", "B", "COMPLETED", "2")],
    }

    async def query_job_group(job_id):
        return nodes[job_id]

    async def get_run(job_group_id=None, **kw):
        return {"run_id": f"run-{job_group_id}", "state": "COMPLETED"}

    async def get_decisions(run_id):
        return [{"kind": "decided", "pass_no": 1, "payload": {"exclude": ["B"]}}]
    monkeypatch.setattr(adapter, "query_job_group", query_job_group)
    store = adapter._jm._store
    monkeypatch.setattr(store, "get_run", get_run)
    monkeypatch.setattr(store, "get_decisions", get_decisions)

    finish.set()
    out = await _run(adapter, action="start", tab_ids=[a, b], datasets=[raw], wait=True)
    runs = {r["tab_id"]: r for r in out["data"]["runs"]}
    assert set(runs) == {a, b}, out
    assert runs[a]["status"] == "COMPLETED", runs[a]
    assert runs[b]["status"] == "FAILED", runs[b]
