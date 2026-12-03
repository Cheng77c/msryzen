"""Agent-level tests for the P4 (dual-panel sync) additions.

Covers:
  - submit_dag tool (one-shot ephemeral DAG): happy path, invalid DAG,
    idempotency key.
  - update_draft_dag tool: writes snapshot via adapter, panel validation.
  - JobStore.save/get/delete/gc draft_dag_snapshots.

Mirrors the style of tests/agent/test_workflow_tools.py — adapter
constructed with a MagicMock JobManager, store backed by a real tmp DB.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import build_agent_tools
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
    svc.locate = lambda spec: ("/bin/true", None)   # the product asks ToolService.locate (tool_status)
    return AgentAdapter(jm, svc, tmp_path / "ws")


def _find(tools: list, name: str):
    for t in tools:
        if t.name == name:
            return t
    raise AssertionError(f"tool {name!r} not found")


def _parse(s: str) -> dict:
    return json.loads(s)


# ── JobStore: draft_dag_snapshots ────────────────────────────────────────────


class TestStoreSnapshots:
    @pytest.mark.asyncio
    async def test_save_get_roundtrip(self, store: JobStore) -> None:
        await store.save_draft_dag_snapshot(
            thread_id="t1", panel="bottom-up",
            dag={"steps": [{"step_id": "a", "tool": "msfragger-closed"}],
                 "edges": [], "source": "user"},
        )
        got = await store.get_draft_dag_snapshot("t1", "bottom-up")
        assert got is not None
        assert got["steps"][0]["tool"] == "msfragger-closed"
        assert "updated_at" in got

    @pytest.mark.asyncio
    async def test_upsert_overwrites(self, store: JobStore) -> None:
        await store.save_draft_dag_snapshot("t1", "top-down",
            {"steps": [{"step_id": "a", "tool": "msconvert"}], "edges": []})
        await store.save_draft_dag_snapshot("t1", "top-down",
            {"steps": [{"step_id": "a", "tool": "msconvert"},
                       {"step_id": "b", "tool": "topfd"}], "edges": []})
        got = await store.get_draft_dag_snapshot("t1", "top-down")
        assert len(got["steps"]) == 2

    @pytest.mark.asyncio
    async def test_delete(self, store: JobStore) -> None:
        await store.save_draft_dag_snapshot("t1", "top-down", {"steps": [], "edges": []})
        assert await store.delete_draft_dag_snapshot("t1", "top-down") is True
        assert await store.get_draft_dag_snapshot("t1", "top-down") is None
        # Second delete is a no-op
        assert await store.delete_draft_dag_snapshot("t1", "top-down") is False

    @pytest.mark.asyncio
    async def test_invalid_panel_rejected(self, store: JobStore) -> None:
        with pytest.raises(ValueError, match="panel must be"):
            await store.save_draft_dag_snapshot("t1", "left", {"steps": [], "edges": []})


class TestOneShotRunHistoryFinalization:
    @pytest.mark.asyncio
    async def test_background_crash_marks_run_submit_failed(
        self, adapter: AgentAdapter, store: JobStore, monkeypatch,
    ) -> None:
        await seed_thread(store, "t-fail")
        template = MagicMock()
        template.steps = []
        template.edges = []
        monkeypatch.setattr(
            "topdown_agent.templates.loader.validate",
            lambda dag_dict, origin="user", specs=None: template,
        )

        async def crash(*args, **kwargs):
            raise RuntimeError("workflow crashed")

        monkeypatch.setattr(
            "topdown_agent.runtime.dag_runner.submit_workflow", crash,
        )
        fake_thread_store = MagicMock()
        fake_thread_store.initialize = AsyncMock(return_value=None)
        monkeypatch.setattr(
            "topdown_agent.runtime.state_db.get_thread_store",
            lambda: fake_thread_store,
        )
        adapter._alloc_output_dir = AsyncMock(return_value="/tmp/out")  # type: ignore[method-assign]

        _, task = await adapter.submit_dag_oneshot(
            steps=[{"step_id": "a", "tool": "msconvert"}],
            edges=[], raw_paths=[], fasta_path=None, overrides=None,
            idempotency_key=None, thread_id="t-fail", panel="bottom-up",
            tab_id="tab-fail",
        )
        with pytest.raises(RuntimeError, match="workflow crashed"):
            await task

        runs = await store.list_tab_runs(
            thread_id="t-fail", panel="bottom-up", tab_id="tab-fail",
        )
        assert runs[0]["aggregate_status"] == "SUBMIT_FAILED"
        assert runs[0]["finished_at"] is not None
class TestTabDatasetsCarryAcrossReruns:
    """页签上的数据集就是这次运行的输入——序列库也是其中之一。

    它不在 `raw_paths` 里（提交时单独走 `fasta_path`），于是「跑这个页签，不另外
    指定数据」这条路只补回了谱图，库被悄悄丢掉；反过来，agent 带着库跑完之后，
    库只记在这次运行上、没落到页签，工作台顶栏就在这次运行正跑着的时候报
    「缺 1 个数据集」。
    """

    @staticmethod
    async def _tab(store: JobStore, tid: str, tab_id: str, **datasets) -> None:
        await store.save_draft_dag_snapshot(tid, "bottom-up", {
            "schema_version": 2,
            "active_tab_id": tab_id,
            "tabs": [{
                "tab_id": tab_id, "title": "t",
                "steps": [{"step_id": "search", "tool": "msfragger-closed",
                           "params": {}}],
                "edges": [],
                **datasets,
            }],
        })

    @pytest.mark.asyncio
    async def test_a_rerun_without_datasets_keeps_the_tabs_database(
        self, adapter: AgentAdapter, store: JobStore, monkeypatch,
    ) -> None:
        tid, tab_id = "thr-db", "tab-db"
        root = await seed_thread(store, tid)
        raw, fasta = root / "a.mzML", root / "target_decoy.fasta"
        raw.write_text("<mzML></mzML>")
        fasta.write_text(">p\nMSEQ\n")
        await self._tab(store, tid, tab_id, raw_paths=[str(raw)],
                        fasta_path=str(fasta))
        TestOneshotForwardResume._patch_capture(monkeypatch)
        adapter._alloc_output_dir = AsyncMock(return_value="/tmp/out")  # type: ignore[method-assign]

        _ref, task = await adapter.submit_dag_oneshot(
            steps=[], edges=[], raw_paths=[], fasta_path=None, overrides=None,
            idempotency_key=None, thread_id=tid, panel="bottom-up", tab_id=tab_id,
        )
        await task

        runs = await store.list_tab_runs(
            thread_id=tid, panel="bottom-up", tab_id=tab_id)
        assert runs[0]["metadata"]["raw_paths"] == [str(raw)]
        assert runs[0]["metadata"]["fasta_path"] == str(fasta)

    @pytest.mark.asyncio
    async def test_a_run_that_named_a_database_puts_it_on_the_tab(
        self, adapter: AgentAdapter, store: JobStore, monkeypatch,
    ) -> None:
        tid, tab_id = "thr-db2", "tab-db2"
        root = await seed_thread(store, tid)
        raw, fasta = root / "a.mzML", root / "target_decoy.fasta"
        raw.write_text("<mzML></mzML>")
        fasta.write_text(">p\nMSEQ\n")
        await self._tab(store, tid, tab_id, raw_paths=[str(raw)])
        TestOneshotForwardResume._patch_capture(monkeypatch)
        adapter._alloc_output_dir = AsyncMock(return_value="/tmp/out")  # type: ignore[method-assign]

        _ref, task = await adapter.submit_dag_oneshot(
            steps=[], edges=[], raw_paths=[str(raw)],
            fasta_path=str(fasta), overrides=None,
            idempotency_key=None, thread_id=tid, panel="bottom-up", tab_id=tab_id,
        )
        await task

        from topdown_agent.runtime.dag_normaliser import normalise_draft_dag
        snap = normalise_draft_dag(
            await store.get_draft_dag_snapshot(tid, "bottom-up"))
        tab = next(t for t in snap["tabs"] if t.get("tab_id") == tab_id)
        assert tab["fasta_path"] == str(fasta)
        assert list(tab["raw_paths"]) == [str(raw)]


async def _tab_raw_paths(adapter: AgentAdapter, thread_id: str, tab_id: str) -> list:
    """Read a tab's persisted raw_paths back from the draft snapshot."""
    from topdown_agent.runtime.dag_normaliser import normalise_draft_dag
    snap = normalise_draft_dag(
        await adapter._jm._store.get_draft_dag_snapshot(thread_id, "bottom-up")
    )
    tab = next(t for t in snap["tabs"] if t.get("tab_id") == tab_id)
    return list(tab.get("raw_paths") or [])


async def _seed_tab(adapter: AgentAdapter, thread_id: str, steps: list[dict],
                    raw_paths: list[str] | None = None) -> str:
    """One bottom-up tab written through the store; returns its tab_id."""
    tab_id = f"tab-{thread_id}"
    tab = {"tab_id": tab_id, "title": "t", "origin": "agent", "steps": steps, "edges": [],
           "positions": {}, "runs": [], "selection": []}
    if raw_paths is not None:
        tab["raw_paths"] = raw_paths
    await adapter._jm._store.save_draft_dag_snapshot(
        thread_id, "bottom-up", {"schema_version": 2, "active_tab_id": tab_id, "tabs": [tab]})
    return tab_id


class TestTabRawPaths:
    @pytest.mark.asyncio
    async def test_set_tab_raw_paths_primitive(self, adapter: AgentAdapter) -> None:
        tab_id = await _seed_tab(adapter, "t-rp3", [{"step_id": "convert", "tool": "msconvert"}])
        ok = await adapter.set_tab_raw_paths(
            thread_id="t-rp3", panel="bottom-up",
            tab_id=tab_id, raw_paths=["/data/b.raw"],
        )
        assert ok is True
        assert await _tab_raw_paths(adapter, "t-rp3", tab_id) == ["/data/b.raw"]
        # steps untouched by the dataset-only patch
        from topdown_agent.runtime.dag_normaliser import normalise_draft_dag
        snap = normalise_draft_dag(
            await adapter._jm._store.get_draft_dag_snapshot("t-rp3", "bottom-up")
        )
        tab = next(t for t in snap["tabs"] if t.get("tab_id") == tab_id)
        assert [s["tool"] for s in tab["steps"]] == ["msconvert"]

    @pytest.mark.asyncio
    async def test_set_tab_raw_paths_patches_the_database_on_its_own(
        self, adapter: AgentAdapter,
    ) -> None:
        """库是页签的数据集之一。只传库时谱图保持原样——否则「这次运行只带了库」
        会把页签上的谱图清空。"""
        from topdown_agent.runtime.dag_normaliser import normalise_draft_dag

        tab_id = await _seed_tab(adapter, "t-rp5", [{"step_id": "search", "tool": "msfragger-closed"}], raw_paths=["/data/a.mzML"])

        ok = await adapter.set_tab_raw_paths(
            thread_id="t-rp5", panel="bottom-up", tab_id=tab_id,
            fasta_path="/db/target_decoy.fasta",
        )

        assert ok is True
        snap = normalise_draft_dag(
            await adapter._jm._store.get_draft_dag_snapshot("t-rp5", "bottom-up")
        )
        tab = next(t for t in snap["tabs"] if t.get("tab_id") == tab_id)
        assert tab["fasta_path"] == "/db/target_decoy.fasta"
        assert list(tab.get("raw_paths") or []) == ["/data/a.mzML"]

    @pytest.mark.asyncio
    async def test_set_tab_raw_paths_missing_tab_returns_false(self, adapter: AgentAdapter) -> None:
        await _seed_tab(adapter, "t-rp4", [{"step_id": "a", "tool": "msconvert"}])
        assert await adapter.set_tab_raw_paths(
            thread_id="t-rp4", panel="bottom-up",
            tab_id="nonexistent", raw_paths=["/x.raw"],
        ) is False
class TestOneshotForwardResume:
    """submit_dag_oneshot(target_step_id, scope) runs {target+descendants}
    (forward) or {target} (single) and keeps the upstream steps they read from
    in the graph as *reused*, with their latest COMPLETED (or pinned) products —
    exercising the REAL method (validate + submit_workflow are stubbed to
    capture the submitted DAG + what is reused).
    """

    @staticmethod
    async def _setup_tab_with_completed_A(store: JobStore, tid: str, tab_id: str):
        """Persist a 3-step canvas tab (A→B→C) and a COMPLETED A node."""
        from topdown_agent.runtime.models import NodeFact

        dag = {
            "schema_version": 2,
            "active_tab_id": tab_id,
            "tabs": [{
                "tab_id": tab_id,
                "title": "t",
                "steps": [
                    {"step_id": "A", "tool": "msconvert", "params": {}},
                    {"step_id": "B", "tool": "topfd", "params": {}},
                    {"step_id": "C", "tool": "toppic", "params": {}},
                ],
                "edges": [
                    {"from": "A", "to": "B"},
                    {"from": "B", "to": "C"},
                ],
            }],
        }
        await store.save_draft_dag_snapshot(tid, "bottom-up", dag)

        # COMPLETED A node tagged with workflow_step_id + tab_id so
        # list_latest_nodes_by_tab picks it up via the metadata.tab_id link.
        root_id = "root-A"
        await seed_thread(store, tid)
        await store.ensure_lineage_root(root_id, "/raw/x.raw", thread_id=tid)
        await store.insert_node(NodeFact(
            node_id="nodeA",
            root_id=root_id,
            parent_node_id=None,
            job_group_id=None,
            tool="msconvert",
            status="COMPLETED",
            output_files=["/out/A.pin"],
            metadata={"workflow_step_id": "A", "tab_id": tab_id},
        ))

    @staticmethod
    def _patch_capture(monkeypatch):
        """Stub loader.validate + dag_runner.submit_workflow to capture args.

        Returns a dict that, after the run, holds the submitted dag_dict and the
        reused steps passed to submit_workflow.
        """
        captured: dict = {}

        def _fake_validate(dag_dict, origin="user", specs=None):
            captured["dag_dict"] = dag_dict
            tmpl = MagicMock()
            tmpl.steps = []
            tmpl.edges = list(dag_dict.get("edges", []))
            return tmpl

        async def _fake_submit_workflow(*args, **kwargs):
            captured["reused"] = kwargs.get("reused")
            ref = MagicMock()
            ref.failed_at = None
            ref.steps = []
            return ref

        monkeypatch.setattr(
            "topdown_agent.templates.loader.validate", _fake_validate,
        )
        monkeypatch.setattr(
            "topdown_agent.runtime.dag_runner.submit_workflow",
            _fake_submit_workflow,
        )
        return captured

    @pytest.mark.asyncio
    async def test_oneshot_forward_from_step_reuses_the_upstream(
        self, adapter: AgentAdapter, store: JobStore, monkeypatch,
    ) -> None:
        """P14: pruning A away also cut A→B and every binding to A, so B bound
        nothing. A stays, reused, and B reads it through the ordinary rules."""
        tid, tab_id = "thr-fwd", "tab-fwd"
        await seed_thread(store, tid)
        await self._setup_tab_with_completed_A(store, tid, tab_id)
        captured = self._patch_capture(monkeypatch)

        _ref, task = await adapter.submit_dag_oneshot(
            steps=[], edges=[], raw_paths=[], fasta_path=None, overrides=None,
            idempotency_key=None, thread_id=tid, panel="bottom-up",
            tab_id=tab_id, target_step_id="B", scope="forward",
        )
        await task

        step_ids = {s["step_id"] for s in captured["dag_dict"]["steps"]}
        assert step_ids == {"A", "B", "C"}
        assert {_edge_ends_t(e) for e in captured["dag_dict"]["edges"]} == {
            ("A", "B"), ("B", "C")}
        assert captured["reused"] == {"A": {
            "node_id": "nodeA", "source": "latest", "output_files": ["/out/A.pin"]}}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("c_status,reused", [("COMPLETED", True), ("FAILED", False)])
    async def test_a_fanned_out_upstream_is_reused_with_its_shards(
        self, adapter: AgentAdapter, store: JobStore, monkeypatch, c_status, reused,
    ) -> None:
        """A multi-file topfd records its runs as `A[a]`, `A[c]`; a rerun from
        the next step must still find them — and only when every run completed."""
        from topdown_agent.runtime.models import NodeFact
        tid, tab_id = "thr-shard", "tab-shard"
        await seed_thread(store, tid)
        await store.save_draft_dag_snapshot(tid, "bottom-up", {
            "schema_version": 2, "active_tab_id": tab_id,
            "tabs": [{"tab_id": tab_id, "title": "t",
                      "steps": [{"step_id": "A", "tool": "topfd", "params": {}},
                                {"step_id": "B", "tool": "toppic", "params": {}}],
                      "edges": [{"from": "A", "to": "B"}]}],
        })
        await store.ensure_lineage_root("root-s", "/raw/a.mzML", thread_id=tid)
        for key, status in (("a", "COMPLETED"), ("c", c_status)):
            await store.insert_node(NodeFact(
                node_id=f"node-{key}", root_id="root-s", parent_node_id=None,
                job_group_id="grp-s", tool="topfd", status=status,
                output_files=[f"/out/{key}_ms2.msalign"],
                metadata={"workflow_step_id": f"A[{key}]", "tab_id": tab_id},
            ))
        captured = self._patch_capture(monkeypatch)
        kwargs = dict(
            steps=[], edges=[], raw_paths=[], fasta_path=None, overrides=None,
            idempotency_key=None, thread_id=tid, panel="bottom-up",
            tab_id=tab_id, target_step_id="B", scope="forward",
        )
        if not reused:
            # A batch with a failed run is not handed on partial: the rerun is
            # refused and the upstream has to run again.
            with pytest.raises(ValueError, match="upstream A has no completed products"):
                await adapter.submit_dag_oneshot(**kwargs)
            return
        _ref, task = await adapter.submit_dag_oneshot(**kwargs)
        await task
        assert captured["reused"]["A"]["shards"] == {
            "a": {"node_id": "node-a", "output_files": ["/out/a_ms2.msalign"]},
            "c": {"node_id": "node-c", "output_files": ["/out/c_ms2.msalign"]}}

    @pytest.mark.asyncio
    async def test_reuse_takes_one_batch_and_refuses_a_partial_one(
        self, adapter: AgentAdapter, store: JobStore, monkeypatch,
    ) -> None:
        """Latest-per-label mixes runs ({a,b} then {a,c} leaves b from the old
        one), and a batch that ran on a partial upstream is not complete."""
        from topdown_agent.runtime.models import NodeFact
        tid, tab_id = "thr-batch", "tab-batch"
        await seed_thread(store, tid)
        await store.save_draft_dag_snapshot(tid, "bottom-up", {
            "schema_version": 2, "active_tab_id": tab_id,
            "tabs": [{"tab_id": tab_id, "title": "t",
                      "steps": [{"step_id": "A", "tool": "topfd", "params": {}},
                                {"step_id": "B", "tool": "toppic", "params": {}}],
                      "edges": [{"from": "A", "to": "B"}]}],
        })
        await store.ensure_lineage_root("root-b", "/raw/a.mzML", thread_id=tid)
        runs = [("old-a", "a", "g1", "2026-09-01T00:00:00+00:00"),
                ("old-b", "b", "g1", "2026-09-01T00:00:00+00:00"),
                ("new-a", "a", "g2", "2026-09-02T00:00:00+00:00"),
                ("new-c", "c", "g2", "2026-09-02T00:00:00+00:00")]
        for node_id, key, group, when in runs:
            await store.insert_node(NodeFact(
                node_id=node_id, root_id="root-b", parent_node_id=None,
                job_group_id=group, tool="topfd", status="COMPLETED",
                submitted_at=when, output_files=[f"/out/{node_id}.msalign"],
                metadata={"workflow_step_id": f"A[{key}]", "tab_id": tab_id},
            ))
        captured = self._patch_capture(monkeypatch)
        _ref, task = await adapter.submit_dag_oneshot(
            steps=[], edges=[], raw_paths=[], fasta_path=None, overrides=None,
            idempotency_key=None, thread_id=tid, panel="bottom-up",
            tab_id=tab_id, target_step_id="B", scope="forward",
        )
        await task
        assert set(captured["reused"]["A"]["shards"]) == {"a", "c"}

        await store.insert_node(NodeFact(
            node_id="newer-a", root_id="root-b", parent_node_id=None,
            job_group_id="g3", tool="topfd", status="COMPLETED",
            submitted_at="2026-09-03T00:00:00+00:00", output_files=["/out/x.msalign"],
            metadata={"workflow_step_id": "A[a]", "tab_id": tab_id, "partial_batch": True},
        ))
        with pytest.raises(ValueError, match="upstream A has no completed products"):
            await adapter.submit_dag_oneshot(
                steps=[], edges=[], raw_paths=[], fasta_path=None, overrides=None,
                idempotency_key=None, thread_id=tid, panel="bottom-up",
                tab_id=tab_id, target_step_id="B", scope="forward",
            )

    @pytest.mark.asyncio
    async def test_reuse_counts_the_shards_a_run_reused_from_an_earlier_one(
        self, adapter: AgentAdapter, store: JobStore, monkeypatch, tmp_path,
    ) -> None:
        """g1 converted a, b and failed c; g2 reused a, b and converted c. g2
        holds only the node for c — its run.json names the other two — so a
        rerun from B must hand on all three, not c alone."""
        from topdown_agent.runtime import run_records
        from topdown_agent.runtime.models import NodeFact
        tid, tab_id = "thr-reused", "tab-reused"
        await seed_thread(store, tid)
        await store.save_draft_dag_snapshot(tid, "bottom-up", {
            "schema_version": 2, "active_tab_id": tab_id,
            "tabs": [{"tab_id": tab_id, "title": "t",
                      "steps": [{"step_id": "A", "tool": "msconvert", "params": {}},
                                {"step_id": "B", "tool": "msfragger-closed", "params": {}}],
                      "edges": [{"from": "A", "to": "B"}]}],
        })
        await store.ensure_lineage_root("root-r", "/raw/a.raw", thread_id=tid)
        g2 = tmp_path / "wf__g2"
        for node_id, key, group, status, when in (
                ("g1-a", "a", "g1", "COMPLETED", "2026-09-01T00:00:01+00:00"),
                ("g1-b", "b", "g1", "COMPLETED", "2026-09-01T00:00:02+00:00"),
                ("g1-c", "c", "g1", "FAILED", "2026-09-01T00:00:03+00:00"),
                ("g2-c", "c", "g2", "COMPLETED", "2026-09-02T00:00:01+00:00")):
            await store.insert_node(NodeFact(
                node_id=node_id, root_id="root-r", parent_node_id=None,
                job_group_id=group, tool="msconvert", status=status, submitted_at=when,
                output_dir=str((g2 if group == "g2" else tmp_path / "wf__g1") / f"A__{key}"),
                output_files=[f"/out/{node_id}.mzML"],
                metadata={"workflow_step_id": f"A[{key}]", "tab_id": tab_id},
            ))
        run_records.write_run_manifest(g2, {"steps": [
            {"step_id": "A[a]", "status": "COMPLETED", "node_id": "g1-a", "reused": "x"},
            {"step_id": "A[b]", "status": "COMPLETED", "node_id": "g1-b", "reused": "x"},
            {"step_id": "A[c]", "status": "COMPLETED", "node_id": "g2-c"}]})
        captured = self._patch_capture(monkeypatch)
        _ref, task = await adapter.submit_dag_oneshot(
            steps=[], edges=[], raw_paths=[], fasta_path=None, overrides=None,
            idempotency_key=None, thread_id=tid, panel="bottom-up",
            tab_id=tab_id, target_step_id="B", scope="forward",
        )
        await task
        assert {k: v["node_id"] for k, v in captured["reused"]["A"]["shards"].items()} == {
            "a": "g1-a", "b": "g1-b", "c": "g2-c"}

    @pytest.mark.asyncio
    async def test_reuse_reads_the_whole_batch_when_runs_interleave(
        self, adapter: AgentAdapter, store: JobStore, monkeypatch,
    ) -> None:
        """Submitted g1:a, g2:a, g2:b, g1:b: latest-per-label is {g2:a, g1:b}.
        The newest run is g1, and its whole batch is {g1:a, g1:b}."""
        from topdown_agent.runtime.models import NodeFact
        tid, tab_id = "thr-interleave", "tab-interleave"
        await seed_thread(store, tid)
        await store.save_draft_dag_snapshot(tid, "bottom-up", {
            "schema_version": 2, "active_tab_id": tab_id,
            "tabs": [{"tab_id": tab_id, "title": "t",
                      "steps": [{"step_id": "A", "tool": "topfd", "params": {}},
                                {"step_id": "B", "tool": "toppic", "params": {}}],
                      "edges": [{"from": "A", "to": "B"}]}],
        })
        await store.ensure_lineage_root("root-i", "/raw/a.mzML", thread_id=tid)
        for node_id, key, group, when in (
                ("g1-a", "a", "g1", "2026-09-01T00:00:01+00:00"),
                ("g2-a", "a", "g2", "2026-09-01T00:00:02+00:00"),
                ("g2-b", "b", "g2", "2026-09-01T00:00:03+00:00"),
                ("g1-b", "b", "g1", "2026-09-01T00:00:04+00:00")):
            await store.insert_node(NodeFact(
                node_id=node_id, root_id="root-i", parent_node_id=None,
                job_group_id=group, tool="topfd", status="COMPLETED",
                submitted_at=when, output_files=[f"/out/{node_id}.msalign"],
                metadata={"workflow_step_id": f"A[{key}]", "tab_id": tab_id},
            ))
        captured = self._patch_capture(monkeypatch)
        _ref, task = await adapter.submit_dag_oneshot(
            steps=[], edges=[], raw_paths=[], fasta_path=None, overrides=None,
            idempotency_key=None, thread_id=tid, panel="bottom-up",
            tab_id=tab_id, target_step_id="B", scope="forward",
        )
        await task
        shards = captured["reused"]["A"]["shards"]
        assert {k: v["node_id"] for k, v in shards.items()} == {"a": "g1-a", "b": "g1-b"}

    @pytest.mark.asyncio
    async def test_oneshot_single_scope_runs_only_target(
        self, adapter: AgentAdapter, store: JobStore, monkeypatch,
    ) -> None:
        tid, tab_id = "thr-single", "tab-single"
        await seed_thread(store, tid)
        await self._setup_tab_with_completed_A(store, tid, tab_id)
        captured = self._patch_capture(monkeypatch)

        _ref, task = await adapter.submit_dag_oneshot(
            steps=[], edges=[], raw_paths=[], fasta_path=None, overrides=None,
            idempotency_key=None, thread_id=tid, panel="bottom-up",
            tab_id=tab_id, target_step_id="B", scope="single",
        )
        await task

        step_ids = {s["step_id"] for s in captured["dag_dict"]["steps"]}
        assert step_ids == {"A", "B"}            # C excluded under single; A reused
        assert captured["reused"] == {"A": {
            "node_id": "nodeA", "source": "latest", "output_files": ["/out/A.pin"]}}

    @pytest.mark.asyncio
    async def test_oneshot_forward_without_upstream_outputs_errors(
        self, adapter: AgentAdapter, store: JobStore, monkeypatch,
    ) -> None:
        # No COMPLETED upstream node persisted ⇒ Step 3b guard fires.
        tid, tab_id = "thr-noseed", "tab-noseed"
        dag = {
            "schema_version": 2,
            "active_tab_id": tab_id,
            "tabs": [{
                "tab_id": tab_id, "title": "t",
                "steps": [
                    {"step_id": "A", "tool": "msconvert", "params": {}},
                    {"step_id": "B", "tool": "topfd", "params": {}},
                ],
                "edges": [{"from": "A", "to": "B"}],
            }],
        }
        await store.save_draft_dag_snapshot(tid, "bottom-up", dag)
        self._patch_capture(monkeypatch)

        with pytest.raises(ValueError, match="cannot resume"):
            await adapter.submit_dag_oneshot(
                steps=[], edges=[], raw_paths=[], fasta_path=None,
                overrides=None, idempotency_key=None, thread_id=tid,
                panel="bottom-up", tab_id=tab_id, target_step_id="B",
                scope="forward",
            )

    @staticmethod
    async def _setup_tab_nothing_run(store: JobStore, tid: str, tab_id: str) -> None:
        """A 2-step canvas tab (A→B) with no execution node at all."""
        await store.save_draft_dag_snapshot(tid, "bottom-up", {
            "schema_version": 2,
            "active_tab_id": tab_id,
            "tabs": [{
                "tab_id": tab_id, "title": "t",
                "steps": [
                    {"step_id": "A", "tool": "msconvert", "params": {}},
                    {"step_id": "B", "tool": "topfd", "params": {}},
                ],
                "edges": [{"from": "A", "to": "B"}],
            }],
        })

    @pytest.mark.asyncio
    async def test_oneshot_to_target_keeps_the_ancestors_and_seeds_nothing(
        self, adapter: AgentAdapter, store: JobStore, monkeypatch,
    ) -> None:
        """`to_target` keeps {target + ancestors}, so the upstream steps really
        re-run — seeding them from a previous run would defeat the point."""
        tid, tab_id = "thr-totarget", "tab-totarget"
        await seed_thread(store, tid)
        await self._setup_tab_with_completed_A(store, tid, tab_id)
        captured = self._patch_capture(monkeypatch)

        _ref, task = await adapter.submit_dag_oneshot(
            steps=[], edges=[], raw_paths=[], fasta_path=None, overrides=None,
            idempotency_key=None, thread_id=tid, panel="bottom-up",
            tab_id=tab_id, target_step_id="B", scope="to_target",
        )
        await task

        step_ids = {s["step_id"] for s in captured["dag_dict"]["steps"]}
        assert step_ids == {"A", "B"}          # C, downstream of the target, is gone
        assert captured["reused"] == {}        # A runs; nothing reused

    @pytest.mark.asyncio
    async def test_oneshot_to_target_starts_even_though_upstream_never_ran(
        self, adapter: AgentAdapter, store: JobStore, monkeypatch,
    ) -> None:
        """The forward guard must not fire here: an ancestor with no finished
        product is exactly what `to_target` is for."""
        tid, tab_id = "thr-tt-fresh", "tab-tt-fresh"
        await seed_thread(store, tid)
        await self._setup_tab_nothing_run(store, tid, tab_id)
        captured = self._patch_capture(monkeypatch)

        _ref, task = await adapter.submit_dag_oneshot(
            steps=[], edges=[], raw_paths=[], fasta_path=None, overrides=None,
            idempotency_key=None, thread_id=tid, panel="bottom-up",
            tab_id=tab_id, target_step_id="B", scope="to_target",
        )
        await task

        assert {s["step_id"] for s in captured["dag_dict"]["steps"]} == {"A", "B"}
        assert captured["reused"] == {}

    @pytest.mark.asyncio
    async def test_oneshot_rejects_an_unknown_scope(
        self, adapter: AgentAdapter, store: JobStore, monkeypatch,
    ) -> None:
        """A misspelled scope used to fall through to forward and quietly run
        the wrong steps. It has to be refused."""
        tid, tab_id = "thr-badscope", "tab-badscope"
        await self._setup_tab_with_completed_A(store, tid, tab_id)
        self._patch_capture(monkeypatch)

        with pytest.raises(ValueError, match="scope"):
            await adapter.submit_dag_oneshot(
                steps=[], edges=[], raw_paths=[], fasta_path=None,
                overrides=None, idempotency_key=None, thread_id=tid,
                panel="bottom-up", tab_id=tab_id, target_step_id="B",
                scope="sideways",
            )

    @pytest.mark.asyncio
    async def test_seed_overrides_win_over_the_latest_completed_upstream(
        self, adapter: AgentAdapter, store: JobStore, monkeypatch,
    ) -> None:
        """Pinning a version means running against THAT run's products, not
        whichever upstream run happens to be newest."""
        tid, tab_id = "thr-pinned", "tab-pinned"
        await seed_thread(store, tid)
        await self._setup_tab_with_completed_A(store, tid, tab_id)
        captured = self._patch_capture(monkeypatch)

        _ref, task = await adapter.submit_dag_oneshot(
            steps=[], edges=[], raw_paths=[], fasta_path=None, overrides=None,
            idempotency_key=None, thread_id=tid, panel="bottom-up",
            tab_id=tab_id, target_step_id="B", scope="forward",
            seed_overrides={"B": ["/out/pinned.pin"]},
        )
        await task

        assert captured["reused"] == {"A": {
            "node_id": None, "source": "pinned", "output_files": ["/out/pinned.pin"]}}

    @pytest.mark.asyncio
    async def test_seed_overrides_satisfy_the_no_upstream_product_guard(
        self, adapter: AgentAdapter, store: JobStore, monkeypatch,
    ) -> None:
        """The pinned products ARE the upstream products, so supplying them
        must let the run start where auto-seeding would have refused."""
        tid, tab_id = "thr-pinned-fresh", "tab-pinned-fresh"
        await seed_thread(store, tid)
        await self._setup_tab_nothing_run(store, tid, tab_id)
        captured = self._patch_capture(monkeypatch)

        _ref, task = await adapter.submit_dag_oneshot(
            steps=[], edges=[], raw_paths=[], fasta_path=None, overrides=None,
            idempotency_key=None, thread_id=tid, panel="bottom-up",
            tab_id=tab_id, target_step_id="B", scope="forward",
            seed_overrides={"B": ["/out/pinned.pin"]},
        )
        await task

        assert captured["reused"] == {"A": {
            "node_id": None, "source": "pinned", "output_files": ["/out/pinned.pin"]}}

    @staticmethod
    async def _pin_B_to(store: JobStore, tid: str, tab_id: str, node_id: str) -> None:
        """The A→B→C tab with B pinned to ``node_id``."""
        await store.save_draft_dag_snapshot(tid, "bottom-up", {
            "schema_version": 2,
            "active_tab_id": tab_id,
            "tabs": [{
                "tab_id": tab_id, "title": "t",
                "steps": [
                    {"step_id": "A", "tool": "msconvert", "params": {}},
                    {"step_id": "B", "tool": "topfd", "params": {},
                     "pinned_run": {"node_id": node_id, "output_files": []}},
                    {"step_id": "C", "tool": "toppic", "params": {}},
                ],
                "edges": [{"from": "A", "to": "B"}, {"from": "B", "to": "C"}],
            }],
        })

    @pytest.mark.asyncio
    async def test_a_whole_graph_run_reuses_a_pinned_step(
        self, adapter: AgentAdapter, store: JobStore, monkeypatch,
    ) -> None:
        """P15: a pinned step was recomputed by a whole-graph run. It is reused,
        and A — which only feeds B — has nothing left to do."""
        tid, tab_id = "thr-pin-all", "tab-pin-all"
        await seed_thread(store, tid)
        await self._setup_tab_with_completed_A(store, tid, tab_id)
        await self._pin_B_to(store, tid, tab_id, "nodeA")
        captured = self._patch_capture(monkeypatch)

        _ref, task = await adapter.submit_dag_oneshot(
            steps=[], edges=[], raw_paths=[], fasta_path=None, overrides=None,
            idempotency_key=None, thread_id=tid, panel="bottom-up", tab_id=tab_id,
        )
        await task

        assert {s["step_id"] for s in captured["dag_dict"]["steps"]} == {"B", "C"}
        assert captured["reused"] == {"B": {
            "node_id": "nodeA", "source": "pinned", "output_files": ["/out/A.pin"]}}

    @pytest.mark.asyncio
    async def test_a_pin_on_a_run_that_never_completed_is_refused(
        self, adapter: AgentAdapter, store: JobStore, monkeypatch,
    ) -> None:
        tid, tab_id = "thr-pin-ghost", "tab-pin-ghost"
        await self._pin_B_to(store, tid, tab_id, "ghost")
        self._patch_capture(monkeypatch)

        with pytest.raises(ValueError, match="pinned run"):
            await adapter.submit_dag_oneshot(
                steps=[], edges=[], raw_paths=[], fasta_path=None, overrides=None,
                idempotency_key=None, thread_id=tid, panel="bottom-up", tab_id=tab_id,
            )


def _edge_ends_t(e: dict) -> tuple:
    return (e.get("from") or e.get("src"), e.get("to") or e.get("dst"))
