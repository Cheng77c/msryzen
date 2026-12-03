"""Structural invariants for L11-S3b `run_history` (L11 §4.4 1-4 and X7)."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.agent.tools import build_agent_tools
from topdown_agent.repos._json import dump_json
from topdown_agent.repos.threads import locate, realpaths
from topdown_agent.runtime import session_data
from topdown_agent.workspace import WorkspaceNotSelectedError


class _InvariantAdapter:
    def __init__(self, store: Any, ws_root: Path | None, *, raise_not_selected: bool = False) -> None:
        self._jm = SimpleNamespace(_store=store, job_store=store)
        self._workspace_root = str(ws_root) if ws_root is not None else None
        self._ws = SimpleNamespace(root=ws_root) if ws_root is not None else None
        self._resolver = object() if raise_not_selected else None
        self._raise_not_selected = raise_not_selected

    async def get_workspace_for_thread(self, _thread_id: str):
        if self._raise_not_selected:
            raise WorkspaceNotSelectedError("No workspace is selected")
        return self._ws


async def _insert_completed_run(
    store: Any,
    *,
    node_id: str,
    thread_id: str,
    ws: Path,
    tool: str = "toppic",
    finished_at: str,
    params: dict[str, Any],
    metrics: list[dict[str, Any]] | None = None,
    profile: dict[str, Any] | None = None,
    raw_params: dict[str, Any] | None = None,
) -> None:
    root_id = f"lr-{node_id}"
    meta: dict[str, Any] = {
        "analysis": {
            "profile": profile or {},
            "metrics": metrics or [],
            "raw_params": raw_params or {},
        }
    }
    in_path = str(ws / "raw" / f"{node_id}.msalign")
    out_path = str(ws / "runs" / node_id)
    reals = await realpaths([in_path, out_path])
    async with store.transaction() as db:
        in_root_id, in_rel = await locate(db, thread_id, in_path, reals)
        out_root_id, out_rel = await locate(db, thread_id, out_path, reals)
        await db.execute(
            "INSERT OR IGNORE INTO lineage_roots"
            " (root_id, thread_id, input_root_id, input_rel, tree_generation, created_at)"
            " VALUES (?, ?, ?, ?, 0, ?)",
            (root_id, thread_id, in_root_id, in_rel, finished_at),
        )
        await db.execute(
            "INSERT INTO nodes ("
            "node_id, root_id, tool, run_id, status, submitted_at, finished_at,"
            " duration_seconds, params_json, params_fingerprint, output_root_id, output_rel,"
            " metadata_json"
            ") VALUES (?, ?, ?, ?, 'COMPLETED', ?, ?, 5.0, ?, ?, ?, ?, ?)",
            (
                node_id,
                root_id,
                tool,
                f"run-{node_id}",
                finished_at,
                finished_at,
                dump_json(params),
                f"fp-{node_id}",
                out_root_id,
                out_rel,
                dump_json(meta),
            ),
        )
        await db.execute(
            "INSERT INTO node_inputs (node_id, ordinal, role, name, input_root_id, input_rel)"
            " VALUES (?, 0, 'msalign', 'spectra', ?, ?)",
            (node_id, in_root_id, in_rel),
        )


def _run_history_tool(adapter: Any):
    return next(t for t in build_agent_tools(adapter) if t.name == "run_history")


@pytest.mark.asyncio
async def test_invariant_1_default_workspace_isolation_and_x7_fail_closed(tmp_path: Path) -> None:
    """L11 §4.4 (1) & X7: default scope never leaks other workspaces and fails closed when unselected."""
    store = await make_job_store(tmp_path)
    try:
        ws_a = await seed_thread(store, "inv-t-a", tmp_path / "ws_a")
        ws_b = await seed_thread(store, "inv-t-b", tmp_path / "ws_b")
        ws_a.mkdir(parents=True, exist_ok=True)
        ws_b.mkdir(parents=True, exist_ok=True)

        await _insert_completed_run(
            store,
            node_id="inv-a001-11111111",
            thread_id="inv-t-a",
            ws=ws_a,
            finished_at="2026-11-20T09:00:00+00:00",
            params={"seed": "a"},
        )
        await _insert_completed_run(
            store,
            node_id="inv-b001-22222222",
            thread_id="inv-t-b",
            ws=ws_b,
            finished_at="2026-11-22T09:00:00+00:00",
            params={"seed": "b"},
        )

        tool_a = _run_history_tool(_InvariantAdapter(store, ws_a))
        default_res = json.loads(
            await tool_a.ainvoke({"tool": "toppic"}, {"configurable": {"thread_id": "inv-t-a"}})
        )
        assert default_res["ok"] is True
        assert [r["run_ref"]["node_id"] for r in default_res["runs"]] == ["inv-a001"]
        assert all("workspace" not in r for r in default_res["runs"])

        # Positive control: scope='all' does return both workspaces' runs.
        all_res = json.loads(
            await tool_a.ainvoke({"tool": "toppic", "scope": "all"}, {"configurable": {"thread_id": "inv-t-a"}})
        )
        assert [r["run_ref"]["node_id"] for r in all_res["runs"]] == ["inv-b001", "inv-a001"]

        # X7: unselected workspace fails closed despite fallback attribute on adapter.
        unselected_tool = _run_history_tool(_InvariantAdapter(store, ws_a, raise_not_selected=True))
        err = json.loads(
            await unselected_tool.ainvoke({"tool": "toppic"}, {"configurable": {"thread_id": "inv-t-x"}})
        )
        assert err["ok"] is False
        assert err["error_code"] == "WORKSPACE_NOT_SELECTED"
        assert err["needs_human"] is True
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_invariant_2_params_match_nodes_params_json_key_for_key(tmp_path: Path) -> None:
    """L11 §4.4 (2): params come strictly from nodes.params_json key-for-key (never raw_params)."""
    store = await make_job_store(tmp_path)
    try:
        ws = await seed_thread(store, "inv-t-params", tmp_path / "ws_params")
        ws.mkdir(parents=True, exist_ok=True)

        exact_params = {
            "search_type": "TARGET+DECOY",
            "error_for_fragment_masses": 20,
            "flag_true": True,
            "flag_one": 1,
            "nested": {"b": [1, 2], "a": "x"},
        }
        await _insert_completed_run(
            store,
            node_id="inv-p001-33333333",
            thread_id="inv-t-params",
            ws=ws,
            finished_at="2026-11-20T10:00:00+00:00",
            params=exact_params,
            raw_params={"toppic_params": {"search_type": "TAMPERED_SHOULD_NOT_BE_READ"}},
        )

        tool = _run_history_tool(_InvariantAdapter(store, ws))
        cfg = {"configurable": {"thread_id": "inv-t-params"}}

        res_full = json.loads(await tool.ainvoke({"tool": "toppic", "params_full": True}, cfg))
        assert res_full["ok"] is True
        got_full = res_full["runs"][0]["params"]
        assert got_full == exact_params
        assert type(got_full["flag_true"]) is bool
        assert type(got_full["flag_one"]) is int

        res_compact = json.loads(await tool.ainvoke({"tool": "toppic"}, cfg))
        assert res_compact["ok"] is True
        got_compact = res_compact["runs"][0]["params"]
        assert set(got_compact) <= set(exact_params)
        for k, v in got_compact.items():
            assert v == exact_params[k] and type(v) is type(exact_params[k])
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_invariant_3_null_constraint_metrics_not_ranked_or_compared(tmp_path: Path) -> None:
    """L11 §4.4 (3): constraint=null metrics are preserved as None and never ranked/compared."""
    store = await make_job_store(tmp_path)
    try:
        ws = await seed_thread(store, "inv-t-metric", tmp_path / "ws_metric")
        ws.mkdir(parents=True, exist_ok=True)

        await _insert_completed_run(
            store,
            node_id="olderbig-44444444",
            thread_id="inv-t-metric",
            ws=ws,
            finished_at="2026-11-18T10:00:00+00:00",
            params={"cutoff": "unfiltered"},
            metrics=[
                {"id": "prsm_total", "value": 99999, "unit": "count", "axis": "identification"},
                {
                    "id": "prsm_pass_count",
                    "value": 99999,
                    "unit": "count",
                    "axis": "identification",
                    "constraint": None,
                },
            ],
        )
        await _insert_completed_run(
            store,
            node_id="newsmall-55555555",
            thread_id="inv-t-metric",
            ws=ws,
            finished_at="2026-11-22T10:00:00+00:00",
            params={"cutoff": "fdr_0.01"},
            metrics=[
                {
                    "id": "prsm_pass_count",
                    "value": 42,
                    "unit": "count",
                    "axis": "identification",
                    "constraint": {"fdr": 0.01, "level": "spectrum"},
                },
                {"id": "prsm_total", "value": 80, "unit": "count", "axis": "identification"},
            ],
        )

        tool = _run_history_tool(_InvariantAdapter(store, ws))
        res = json.loads(
            await tool.ainvoke({"tool": "toppic"}, {"configurable": {"thread_id": "inv-t-metric"}})
        )
        assert res["ok"] is True
        runs = res["runs"]
        assert [r["run_ref"]["node_id"] for r in runs] == ["newsmall", "olderbig"]
        assert runs[0]["metrics"][0]["constraint"] == {"fdr": 0.01, "level": "spectrum"}
        assert runs[0]["metrics"][1]["constraint"] is None
        assert runs[1]["metrics"][0]["constraint"] is None
        assert runs[1]["metrics"][1]["constraint"] is None
        forbidden_ranking_keys = {"best", "is_best", "quality_tag", "rank", "winner", "comparison"}
        assert not (forbidden_ranking_keys & set(res))
        for run in runs:
            assert not (forbidden_ranking_keys & set(run))
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_invariant_4_deleted_session_runs_are_never_recalled(tmp_path: Path) -> None:
    """L11 §4.4 (4): once a conversation is deleted via session_data.delete_rows, its runs vanish."""
    store = await make_job_store(tmp_path)
    try:
        ws = await seed_thread(store, "inv-t-del", tmp_path / "ws_shared")
        await seed_thread(store, "inv-t-keep", ws)
        ws.mkdir(parents=True, exist_ok=True)

        await _insert_completed_run(
            store,
            node_id="delrun01-66666666",
            thread_id="inv-t-del",
            ws=ws,
            finished_at="2026-11-22T10:00:00+00:00",
            params={"seed": "del"},
        )
        await _insert_completed_run(
            store,
            node_id="keeprun1-77777777",
            thread_id="inv-t-keep",
            ws=ws,
            finished_at="2026-11-20T10:00:00+00:00",
            params={"seed": "keep"},
        )

        tool = _run_history_tool(_InvariantAdapter(store, ws))
        cfg_keep = {"configurable": {"thread_id": "inv-t-keep"}}

        before = json.loads(await tool.ainvoke({"tool": "toppic"}, cfg_keep))
        assert [r["run_ref"]["node_id"] for r in before["runs"]] == ["delrun01", "keeprun1"]

        inv = await session_data.collect(store, "inv-t-del", with_sizes=False)
        await session_data.delete_rows(store, "inv-t-del", inv)

        after_ws = json.loads(await tool.ainvoke({"tool": "toppic"}, cfg_keep))
        assert [r["run_ref"]["node_id"] for r in after_ws["runs"]] == ["keeprun1"]

        after_all = json.loads(await tool.ainvoke({"tool": "toppic", "scope": "all"}, cfg_keep))
        assert [r["run_ref"]["node_id"] for r in after_all["runs"]] == ["keeprun1"]
    finally:
        await store.close()
