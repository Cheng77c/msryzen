"""Tests for the `run_history` tool, policy, schema, filtering, and fail-closed errors."""
from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.agent.tool_registry import TOOL_POLICY
from topdown_agent.agent.tools import build_agent_tools
from topdown_agent.repos._json import dump_json
from topdown_agent.repos.threads import locate, realpaths
from topdown_agent.workspace import WorkspaceNotSelectedError


class _AdapterStub:
    """Minimal adapter stub exposing job store and optional per-thread workspace."""

    def __init__(
        self,
        store: Any,
        ws_root: Path | None,
        *,
        resolver: Any = None,
        raise_not_selected: bool = False,
    ) -> None:
        self._jm = SimpleNamespace(_store=store, job_store=store)
        self._workspace_root = str(ws_root) if ws_root is not None else None
        self._ws = SimpleNamespace(root=ws_root) if ws_root is not None else None
        self._resolver = resolver
        self._raise_not_selected = raise_not_selected

    async def get_workspace_for_thread(self, _thread_id: str):
        if self._raise_not_selected:
            raise WorkspaceNotSelectedError("No workspace is selected for this conversation")
        return self._ws


async def _seed_run(
    store: Any,
    *,
    node_id: str,
    thread_id: str,
    ws_path: Path,
    tool: str | None = "toppic",
    status: str = "COMPLETED",
    finished_at: str | None = "2026-11-20T12:00:00+00:00",
    submitted_at: str = "2026-11-20T11:55:00+00:00",
    duration_seconds: float | None = 12.5,
    params: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
    output_dir: Path | str | None = None,
    inputs: list[tuple[str, str, Path | str]] | None = None,
) -> None:
    """Insert a lineage root, node, and optional inputs using real FK chains."""
    root_id = f"lr-{node_id}"
    in_root_path = str(ws_path / "raw" / "input.mzML")
    paths = [in_root_path, *(str(p) for _, _, p in (inputs or []))]
    if output_dir is not None:
        paths.append(str(output_dir))
    reals = await realpaths(paths)
    async with store.transaction() as db:
        in_root_id, in_rel = await locate(db, thread_id, in_root_path, reals)
        await db.execute(
            "INSERT OR IGNORE INTO lineage_roots"
            " (root_id, thread_id, input_root_id, input_rel, tree_generation, created_at)"
            " VALUES (?, ?, ?, ?, 0, ?)",
            (root_id, thread_id, in_root_id, in_rel, submitted_at),
        )
        out_root_id: str | None = None
        out_rel: str | None = None
        if output_dir is not None:
            out_root_id, out_rel = await locate(db, thread_id, str(output_dir), reals)
        await db.execute(
            "INSERT INTO nodes ("
            "node_id, root_id, tool, run_id, status, submitted_at, finished_at,"
            " duration_seconds, params_json, params_fingerprint, output_root_id, output_rel,"
            " metadata_json"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                node_id,
                root_id,
                tool,
                f"run-{node_id}",
                status,
                submitted_at,
                finished_at,
                duration_seconds,
                dump_json(params if params is not None else {}),
                f"fp-{node_id}",
                out_root_id,
                out_rel,
                dump_json(metadata if metadata is not None else {}),
            ),
        )
        for ordinal, (role, name, path) in enumerate(inputs or []):
            ir_id, i_rel = await locate(db, thread_id, str(path), reals)
            await db.execute(
                "INSERT INTO node_inputs ("
                "node_id, ordinal, role, name, input_root_id, input_rel"
                ") VALUES (?, ?, ?, ?, ?, ?)",
                (node_id, ordinal, role, name, ir_id, i_rel),
            )


@pytest.mark.asyncio
async def test_run_history_next_names_script_and_dir_that_metrics_table_accepts(tmp_path: Path) -> None:
    import posixpath

    from tests.skills.conftest import SKILLS_ROOT, run_python_script
    from tests.skills.result_analysis.test_metrics_table import _read_table, _write_group

    store = await make_job_store(tmp_path)
    try:
        ws = await seed_thread(store, "t-cmp-1", tmp_path / "ws1")
        ws.mkdir(parents=True, exist_ok=True)
        group = _write_group(ws, [0.80, 0.85, 0.90])
        await _seed_run(
            store,
            node_id="cmpnode1",
            thread_id="t-cmp-1",
            ws_path=ws,
            tool="topfd",
            output_dir=group / "deconv[sample.0]",
        )
        tool = _get_tool(_AdapterStub(store, ws))
        res = json.loads(await tool.ainvoke({"tool": "topfd"}, {"configurable": {"thread_id": "t-cmp-1"}}))
    finally:
        await store.close()

    assert res["ok"] is True
    assert "metrics_table.py" in res["next"]
    assert "--run-dir" in res["next"]
    assert "parent directory of run_ref.output_dir" in res["next"]
    output_dir = res["runs"][0]["run_ref"]["output_dir"]
    assert output_dir == "group/deconv[sample.0]"
    run_dir = posixpath.dirname(output_dir)
    script = SKILLS_ROOT / "result-analysis" / "scripts" / "metrics_table.py"
    result = run_python_script(script, ["--run-dir", run_dir, "--out-dir", "table"], cwd=ws)
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout)
    assert payload["ok"] is True
    assert len(_read_table(payload["data"])) == 6


def _get_tool(adapter: Any):
    tools = {t.name: t for t in build_agent_tools(adapter)}
    assert "run_history" in tools
    return tools["run_history"]


def test_run_history_policy_registration_budget_and_not_in_task_allowlist() -> None:
    from topdown_agent.agent.tools import task as task_mod
    from topdown_agent.agent.tools.run_history import RunHistorySchema

    assert "run_history" in TOOL_POLICY
    assert TOOL_POLICY["run_history"].risk == "low"
    assert TOOL_POLICY["run_history"].read_only is True

    tool = _get_tool(SimpleNamespace(_workspace_root="/tmp"))
    assert len(tool.description) <= 450
    assert "metrics_table.py" in tool.description
    assert "compare_results.py" in tool.description
    assert "pass " not in tool.description.lower()
    params_full_desc = RunHistorySchema.model_fields["params_full"].description or ""
    assert "params_json" not in params_full_desc
    assert "all recorded parameters" in params_full_desc.lower()
    for attr_name in dir(task_mod):
        if "ALLOW" in attr_name or "TOOLS" in attr_name:
            val = getattr(task_mod, attr_name)
            if isinstance(val, (set, frozenset, tuple, list)):
                assert "run_history" not in val, attr_name


@pytest.mark.asyncio
async def test_run_history_filters_completed_and_sorts_finished_at_desc_limit_10(
    tmp_path: Path,
) -> None:
    store = await make_job_store(tmp_path)
    try:
        ws = await seed_thread(store, "t-hist-1", tmp_path / "ws1")
        ws.mkdir(parents=True, exist_ok=True)
        base = datetime(2026, 11, 1, 0, 0, tzinfo=UTC)

        for idx in range(12):
            ts = (base + timedelta(hours=idx)).isoformat()
            await _seed_run(
                store,
                node_id=f"n-{idx:02d}-abcd1234",
                thread_id="t-hist-1",
                ws_path=ws,
                tool="toppic",
                status="COMPLETED",
                finished_at=ts,
                output_dir=ws / "jobs" / f"run_{idx}",
                params={"error_for_fragment_masses": 15, "seed_idx": idx},
                metadata={
                    "analysis": {
                        "profile": {"ptm_mode": "ptm_light"},
                        "metrics": [
                            {
                                "id": "prsm_pass_count",
                                "value": 100 - idx,
                                "constraint": {"fdr": 0.01, "level": "spectrum"},
                            },
                            {"id": "prsm_total", "value": 500 + idx},
                        ],
                    }
                },
                inputs=[("msalign", "spectrum.msalign", ws / "raw" / f"s_{idx}.msalign")],
            )

        for bad_status in ("FAILED", "CANCELLED", "RUNNING", "DRAFT"):
            await _seed_run(
                store,
                node_id=f"bad-{bad_status.lower()}-123456",
                thread_id="t-hist-1",
                ws_path=ws,
                tool="toppic",
                status=bad_status,
                finished_at=(base + timedelta(days=5)).isoformat() if bad_status != "DRAFT" else None,
                output_dir=ws / "jobs" / f"bad_{bad_status}",
            )

        await _seed_run(
            store,
            node_id="other-tool-12345678",
            thread_id="t-hist-1",
            ws_path=ws,
            tool="topfd",
            status="COMPLETED",
            finished_at=(base + timedelta(days=6)).isoformat(),
            output_dir=ws / "jobs" / "topfd_run",
        )

        tool = _get_tool(_AdapterStub(store, ws))
        res = json.loads(
            await tool.ainvoke({"tool": "toppic"}, {"configurable": {"thread_id": "t-hist-1"}})
        )
        assert res["ok"] is True
        runs = res["runs"]
        assert len(runs) == 10
        assert [r["run_ref"]["node_id"] for r in runs] == [f"n-{i:02d}-abc" for i in range(11, 1, -1)]
        assert all(r["status"] == "COMPLETED" for r in runs)
        assert all("workspace" not in r for r in runs)
        assert all("best" not in r and "rank" not in r for r in runs)
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_run_history_applies_filters_before_limit_10(tmp_path: Path) -> None:
    store = await make_job_store(tmp_path)
    try:
        ws = await seed_thread(store, "t-filt-1", tmp_path / "ws_filt")
        ws.mkdir(parents=True, exist_ok=True)
        base = datetime(2026, 11, 1, 0, 0, tzinfo=UTC)

        await _seed_run(
            store,
            node_id="oldmatch1-aaaaaaaa",
            thread_id="t-filt-1",
            ws_path=ws,
            tool="toppic",
            finished_at=(base + timedelta(hours=2)).isoformat(),
            output_dir=ws / ".msryzen" / "runs" / "old1",
            inputs=[("msalign", "s", ws / "data" / "Target_Alpha_ms2.msalign")],
            metadata={
                "analysis": {
                    "profile": {"instrument_class": "orbitrap", "ptm_mode": "ptm_heavy"},
                    "metrics": [{"id": "ms2_count", "value": 4500}],
                }
            },
        )
        await _seed_run(
            store,
            node_id="tooold00-aaaaaaaa",
            thread_id="t-filt-1",
            ws_path=ws,
            tool="toppic",
            finished_at=(base - timedelta(days=2)).isoformat(),
            output_dir=ws / ".msryzen" / "runs" / "tooold",
            inputs=[("msalign", "s", ws / "data" / "Target_Alpha_old.msalign")],
            metadata={
                "analysis": {
                    "profile": {"instrument_class": "orbitrap", "ptm_mode": "ptm_heavy"},
                    "metrics": [{"id": "ms2_count", "value": 4500}],
                }
            },
        )
        for idx in range(11):
            await _seed_run(
                store,
                node_id=f"newer-{idx:02d}-bbbbbbbb",
                thread_id="t-filt-1",
                ws_path=ws,
                tool="toppic",
                finished_at=(base + timedelta(days=1, hours=idx)).isoformat(),
                output_dir=ws / ".msryzen" / "runs" / f"newer_{idx}",
                inputs=[("msalign", "s", ws / "data" / f"other_{idx}.msalign")],
                metadata={
                    "analysis": {
                        "profile": {"instrument_class": "qtof", "ptm_mode": "no_ptm"},
                        "metrics": [{"id": "ms2_count", "value": 500}],
                    }
                },
            )

        tool = _get_tool(_AdapterStub(store, ws))
        cfg = {"configurable": {"thread_id": "t-filt-1"}}
        res = json.loads(
            await tool.ainvoke(
                {
                    "tool": "toppic",
                    "input_name": "target_alpha",
                    "instrument_class": "orbitrap",
                    "ptm_mode": "ptm_heavy",
                    "since": base.isoformat(),
                },
                cfg,
            )
        )
        assert res["ok"] is True
        assert [r["run_ref"]["node_id"] for r in res["runs"]] == ["oldmatch"]
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_run_history_non_default_params_vs_params_full(tmp_path: Path) -> None:
    store = await make_job_store(tmp_path)
    try:
        ws = await seed_thread(store, "t-params", tmp_path / "ws_params")
        ws.mkdir(parents=True, exist_ok=True)
        from topdown_agent.service import registry

        spec = registry.view(ws).tools["toppic"]
        default_key = next(
            k for k, pd in spec.param_defs.items() if pd.default is not None and not isinstance(pd.default, bool)
        )
        raw_default = spec.param_defs[default_key].default
        default_val = list(raw_default) if isinstance(raw_default, tuple) else raw_default

        full_params = {default_key: default_val, "custom_non_default": 42, "bool_one_guard": True}
        await _seed_run(
            store,
            node_id="paramnode-11112222",
            thread_id="t-params",
            ws_path=ws,
            tool="toppic",
            params=full_params,
            output_dir=ws / "custom_runs" / "r1",
        )

        tool = _get_tool(_AdapterStub(store, ws))
        cfg = {"configurable": {"thread_id": "t-params"}}

        res_compact = json.loads(await tool.ainvoke({"tool": "toppic"}, cfg))
        assert res_compact["ok"] is True
        compact_params = res_compact["runs"][0]["params"]
        assert default_key not in compact_params
        assert compact_params == {"custom_non_default": 42, "bool_one_guard": True}

        res_full = json.loads(await tool.ainvoke({"tool": "toppic", "params_full": True}, cfg))
        assert res_full["ok"] is True
        assert res_full["runs"][0]["params"] == full_params
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_run_history_fields_run_ref_metrics_features_and_tool_version(tmp_path: Path) -> None:
    store = await make_job_store(tmp_path)
    try:
        ws = await seed_thread(store, "t-fields", tmp_path / "ws_fields")
        ws.mkdir(parents=True, exist_ok=True)
        ext_dir = tmp_path / "external_out"
        ext_dir.mkdir(parents=True, exist_ok=True)

        await _seed_run(
            store,
            node_id="relout00-99998888",
            thread_id="t-fields",
            ws_path=ws,
            tool="toppic",
            finished_at="2026-11-20T12:00:00+00:00",
            duration_seconds=37.2,
            output_dir=ws / "arbitrary_prefix" / "node_relout00",
            inputs=[("msalign", "s", ws / "data" / "ecoli.msalign")],
            metadata={
                "execution": {"observation": {"env": {"tool_version": "toppic 1.7.1"}}},
                "analysis": {
                    "profile": {"instrument_class": "orbitrap", "ptm_mode": "no_ptm"},
                    "metrics": [
                        {
                            "id": "prsm_pass_count",
                            "value": 80,
                            "unit": "count",
                            "axis": "identification",
                            "constraint": {"fdr": 0.01, "level": "spectrum"},
                        },
                        {"id": "prsm_total", "value": 120, "unit": "count", "axis": "identification"},
                    ],
                },
            },
        )
        await _seed_run(
            store,
            node_id="extout00-77776666",
            thread_id="t-fields",
            ws_path=ws,
            tool="toppic",
            finished_at="2026-11-19T12:00:00+00:00",
            duration_seconds=10.0,
            output_dir=ext_dir / "run_ext",
            inputs=[("msalign", "s", ext_dir / "ext_input.msalign")],
            metadata={"tool_version": "1.6.5"},
        )

        tool = _get_tool(_AdapterStub(store, ws))
        res = json.loads(
            await tool.ainvoke({"tool": "toppic"}, {"configurable": {"thread_id": "t-fields"}})
        )
        assert res["ok"] is True
        r0, r1 = res["runs"]

        assert r0["run_ref"] == {"node_id": "relout00", "output_dir": "arbitrary_prefix/node_relout00"}
        assert r0["finished_at"] == "2026-11-20T12:00:00+00:00"
        assert r0["status"] == "COMPLETED"
        assert r0["duration_s"] == pytest.approx(37.2)
        assert r0["inputs"] == ["data/ecoli.msalign"]
        assert str(ws) not in json.dumps(r0)
        assert r0["metrics"][0]["constraint"] == {"fdr": 0.01, "level": "spectrum"}
        assert r0["metrics"][1]["constraint"] is None
        assert r0["data_features"] == {
            "instrument_class": "orbitrap",
            "spectra_bucket": None,
            "ptm_mode": "no_ptm",
        }
        assert r0["tool_version"] == "toppic 1.7.1"

        assert r1["run_ref"]["node_id"] == "extout00"
        assert r1["run_ref"]["output_dir"] == str(ext_dir / "run_ext")
        assert r1["tool_version"] == "1.6.5"
        assert r1["inputs"] == ["ext_input.msalign"]
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_run_history_scope_all_and_fail_closed_when_workspace_unselected(tmp_path: Path) -> None:
    store = await make_job_store(tmp_path)
    try:
        ws_a = await seed_thread(store, "t-a", tmp_path / "ws_alpha")
        ws_b = await seed_thread(store, "t-b", tmp_path / "ws_beta")
        ws_a.mkdir(parents=True, exist_ok=True)
        ws_b.mkdir(parents=True, exist_ok=True)

        await _seed_run(
            store,
            node_id="alpha001-aaaaaaaa",
            thread_id="t-a",
            ws_path=ws_a,
            tool="toppic",
            finished_at="2026-11-20T10:00:00+00:00",
            output_dir=ws_a / "jobs" / "r1",
        )
        await _seed_run(
            store,
            node_id="beta0002-bbbbbbbb",
            thread_id="t-b",
            ws_path=ws_b,
            tool="toppic",
            finished_at="2026-11-21T10:00:00+00:00",
            output_dir=ws_b / "jobs" / "r2",
        )

        # Resolver says no workspace selected, even if _workspace_root fallback exists -> fail closed.
        no_ws_tool = _get_tool(_AdapterStub(store, ws_a, resolver=object(), raise_not_selected=True))
        err = json.loads(
            await no_ws_tool.ainvoke({"tool": "toppic"}, {"configurable": {"thread_id": "t-none"}})
        )
        assert err["ok"] is False
        assert err["error_code"] == "WORKSPACE_NOT_SELECTED"
        assert err["needs_human"] is True
        assert "alpha001" not in json.dumps(err)
        assert "beta0002" not in json.dumps(err)

        # Unseeded thread without resolver must also fail closed instead of falling back to _workspace_root.
        unseeded_tool = _get_tool(_AdapterStub(store, None))
        unseeded_tool_with_fallback = _get_tool(
            SimpleNamespace(
                _jm=SimpleNamespace(_store=store, job_store=store),
                _workspace_root=str(ws_a),
                _resolver=None,
            )
        )
        for tool_inst in (unseeded_tool, unseeded_tool_with_fallback):
            err2 = json.loads(
                await tool_inst.ainvoke({"tool": "toppic"}, {"configurable": {"thread_id": "t-unseeded"}})
            )
            assert err2["ok"] is False
            assert err2["error_code"] == "WORKSPACE_NOT_SELECTED"
            assert err2["needs_human"] is True

        # scope='all' succeeds without a selected workspace and tags each entry with workspace folder name.
        all_res = json.loads(
            await no_ws_tool.ainvoke({"tool": "toppic", "scope": "all"}, {"configurable": {"thread_id": "t-none"}})
        )
        assert all_res["ok"] is True
        assert [r["run_ref"]["node_id"] for r in all_res["runs"]] == ["beta0002", "alpha001"]
        assert [r["workspace"] for r in all_res["runs"]] == ["ws_beta", "ws_alpha"]

        # Bad 'since' timestamp emits clean INVALID_ARGUMENT envelope.
        bad_since = json.loads(
            await unseeded_tool.ainvoke(
                {"tool": "toppic", "since": "not-a-timestamp"},
                {"configurable": {"thread_id": "t-a"}},
            )
        )
        assert bad_since["ok"] is False
        assert bad_since["error_code"] == "INVALID_ARGUMENT"
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_run_history_wraps_store_workspace_and_query_exceptions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Uncaught errors from initialize, workspace lookup, or query become structured receipts."""
    from topdown_agent.agent.tools import run_history as tool_mod

    class _BoomInitStore:
        async def initialize(self) -> None:
            raise RuntimeError("secret db init failure")

    tool_init = _get_tool(_AdapterStub(_BoomInitStore(), tmp_path))
    env_init = json.loads(await tool_init.ainvoke({"tool": "toppic"}, {"configurable": {"thread_id": "t1"}}))
    assert env_init["ok"] is False
    assert env_init["error_code"] == "INTERNAL_ERROR"
    assert "secret db init failure" not in env_init["message"]

    store = await make_job_store(tmp_path)
    try:
        ws = await seed_thread(store, "t-exc", tmp_path / "ws_exc")
        ws.mkdir(parents=True, exist_ok=True)

        class _TimeoutWsAdapter(_AdapterStub):
            async def get_workspace_for_thread(self, _thread_id: str):
                raise TimeoutError("workspace resolver stalled")

        tool_ws_timeout = _get_tool(_TimeoutWsAdapter(store, ws))
        env_timeout = json.loads(
            await tool_ws_timeout.ainvoke({"tool": "toppic"}, {"configurable": {"thread_id": "t-exc"}})
        )
        assert env_timeout["ok"] is False
        assert env_timeout["error_code"] == "TIMEOUT"
        assert env_timeout.get("retryable") is True

        class _CrashWsAdapter(_AdapterStub):
            async def get_workspace_for_thread(self, _thread_id: str):
                raise RuntimeError("unexpected resolver crash")

        tool_ws_crash = _get_tool(_CrashWsAdapter(store, ws))
        env_ws_crash = json.loads(
            await tool_ws_crash.ainvoke({"tool": "toppic"}, {"configurable": {"thread_id": "t-exc"}})
        )
        assert env_ws_crash["ok"] is False
        assert env_ws_crash["error_code"] == "INTERNAL_ERROR"

        async def _boom_query(_store: Any, _query: Any):
            raise PermissionError(13, "Permission denied", "/restricted/path")

        monkeypatch.setattr(tool_mod, "query_run_history", _boom_query)
        tool_q = _get_tool(_AdapterStub(store, ws))
        env_q = json.loads(await tool_q.ainvoke({"tool": "toppic"}, {"configurable": {"thread_id": "t-exc"}}))
        assert env_q["ok"] is False
        assert env_q["error_code"] == "FS_PERMISSION"
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_resolve_workspace_root_realpath_outside_read_lock_and_blank_ws_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """resolve_workspace_root performs realpath off the read lock and fails closed on blank ws_abs."""
    import contextlib
    import os

    from topdown_agent.repos.run_history import resolve_workspace_root

    store = await make_job_store(tmp_path)
    try:
        ws = await seed_thread(store, "t-lock-ws", tmp_path / "ws_lock")
        ws.mkdir(parents=True, exist_ok=True)
        in_read = False
        realpath_under_lock: list[bool] = []
        orig_realpath = os.path.realpath

        def _spy_realpath(p: Any) -> str:
            realpath_under_lock.append(in_read)
            return orig_realpath(p)

        class _TrackingStore:
            @contextlib.asynccontextmanager
            async def read(self):
                nonlocal in_read
                in_read = True
                try:
                    async with store.read() as db:
                        yield db
                finally:
                    in_read = False

        monkeypatch.setattr(os.path, "realpath", _spy_realpath)
        root_id, abs_path = await resolve_workspace_root(
            _TrackingStore(), thread_id="t-lock-ws", ws_abs=str(ws),
        )
        assert root_id is not None
        assert abs_path == str(ws)
        assert realpath_under_lock and all(not held for held in realpath_under_lock)

        # Blank ws_abs must never degrade to cwd.
        assert await resolve_workspace_root(store, thread_id="t-lock-ws", ws_abs="") == (None, None)
        assert await resolve_workspace_root(store, thread_id="t-lock-ws", ws_abs="   ") == (None, None)

        blank_adapter = SimpleNamespace(
            _jm=SimpleNamespace(_store=store, job_store=store),
            _resolver=None,
            get_workspace_for_thread=lambda _tid: _async_val(SimpleNamespace(root="   ")),
        )
        blank_tool = _get_tool(blank_adapter)
        env = json.loads(await blank_tool.ainvoke({"tool": "toppic"}, {"configurable": {"thread_id": "t-lock-ws"}}))
        assert env["ok"] is False
        assert env["error_code"] == "WORKSPACE_NOT_SELECTED"
    finally:
        await store.close()


async def _async_val(val: Any) -> Any:
    return val


@pytest.mark.asyncio
async def test_query_run_history_batches_node_inputs_above_sqlite_variable_limit(tmp_path: Path) -> None:
    """Batch node_inputs IN (...) queries cleanly when candidate nodes exceed SQLite variable limits."""
    from topdown_agent.repos.run_history import RunHistoryQuery, query_run_history, resolve_workspace_root

    store = await make_job_store(tmp_path)
    try:
        ws = await seed_thread(store, "t-batch", tmp_path / "ws_batch")
        ws.mkdir(parents=True, exist_ok=True)
        in_path = str(ws / "raw" / "root.mzML")
        reals = await realpaths([in_path])
        base = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
        total_nodes = 1005

        async with store.transaction() as db:
            ws_root_id, root_rel = await locate(db, "t-batch", in_path, reals)
            await db.execute(
                "INSERT INTO lineage_roots"
                " (root_id, thread_id, input_root_id, input_rel, tree_generation, created_at)"
                " VALUES ('lr-batch', 't-batch', ?, ?, 0, ?)",
                (ws_root_id, root_rel, base.isoformat()),
            )
            node_rows = []
            input_rows = []
            for idx in range(total_nodes):
                nid = f"bn-{idx:04d}-12345678"
                ts = (base + timedelta(minutes=idx)).isoformat()
                node_rows.append((
                    nid, "lr-batch", "toppic", f"run-{nid}", "COMPLETED",
                    ts, ts, 1.0, "{}", f"fp-{nid}", ws_root_id, f"runs/{nid}", "{}",
                ))
                input_rows.append((nid, 0, "msalign", "spectra", ws_root_id, f"raw/s_{idx:04d}.msalign"))
            await db.executemany(
                "INSERT INTO nodes ("
                "node_id, root_id, tool, run_id, status, submitted_at, finished_at,"
                " duration_seconds, params_json, params_fingerprint, output_root_id, output_rel, metadata_json"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                node_rows,
            )
            await db.executemany(
                "INSERT INTO node_inputs (node_id, ordinal, role, name, input_root_id, input_rel)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                input_rows,
            )

        rid, abs_ws = await resolve_workspace_root(store, thread_id="t-batch", ws_abs=str(ws))
        filtered = await query_run_history(
            store,
            RunHistoryQuery(
                tool="toppic",
                workspace_root_id=rid,
                workspace_abs_path=abs_ws,
                input_name="s_0003",
            ),
        )
        assert [r["run_ref"]["node_id"] for r in filtered] == ["bn-0003-"]
        assert filtered[0]["inputs"] == ["raw/s_0003.msalign"]

        top10 = await query_run_history(
            store,
            RunHistoryQuery(tool="toppic", workspace_root_id=rid, workspace_abs_path=abs_ws),
        )
        assert len(top10) == 10
        assert top10[0]["run_ref"]["node_id"] == "bn-1004-"
        assert top10[0]["inputs"] == ["raw/s_1004.msalign"]
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_query_run_history_clamps_limit_to_valid_range(tmp_path: Path) -> None:
    """query_run_history clamps limit at entry to [1, MAX_LIMIT] without returning past limit."""
    from topdown_agent.repos.run_history import (
        MAX_LIMIT,
        RunHistoryQuery,
        query_run_history,
        resolve_workspace_root,
    )

    store = await make_job_store(tmp_path)
    try:
        ws = await seed_thread(store, "t-limit", tmp_path / "ws_limit")
        ws.mkdir(parents=True, exist_ok=True)
        base = datetime(2026, 11, 1, 0, 0, tzinfo=UTC)
        for idx in range(12):
            await _seed_run(
                store,
                node_id=f"lim-{idx:02d}-aaaaaaaa",
                thread_id="t-limit",
                ws_path=ws,
                tool="toppic",
                finished_at=(base + timedelta(hours=idx)).isoformat(),
                output_dir=ws / "runs" / f"r{idx}",
            )
        rid, abs_ws = await resolve_workspace_root(store, thread_id="t-limit", ws_abs=str(ws))

        for bad_limit in (0, -5):
            got = await query_run_history(
                store,
                RunHistoryQuery(tool="toppic", workspace_root_id=rid, workspace_abs_path=abs_ws, limit=bad_limit),
            )
            assert [r["run_ref"]["node_id"] for r in got] == ["lim-11-a"]

        got_three = await query_run_history(
            store,
            RunHistoryQuery(tool="toppic", workspace_root_id=rid, workspace_abs_path=abs_ws, limit=3),
        )
        assert len(got_three) == 3

        got_high = await query_run_history(
            store,
            RunHistoryQuery(tool="toppic", workspace_root_id=rid, workspace_abs_path=abs_ws, limit=50),
        )
        assert len(got_high) == MAX_LIMIT == 10
    finally:
        await store.close()


class _FakeM5AgentClient:
    def __init__(self, url: str) -> None:
        self.url = url
        self._threads = 0

    async def new_thread(self, _ws: str, _panel: str = "top-down") -> str:
        self._threads += 1
        return f"tid-m5-{self._threads}"

    async def run(self, _tid: str, _text: str, _limit: int = 120) -> list[dict[str, Any]]:
        return [
            {"type": "ai", "tool_calls": [{"name": "run_history", "args": {"tool": "toppic"}}]},
            {
                "type": "tool",
                "name": "run_history",
                "content": json.dumps({"ok": True, "runs": [{"run_ref": {"node_id": "seedlive"}}]}),
            },
            {"type": "ai", "content": "Checked run history."},
        ]


@pytest.mark.asyncio
async def test_m5_recall_does_not_open_locked_backend_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Offline check: M5 recall uses backend HTTP API and succeeds while backend holds backend.lock."""
    import subprocess
    import sys

    import httpx

    from scripts.e2e.agent_behavior import m5_memory
    from topdown_agent.db.bootstrap import open_state
    from topdown_agent.runtime.backend_lock import DataDirBusy

    state_dir = tmp_path / "live_state"
    state_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("STUDIO_STATE_DIR", str(state_dir))
    lock_script = (
        "import sys; from pathlib import Path; "
        "from topdown_agent.runtime.backend_lock import hold_data_dir; "
        "hold_data_dir(Path(sys.argv[1])); print('LOCKED', flush=True); sys.stdin.read()"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", lock_script, str(state_dir)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        assert proc.stdout is not None and proc.stdout.readline().strip() == "LOCKED"
        with pytest.raises(DataDirBusy):
            await open_state(state_dir)

        seen_submits: list[dict[str, Any]] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            if request.method == "POST" and request.url.path == "/dag/submit":
                seen_submits.append(json.loads(request.content.decode("utf-8")))
                return httpx.Response(200, json={"ok": True, "pre_ref": {"job_group_id": "jg-m5"}})
            if request.method == "GET" and request.url.path == "/job-group":
                return httpx.Response(
                    200, json={"nodes": [{"node_id": "seedlive-0001-aaaa", "status": "COMPLETED"}]},
                )
            return httpx.Response(404, json={"detail": "unexpected"})

        orig_async_client = httpx.AsyncClient
        monkeypatch.setattr(m5_memory.backend, "AgentClient", _FakeM5AgentClient)
        monkeypatch.setattr(m5_memory.backend, "BACKENDS", ["http://mock-backend"])
        monkeypatch.setattr(
            m5_memory.httpx,
            "AsyncClient",
            lambda **kw: orig_async_client(transport=httpx.MockTransport(_handler), **kw),
        )
        res = await m5_memory.m5_recall()
        assert res["passed"] is True and res["called"] is True and res["seed_in_tool_reply"] is True
        assert res["seeded_node_id"] == "seedlive"
        assert len(seen_submits) == 1 and seen_submits[0]["steps"][0]["tool"] == "toppic"
    finally:
        if proc.stdin is not None:
            proc.stdin.close()
        proc.wait(timeout=10)
