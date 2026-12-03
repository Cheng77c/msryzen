"""Receipt hygiene and response_format contract tests for agent tool outputs."""
from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
import yaml
from langchain_core.messages import AIMessage
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import ValidationError

from tests.helpers.state import make_job_store, seed_thread
from tests.service._toolyaml import write_tool_yaml
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import (
    artifact_ops,
    build_agent_tools,
    file_ops,
    find_tools,
    run_workflow,
    sweep,
    task,
    visualize,
)
from topdown_agent.runtime.experimentalist import agent_bridge as bridge
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.service import viewer_client as vc
from topdown_agent.service import viewer_stage
from topdown_agent.workspace import Workspace, layout

_UUID_DASH_RE = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I)
_UUID_HEX_RE = re.compile(r"\b[0-9a-f]{32}\b", re.I)
_TASK_ID_RE = re.compile(r"\btask-[0-9a-f]{12}\b")
_TID = "t-hygiene"
_CFG = {"configurable": {"thread_id": _TID}}


class _FakeService:
    async def submit(self, *args, **kwargs):  # pragma: no cover
        raise NotImplementedError

    def list_tools(self) -> list[str]:
        return []

    def locate(self, spec) -> tuple[str, str | None]:
        return "/bin/true", None


async def _make_adapter(tmp_path: Path, *, seed: bool = True) -> tuple[AgentAdapter, Any]:
    store = await make_job_store(tmp_path)
    if seed:
        await seed_thread(store, _TID, tmp_path)
    jm = JobManager(service=_FakeService(), workspace_root=tmp_path, store=store, lineage_store=LineageStore())
    return AgentAdapter(jm, _FakeService(), tmp_path), store


def _assert_clean_nl(env: dict, ws_root: Path) -> None:
    """Assert natural-language envelope fields carry no workspace paths or UUIDs."""
    root_text = str(ws_root)
    resolved_text = str(ws_root.resolve())
    for key in ("message", "next_step"):
        text = str(env.get(key) or "")
        assert not _UUID_DASH_RE.search(text), f"{key} leaked UUID: {text}"
        assert not _UUID_HEX_RE.search(text), f"{key} leaked hex UUID: {text}"
        assert root_text not in text and resolved_text not in text, f"{key} leaked workspace root: {text}"


async def _create_tab(adapter: AgentAdapter) -> str:
    edit_tool = next(t for t in build_edit(adapter))
    out = json.loads(
        await edit_tool.ainvoke(
            {"ops": [{"op": "add_step", "step_id": "convert", "tool": "msconvert"}]},
            _CFG,
        )
    )
    assert out["ok"] is True, out
    return out["data"]["tab_id"]


def build_edit(adapter: AgentAdapter):
    from topdown_agent.agent.tools.edit_workflow import build_edit_workflow_tools

    return build_edit_workflow_tools(adapter)


@pytest.mark.asyncio
async def test_run_workflow_receipts_use_structured_relative_next_without_record_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Submission and timeout receipts emit relative next pointers without _record_hint."""
    from topdown_agent.runtime import run_table

    adapter, store = await _make_adapter(tmp_path)
    try:
        tab_id = await _create_tab(adapter)
        gate = asyncio.Event()
        out_root = tmp_path / "jobs" / "dag-1"
        calls = 0

        async def _slow_submit(**kwargs):
            nonlocal calls
            calls += 1
            n = calls
            rid, grp = f"run-hyg-{n}", f"grp-{n}"
            await store.create_run(
                run_id=rid, thread_id=_TID, panel="bottom-up", tab_id=tab_id, job_group_id=grp,
                plan={}, idempotency_key=kwargs.get("idempotency_key"),
            )
            await store.transition_run(run_id=rid, to=run_table.RUNNING)

            async def _wait_done():
                await gate.wait()
                return SimpleNamespace(job_group_id=grp, template_id="oneshot-abc", output_dir=str(out_root),
                                       failed_at=None, ok=True, steps=[])

            return (
                {"job_group_id": grp, "node_id": f"nd-{n}", "root_id": f"rt-{n}", "output_dir": str(out_root)},
                asyncio.create_task(_wait_done()),
            )

        monkeypatch.setattr(adapter, "submit_dag_oneshot", _slow_submit)
        monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "0.02")
        monkeypatch.setattr(run_workflow, "WAIT_SECONDS", 0.02)
        (tool,) = run_workflow.build_run_workflow_tools(adapter)

        pending = json.loads(await tool.ainvoke(
            {"action": "start", "tab_id": tab_id},
            {"configurable": {"thread_id": _TID, "tool_call_id": "tc-hyg-1"}},
        ))
        await store.finish_run("run-hyg-1", aggregate_status=run_table.CANCELLED)
        running = json.loads(await tool.ainvoke(
            {"action": "start", "tab_id": tab_id, "wait": True},
            {"configurable": {"thread_id": _TID, "tool_call_id": "tc-hyg-2"}},
        ))
        gate.set()
        await asyncio.sleep(0)

        assert not hasattr(run_workflow, "_record_hint")
        assert not hasattr(run_workflow, "_record_pointer")
        for n, env in enumerate((pending, running), start=1):
            assert env["status"] == "background"
            assert env["job_ref"] == {"id": f"run-hyg-{n}", "kind": "workflow"}
            assert "Read the terminal status" not in env["message"]
            _assert_clean_nl(env, tmp_path)
            assert not Path(env["log"]).is_absolute()
            assert env["log"].startswith("jobs/dag-1/") and env["log"].endswith("/.run/run.json")
            nxt = env["next"]
            assert nxt["log"] == env["log"] and nxt["read"] == env["log"]
            assert nxt["with"] == "bash" and nxt["step_status"] == ".run/status.json"
            assert nxt["verify"] == {"action": "start", "wait": True}
            assert not Path(nxt["read"]).is_absolute()
            assert nxt["read"].startswith("jobs/dag-1/") and nxt["read"].endswith("/.run/run.json")
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_run_workflow_batch_and_decide_receipts_omit_record_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Batch and decide background receipts also strip _record_hint and expose relative next."""
    from topdown_agent.runtime import run_table

    adapter, store = await _make_adapter(tmp_path)
    try:
        t1 = await _create_tab(adapter)
        edit_tool = next(t for t in build_edit(adapter))
        cloned = json.loads(await edit_tool.ainvoke(
            {"ops": [{"op": "clone_tab", "source_tab_id": t1}]}, _CFG))
        assert cloned["ok"] is True, cloned
        t2 = cloned["data"]["tab_id"]
        raw = tmp_path / "a.raw"
        raw.write_text("x", encoding="utf-8")
        gate = asyncio.Event()
        calls = 0

        async def _slow_submit(**kwargs):
            nonlocal calls
            calls += 1
            n = calls
            rid, grp = f"run-b-{n}", f"grp-{n}"
            await store.create_run(
                run_id=rid, thread_id=_TID, panel="bottom-up", tab_id=kwargs["tab_id"], job_group_id=grp, plan={},
            )
            await store.transition_run(run_id=rid, to=run_table.RUNNING)

            async def _wait_done():
                await gate.wait()
                return SimpleNamespace(steps=[], failed_at=None)

            return (
                {"job_group_id": grp, "node_id": f"nd-{n}", "root_id": f"rt-{n}",
                 "output_dir": str(tmp_path / "jobs" / f"run-{n}")},
                asyncio.create_task(_wait_done()),
            )

        monkeypatch.setattr(adapter, "submit_dag_oneshot", _slow_submit)
        monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "0.02")
        (tool,) = run_workflow.build_run_workflow_tools(adapter)

        batch_env = json.loads(await tool.ainvoke(
            {"action": "start", "tab_ids": [t1, t2], "datasets": [str(raw)]}, _CFG))
        assert batch_env["ok"] is True and batch_env["status"] == "background", batch_env
        _assert_clean_nl(batch_env, tmp_path)
        assert "Read the terminal status" not in batch_env["message"]
        assert not Path(batch_env["log"]).is_absolute()
        assert not Path(batch_env["next"]["read"]).is_absolute()
        await store.finish_run("run-b-1", aggregate_status=run_table.CANCELLED)

        await store.create_run(
            run_id="run-dec", thread_id=_TID, panel="bottom-up", tab_id=t1, job_group_id="grp-dec",
            plan={}, metadata={"output_dir": str(tmp_path / "jobs" / "dec")},
        )
        await store.transition_run(run_id="run-dec", to=run_table.RUNNING)
        await store.transition_run(run_id="run-dec", to=run_table.NEEDS_DECISION)
        monkeypatch.setattr(adapter, "decide_run", AsyncMock(return_value={"pass": 2}))

        async def _slow_retry():
            await gate.wait()
            return SimpleNamespace(steps=[], failed_at=None)

        adapter._tables.tasks["grp-dec"] = asyncio.create_task(_slow_retry())
        dec_env = json.loads(await tool.ainvoke({"action": "retry_failed", "id": "grp-dec"}, _CFG))
        gate.set()
        await asyncio.sleep(0)

        assert dec_env["status"] == "background"
        _assert_clean_nl(dec_env, tmp_path)
        assert "Read the terminal status" not in dec_env["message"]
        assert not Path(dec_env["log"]).is_absolute()
        assert not Path(dec_env["next"]["read"]).is_absolute()
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_artifact_visualize_and_task_receipts_hide_uuids_and_workspace_abs_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """create_artifact, visualize, and task keep UUIDs and workspace abs paths out of messages."""
    adapter, store = await _make_adapter(tmp_path)
    try:
        from topdown_agent.runtime.artifact_store import ArtifactStore

        report = tmp_path / "summary.tsv"
        report.write_text("a\tb\n1\t2\n", encoding="utf-8")
        art_store = ArtifactStore(store)
        (create_art, _) = artifact_ops.build_artifact_tools(adapter, artifact_store=art_store)

        created = json.loads(await create_art.ainvoke({"path": "summary.tsv", "title": "Summary"}, _CFG))
        assert created["ok"] is True and _UUID_HEX_RE.match(created["data"]["artifact_id"])
        _assert_clean_nl(created, tmp_path)
        unchanged = json.loads(await create_art.ainvoke({"path": "summary.tsv", "title": "Summary"}, _CFG))
        _assert_clean_nl(unchanged, tmp_path)
        report.write_text("a\tb\n1\t3\n", encoding="utf-8")
        updated = json.loads(await create_art.ainvoke({"path": "summary.tsv", "title": "Summary"}, _CFG))
        _assert_clean_nl(updated, tmp_path)

        run_dir = tmp_path / "jobs" / _TID / "history" / "best_run"
        for sub in ("topfd", "toppic", "msconvert"):
            (run_dir / sub).mkdir(parents=True)

        def _fake_prepare(*, candidates, slug, name, **kw):
            if candidates[0][0] != str(run_dir.resolve()):
                raise vc.ViewerError("layout", code="UNSUPPORTED_LAYOUT")
            return {"slug": slug, "url": f"https://viewer.example.org/datasets/{slug}", "name": name, "views": []}

        monkeypatch.setattr(vc, "prepare", _fake_prepare)
        monkeypatch.setattr(
            viewer_stage, "plan_path_import",
            AsyncMock(return_value=([("bad", "TD_TOPPIC_NATIVE")], None)),
        )
        (viz_tool,) = visualize.build_visualize_tools(adapter)
        viz_env = json.loads(await viz_tool.ainvoke(
            {"action": "prepare", "path": "jobs/t-hygiene/history/best_run/toppic", "import_type": "TD_TOPPIC_NATIVE"},
            _CFG,
        ))
        assert viz_env["ok"] is True
        _assert_clean_nl(viz_env, tmp_path)
        assert viz_env["data"]["used_path"] == "jobs/t-hygiene/history/best_run"

        monkeypatch.setattr(task, "_bound_model", lambda subtools: SimpleNamespace(
            ainvoke=AsyncMock(return_value=AIMessage(content="Found zero errors.")),
        ))
        (task_tool,) = task.build_task_tools(adapter, file_ops.build_file_tools(adapter))
        task_env = json.loads(await task_tool.ainvoke({"instruction": "Check workspace"}, _CFG))
        _assert_clean_nl(task_env, tmp_path)
        assert not _TASK_ID_RE.search(task_env["message"])
        assert task_env["data"]["transcript"].startswith(".msryzen/")
        assert not Path(task_env["data"]["transcript"]).is_absolute()
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_file_ops_list_directory_uses_relative_inside_and_abs_outside(tmp_path: Path) -> None:
    """Inside-workspace listings use relative headers; outside roots remain absolute."""
    ws = tmp_path / "ws"
    outside = tmp_path / "external"
    (ws / "sub").mkdir(parents=True)
    (ws / "sub" / "a.txt").write_text("hi", encoding="utf-8")
    outside.mkdir()
    (outside / "b.txt").write_text("ext", encoding="utf-8")

    store = await make_job_store(tmp_path)
    try:
        await seed_thread(store, _TID, ws)
        jm = JobManager(service=_FakeService(), workspace_root=ws, store=store, lineage_store=LineageStore())
        adapter = AgentAdapter(jm, _FakeService(), ws)
        tools = {t.name: t for t in file_ops.build_file_tools(adapter)}
        in_res = await tools["list_directory"].ainvoke({"dir_path": "sub"}, _CFG)
        out_res = await tools["list_directory"].ainvoke(
            {"dir_path": str(outside), "elevated_paths": [str(outside)]}, _CFG)
        assert str(ws) not in in_res and "Contents of sub (relative to workspace root):" in in_res
        assert f"Contents of {outside}:" in out_res
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_find_tools_response_format_concise_and_detailed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """find_tools defaults to concise for search/describe and returns full fields for detailed."""
    from topdown_agent.runtime import skills

    monkeypatch.setattr(skills, "_DEFAULT_DIR", tmp_path / "seed")
    skills.reset_cache_for_tests()
    card_dir = tmp_path / "seed" / "sage-notes"
    card_dir.mkdir(parents=True)
    (card_dir / "SKILL.md").write_text(
        "---\nname: sage-notes\ndescription: Sage tips\nmetadata:\n  tool: sage\n---\n\n## Rules\n\nCheck Tol.\n",
        encoding="utf-8",
    )
    ws = tmp_path / "ws"
    pack_dir = ws / ".msryzen" / "toolpacks" / "ws-demo"
    pack_dir.mkdir(parents=True)
    write_tool_yaml(pack_dir, yaml.safe_dump({
        "schema_version": 1, "name": "ws-demo", "version": "1.0",
        "default_binary": "/bin/true", "supported_input_extensions": [".fasta"],
        "expected_output_patterns": ["*_out.fasta"],
        "params": [{"name": "threads", "type": "int", "default": 1, "primary": True, "description": "t"}],
        "command": {"inputs": [{"role": "database", "extensions": [".fasta"]}],
                    "output": {"flag": "-o", "name": "{stem}_out.fasta"}},
    }, sort_keys=False))

    adapter = SimpleNamespace(
        _workspace_root=ws,
        _svc=SimpleNamespace(
            locate=lambda s: (s.default_binary, s.launcher) if s.origin == "workspace" else ("/bin/true", None),
        ),
        get_workspace_for_thread=AsyncMock(return_value=Workspace(workspace_root=str(ws))),
        list_workflow_templates=lambda **kw: [],
    )
    (tool,) = find_tools.build_find_tools(adapter)
    rf_schema = find_tools.FindToolsSchema.model_json_schema()["properties"]["response_format"]
    assert rf_schema["default"] == "concise" and set(rf_schema["enum"]) == {"concise", "detailed"}
    assert "scope" not in find_tools.FindToolsSchema.model_json_schema()["properties"]

    with pytest.raises(ValidationError):
        await tool.ainvoke({"op": "search", "query": "sage", "response_format": "verbose"}, _CFG)

    concise_search = json.loads(await tool.ainvoke({"op": "search", "query": "sage"}, _CFG))
    top_c = next(t for t in concise_search["data"]["tools"] if t["name"] == "sage")
    assert set(top_c) == {"name", "summary", "state", "unavailable_reason"}

    detailed_search = json.loads(await tool.ainvoke(
        {"op": "search", "query": "sage", "response_format": "detailed"}, _CFG))
    top_d = next(t for t in detailed_search["data"]["tools"] if t["name"] == "sage")
    assert set(find_tools._SEARCH_FIELDS) <= set(top_d)
    assert "verification" in top_d and "knowledge" in top_d

    concise_desc = json.loads(await tool.ainvoke({"op": "describe", "tool": "sage"}, _CFG))
    assert set(concise_desc["data"]) == {
        "name", "summary", "state", "unavailable_reason",
        "core_params", "params_schema", "inputs", "outputs", "runtime",
        "unmapped_native_options_count",
    }
    assert concise_desc["data"]["unmapped_native_options_count"] == 0
    assert concise_desc["data"]["params_schema"] and concise_desc["data"]["inputs"] and concise_desc["data"]["outputs"]
    detailed_desc = json.loads(await tool.ainvoke(
        {"op": "describe", "tool": "sage", "response_format": "detailed"}, _CFG))
    assert "params_schema" in detailed_desc["data"] and "knowledge" in detailed_desc["data"]
    assert detailed_desc["data"]["unmapped_native_options"] == []

    concise_perc = json.loads(await tool.ainvoke({"op": "describe", "tool": "percolator"}, _CFG))
    assert concise_perc["data"]["unmapped_native_options_count"] > 0
    assert "unmapped_native_options" not in concise_perc["data"]
    assert "response_format='detailed'" in (concise_perc.get("message") or "")
    detailed_perc = json.loads(await tool.ainvoke(
        {"op": "describe", "tool": "percolator", "response_format": "detailed"}, _CFG))
    perc_data = detailed_perc["data"]
    assert len(perc_data["unmapped_native_options"]) == perc_data["unmapped_native_options_count"]
    assert "--Cpos" in perc_data["unmapped_native_options"]

    concise_ms = json.loads(await tool.ainvoke({"op": "describe", "tool": "msconvert"}, _CFG))
    assert concise_ms["data"]["unmapped_native_options_count"] == 0
    assert "response_format='detailed'" not in (concise_ms.get("message") or "")


async def _seed_sweep_run(tmp_path: Path, store: Any) -> Path:
    """Seed one completed AutoSearch run with cycle and stage outputs."""
    out_dir = tmp_path / layout.PRODUCT_RUNS_DIR / "as-1"
    out_dir.mkdir(parents=True)
    (out_dir / "runner.log").write_text("\n".join(f"line {i}" for i in range(40)), encoding="utf-8")
    (out_dir / "results.json").write_text(json.dumps({
        "run_id": "as-1", "stop_reason": "GOAL_MET",
        "best_metric_values": {"proteoform_pass_count": 420},
        "best_params": {"mass_error_tolerance": 10},
        "verification": {"decision": "tuned", "reason": "better", "baseline_heldout": 10,
                         "incumbent_heldout": 15,
                         "heldout_paired": {"gained": 5, "lost": 0, "delta": 5, "p_gain": 0.01}},
    }), encoding="utf-8")
    sw_store = ExperimentalistStore(store)
    await sw_store.insert_run("as-1", config_json="{}", state="COMPLETED", thread_id=_TID, outputs_dir=str(out_dir))
    await sw_store.insert_cycle("as-1", 1)
    await sw_store.finish_cycle(
        "as-1", 1, status="ok", stage_outputs={"gap": {"long": "trace-blob"}}, best_metric_value=420.0)
    await sw_store.insert_stage_output(
        run_id="as-1", cycle_id=1, stage_order=1, stage_name="gap",
        summary="short gap summary", metadata={"long": "stage-blob"},
    )
    return out_dir


@pytest.mark.asyncio
async def test_sweep_tools_hygiene_and_response_format(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """start_autosearch relativizes workspace paths and inspect_autosearch supports concise/detailed."""
    adapter, store = await _make_adapter(tmp_path)
    try:
        (tmp_path / "in.msalign").touch()
        (tmp_path / "db.fasta").touch()
        out_dir = await _seed_sweep_run(tmp_path, store)

        async def _fake_start(self, **kw):
            return SimpleNamespace(run_id="as-1", pid=99, outputs_dir=out_dir,
                                   config_path=out_dir / "config.yaml", log_path=out_dir / "runner.log")

        monkeypatch.setattr(bridge.SweepManager, "start_run", _fake_start)
        monkeypatch.setattr(bridge, "_runner_pid_state", lambda _: "dead")
        tools = {t.name: t for t in sweep.build_sweep_tools(adapter)}

        started = json.loads(await tools["start_autosearch"].ainvoke(
            {"dataset_path": "in.msalign", "fasta_path": "db.fasta", "goal_value": 100}, _CFG))
        _assert_clean_nl(started, tmp_path)
        assert started["status"] == "background"
        assert started["log"] == f"{layout.PRODUCT_RUNS_DIR}/as-1/runner.log"
        assert started["next"]["log"] == f"{layout.PRODUCT_RUNS_DIR}/as-1/runner.log"
        assert "data" not in started

        rf_schema = sweep.InspectSweepSchema.model_json_schema()["properties"]["response_format"]
        assert rf_schema["default"] == "concise" and set(rf_schema["enum"]) == {"concise", "detailed"}
        with pytest.raises(ValidationError):
            await tools["inspect_autosearch"].ainvoke(
                {"view": "report", "run_id": "as-1", "response_format": "verbose"}, _CFG)

        concise_rep = json.loads(await tools["inspect_autosearch"].ainvoke(
            {"view": "report", "run_id": "as-1"}, _CFG))
        _assert_clean_nl(concise_rep, tmp_path)
        cd = concise_rep["data"]
        assert cd["state"] == "COMPLETED" and cd["best_metric_values"] == {"proteoform_pass_count": 420}
        assert cd["best_params"] == {"mass_error_tolerance": 10}
        assert "verification_summary" in cd and "hypotheses_summary" not in cd and "stage_diagnostics" not in cd

        detailed_rep = json.loads(await tools["inspect_autosearch"].ainvoke(
            {"view": "report", "run_id": "as-1", "response_format": "detailed"}, _CFG))
        assert "hypotheses_summary" in detailed_rep["data"] and "results" in detailed_rep["data"]

        concise_log = json.loads(await tools["inspect_autosearch"].ainvoke(
            {"view": "trace", "run_id": "as-1", "kind": "log"}, _CFG))
        detailed_log = json.loads(await tools["inspect_autosearch"].ainvoke(
            {"view": "trace", "run_id": "as-1", "kind": "log", "response_format": "detailed"}, _CFG))
        assert len(concise_log["data"]["log_tail"]) < len(detailed_log["data"]["log_tail"])

        concise_cycles = json.loads(await tools["inspect_autosearch"].ainvoke(
            {"view": "trace", "run_id": "as-1", "kind": "cycles"}, _CFG))
        assert "stage_outputs" not in concise_cycles["data"]["cycles"][0]
        detailed_cycles = json.loads(await tools["inspect_autosearch"].ainvoke(
            {"view": "trace", "run_id": "as-1", "kind": "cycles", "response_format": "detailed"}, _CFG))
        assert "stage_outputs" in detailed_cycles["data"]["cycles"][0]

        concise_stage = json.loads(await tools["inspect_autosearch"].ainvoke(
            {"view": "trace", "run_id": "as-1", "kind": "cycle", "ref": "1"}, _CFG))
        assert "metadata" not in concise_stage["data"]["stages"][0]
        detailed_stage = json.loads(await tools["inspect_autosearch"].ainvoke(
            {"view": "trace", "run_id": "as-1", "kind": "cycle", "ref": "1", "response_format": "detailed"}, _CFG))
        first_stage = detailed_stage["data"]["stages"][0]
        assert "metadata" in first_stage or "metadata_json" in first_stage
    finally:
        await store.close()


_BASELINE_TOTAL_DESC_CHARS = 18756


def _all_tools() -> dict[str, Any]:
    return {t.name: t for t in build_agent_tools(SimpleNamespace(_workspace_root="/tmp"))}


def _rendered_openai(tool: Any) -> str:
    return json.dumps(convert_to_openai_tool(tool), ensure_ascii=False)


def test_tool_descriptions_shrink_by_at_least_30_percent_and_respect_budgets() -> None:
    """Part 2: total description length drops >=30% and workflow tool schemas stay under caps."""
    tools = _all_tools()
    # D-660 / D-682: exclude `memory` (absorbed MEMORY_RULES_PROMPT) and
    # post-baseline `run_history` (L11-S3b, capped separately at <= 450 chars).
    total_desc = sum(
        len(t.description) for name, t in tools.items() if name not in {"memory", "run_history"}
    )
    assert total_desc <= int(_BASELINE_TOTAL_DESC_CHARS * 0.70), (
        f"total_desc={total_desc}, limit={int(_BASELINE_TOTAL_DESC_CHARS * 0.70)}"
    )
    assert len(tools["memory"].description) <= 1_652
    assert len(tools["run_history"].description) <= 450
    assert len(_rendered_openai(tools["edit_workflow"])) <= 2500
    assert len(_rendered_openai(tools["run_workflow"])) <= 2000


def test_display_tools_state_not_for_boundaries_and_stay_english_only() -> None:
    """Display triad keeps 'Not for' boundaries and zero CJK in ui_blocks/visualize descriptions."""
    tools = _all_tools()
    cjk = re.compile(r"[\u4e00-\u9fff]")
    for name in ("show_result", "create_artifact", "edit_artifact", "visualize"):
        assert "Not for:" in tools[name].description, name
    assert "create_artifact" in tools["show_result"].description
    assert "visualize" in tools["show_result"].description
    assert "show_result" in tools["create_artifact"].description
    assert "show_result" in tools["visualize"].description
    assert "create_artifact" in tools["visualize"].description
    assert not cjk.search(tools["show_result"].description)
    assert not cjk.search(tools["visualize"].description)
    assert "Overwriting an existing customer file asks for approval." in tools["bash"].description
    read_file_text = _rendered_openai(tools["read_file"])
    assert "submit_toppic" not in read_file_text and "submit_pipeline" not in read_file_text
    assert "run_workflow" in tools["convert_library"].description
    assert "DIA-NN step library_path" not in tools["convert_library"].description


def test_moved_tutorials_and_deferred_fields_absent_from_descriptions() -> None:
    """Procedural sections moved to skills/next are gone; deferred L2-7c/L2-9/L7 items omitted."""
    tools = _all_tools()
    ew_text = _rendered_openai(tools["edit_workflow"])
    for gone in ("Do not change a key parameter", "DIA-Umpire", "对比参数组：源 tab 当基线"):
        assert gone not in ew_text, gone
    assert "读进度与结果用 bash" not in tools["run_workflow"].description
    for dot_run in (".run/run.json", ".run/execution.json", ".run/facts.json"):
        assert dot_run not in tools["bash"].description, dot_run
    assert "When reporting msconvert" not in tools["visualize"].description
    for sw in ("start_autosearch", "manage_autosearch"):
        assert "调用时机" not in tools[sw].description, sw
    assert "【参数说明】" not in tools["start_autosearch"].description
    assert "调用时机" not in tools["ptm_lookup"].description
    assert "DO NOT call" not in tools["ptm_lookup"].description
    assert "tool_reference" not in tools["find_tools"].description
    assert "GOAL_NOT_ACTIVE" in tools["update_goal"].description
    # L2-9 added profile and tool_name to task; only check omitted deferred items here.


def _assert_no_root_anywhere(value: Any, root: Path) -> None:
    """Assert no string value or dict key leaks the workspace root path."""
    raw, res = str(root), str(root.resolve())
    if isinstance(value, str):
        assert raw not in value and res not in value, f"leaked workspace root: {value}"
    elif isinstance(value, dict):
        for v in value.values():
            _assert_no_root_anywhere(v, root)
    elif isinstance(value, list):
        for v in value:
            _assert_no_root_anywhere(v, root)


@pytest.mark.asyncio
async def test_inspect_autosearch_report_and_trace_strip_all_workspace_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0-2: report (message & comparison/result paths) and trace strip all workspace abs paths."""
    adapter, store = await _make_adapter(tmp_path)
    try:
        out_dir = await _seed_sweep_run(tmp_path, store)
        tsv = out_dir / "trial_0" / "result.tsv"
        tsv.parent.mkdir(parents=True)
        tsv.write_text("scan\n1\n", encoding="utf-8")
        (out_dir / "runner.log").write_text(f"Running {out_dir}/trial_0/in.msalign\nok\n", encoding="utf-8")
        (out_dir / "results.json").write_text(json.dumps({
            "run_id": "as-1", "stop_reason": "GOAL_MET",
            "best_metric_values": {"proteoform_pass_count": 420},
            "best_params": {"mass_error_tolerance": 10},
            "baseline_trial": {"trial_id": "t0", "role": "baseline", "split": "heldout",
                               "score": 10, "config": {}, "result_tsv": str(tsv)},
            "best_scoring_trial": {"trial_id": "t1", "role": "best", "split": "selection", "score": 20,
                                   "config": {"k": 1}, "result_tsv": str(tsv), "adopted": False},
            "final": {"pfm": 420, "result_tsv": str(tsv)},
            "verification": {"decision": "default", "reason": f"kept {tsv}", "final_full_pfm": 420,
                             "final_full_result_tsv": str(tsv), "default_full_result_tsv": str(tsv),
                             "baseline_heldout": 10, "incumbent_heldout": 10},
        }), encoding="utf-8")
        sw_store = ExperimentalistStore(store)
        await sw_store.insert_cycle("as-1", 2)
        await sw_store.finish_cycle(
            "as-1", 2, status="ok", stage_outputs={"gap": {"path": str(tsv)}}, best_metric_value=420.0)
        await sw_store.insert_stage_output(
            run_id="as-1", cycle_id=2, stage_order=1, stage_name="gap",
            summary=f"stage {tsv}", metadata={"path": str(tsv)},
        )
        await sw_store.insert_stage_output(
            run_id="as-1", cycle_id=2, stage_order=2, stage_name="hypothesize", summary=f"hyp {tsv}",
            metadata={"hypotheses": [{
                "_id": "h1", "knob": "tol", "claim": f"from {tsv}", "mechanism": str(tsv),
                "expected_direction": "up", "expected_pct": 10, "falsifier": str(tsv), "confidence": 0.8,
            }]},
        )
        monkeypatch.setattr(bridge, "_runner_pid_state", lambda _: "dead")
        (tool,) = [t for t in sweep.build_sweep_tools(adapter) if t.name == "inspect_autosearch"]

        for fmt in ("concise", "detailed"):
            rep = json.loads(await tool.ainvoke({"view": "report", "run_id": "as-1", "response_format": fmt}, _CFG))
            _assert_clean_nl(rep, tmp_path)
            _assert_no_root_anywhere(rep, tmp_path)
            for kind, ref in (("cycles", None), ("cycle", "2"), ("hypothesis", "h1"), ("log", None)):
                tr = json.loads(await tool.ainvoke(
                    {"view": "trace", "run_id": "as-1", "kind": kind, "ref": ref, "response_format": fmt}, _CFG))
                _assert_clean_nl(tr, tmp_path)
                _assert_no_root_anywhere(tr, tmp_path)
    finally:
        await store.close()


def test_workflow_schemas_retain_non_duplicated_contract_rules() -> None:
    """P0-3: unique schema rules for excluded, sample_keys, tab_ids, and decoy spectra rebinding."""
    tools = _all_tools()
    ew_text = _rendered_openai(tools["edit_workflow"])
    rw_text = _rendered_openai(tools["run_workflow"])
    assert "excluded" in ew_text and "[]" in ew_text and "沿用" in ew_text
    assert "sample_keys" in ew_text and "不回退" in ew_text
    assert "spectra" in ew_text and "workflow.raw" in ew_text and "诱饵" in ew_text
    assert "tab_ids" in rw_text and "datasets" in rw_text and "共用" in rw_text and "省略" in rw_text


@pytest.mark.asyncio
async def test_run_workflow_output_dir_relative_to_model_absolute_for_wake(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-5: model-facing receipts/results strip workspace root while run_wake keeps absolute output_dir."""
    from topdown_agent.runtime import run_table

    adapter, store = await _make_adapter(tmp_path)
    try:
        tab_id = await _create_tab(adapter)
        out_root = tmp_path / "jobs" / "dag-wake"
        gate = asyncio.Event()
        armed: list[dict[str, Any]] = []
        calls = 0

        async def _submit(**kwargs):
            nonlocal calls
            calls += 1
            n = calls
            rid, grp = f"run-wk-{n}", f"grp-wk-{n}"
            await store.create_run(
                run_id=rid, thread_id=_TID, panel="bottom-up", tab_id=tab_id, job_group_id=grp,
                plan={}, idempotency_key=kwargs.get("idempotency_key"),
            )
            await store.transition_run(run_id=rid, to=run_table.RUNNING)

            async def _wait_done():
                await gate.wait()
                return SimpleNamespace(job_group_id=grp, template_id="t", output_dir=str(out_root),
                                       failed_at=None, ok=True, steps=[])

            return (
                {"job_group_id": grp, "node_id": f"nd-w{n}", "root_id": f"rt-w{n}", "output_dir": str(out_root)},
                asyncio.create_task(_wait_done()),
            )

        async def _fake_arm(*args, **kwargs):
            armed.append({"data": kwargs["data"], "workspace_root": kwargs.get("workspace_root")})
            return True

        monkeypatch.setattr(adapter, "submit_dag_oneshot", _submit)
        monkeypatch.setattr(run_workflow.run_wake, "available", lambda: True)
        monkeypatch.setattr(run_workflow.run_wake, "arm", _fake_arm)
        monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "0.02")
        (tool,) = run_workflow.build_run_workflow_tools(adapter)

        bg_env = json.loads(await tool.ainvoke(
            {"action": "start", "tab_id": tab_id},
            {"configurable": {"thread_id": _TID, "tool_call_id": "tc-wk-1"}},
        ))
        gate.set()
        await asyncio.sleep(0)
        await store.finish_run("run-wk-1", aggregate_status=run_table.COMPLETED)

        fg_env = json.loads(await tool.ainvoke(
            {"action": "start", "tab_id": tab_id, "wait": True},
            {"configurable": {"thread_id": _TID, "tool_call_id": "tc-wk-2"}},
        ))

        assert bg_env["status"] == "background"
        _assert_no_root_anywhere(bg_env, tmp_path)
        assert armed and armed[0]["data"]["output_dir"] == str(out_root)
        assert fg_env["data"]["output_dir"] == "jobs/dag-wake"
    finally:
        await store.close()
