"""Fix 3 tests: COMPLETED receipts and wake envelopes remind about unregistered workspace drafts."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
import yaml

from tests import _trust_doubles
from tests.helpers.state import make_job_store, seed_thread
from tests.service._toolyaml import write_tool_yaml
from topdown_agent.agent import run_wake
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import build_agent_tools
from topdown_agent.runtime import run_records
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.models import NodeFact
from topdown_agent.runtime.thread_store import ThreadStore
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.workspace import WorkspaceResolver

TID = "t-draft-notice"
CFG = {"configurable": {"thread_id": TID}}


class _FakeService:
    async def submit(self, *args: Any, **kwargs: Any):  # pragma: no cover
        raise NotImplementedError

    def list_tools(self) -> list[str]:
        return []

    def locate(self, spec: Any) -> tuple[str, str | None]:
        return "/bin/true", None


def _write_pack(root: Path, name: str) -> Path:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 1,
        "name": name,
        "version": "1.0",
        "label": "Demo Draft",
        "summary": "synthetic draft pack",
        "family": ["utility"],
        "default_binary": _trust_doubles.STAND_IN,
        "supported_input_extensions": [".txt"],
        "expected_output_patterns": ["*.out"],
        "params": [{"name": "threads", "type": "int", "default": 1, "primary": True,
                    "description": "threads"}],
        "command": {
            "param_style": "gnu",
            "inputs": [{"role": "items", "flag": "-i", "extensions": [".txt"]}],
            "output": {"name": "{stem}.out", "flag": "-o"},
        },
    }
    write_tool_yaml(d, yaml.safe_dump(manifest, sort_keys=False))
    return d


@pytest_asyncio.fixture
async def adapter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AgentAdapter:  # type: ignore[misc]
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    _trust_doubles.confirm(monkeypatch, tmp_path / "trust", _trust_doubles.STAND_IN)
    store = await make_job_store(tmp_path)
    jm = JobManager(
        service=_FakeService(), workspace_root=tmp_path,
        store=store, lineage_store=LineageStore(),
    )
    yield AgentAdapter(jm, _FakeService(), tmp_path)
    await store.close()


async def _run_single_step(
    adapter: AgentAdapter,
    monkeypatch: pytest.MonkeyPatch,
    ws: Path,
    tool_name: str,
    facts_payload: dict[str, Any] | None,
    *,
    status: str = "COMPLETED",
) -> tuple[dict, NodeFact]:
    edit_tool = next(t for t in build_agent_tools(adapter) if t.name == "edit_workflow")
    edited = json.loads(await edit_tool.ainvoke(
        {"new_tab": True, "ops": [{"op": "add_step", "step_id": "step_one", "tool": tool_name}]}, CFG))
    assert edited["ok"] is True, edited
    tab_id = edited["data"]["tab_id"]

    node_dir = ws / "run-1" / "step_one"
    if facts_payload is not None:
        rdir = run_records.run_dir(node_dir)
        rdir.mkdir(parents=True, exist_ok=True)
        (rdir / "facts.json").write_text(json.dumps(facts_payload), encoding="utf-8")

    node = NodeFact(
        node_id="nd-1", root_id="rt-1", parent_node_id=None,
        job_group_id="grp-draft-1", tool=tool_name,
        params={}, output_dir=str(node_dir),
        status=status, output_files=[],
    )
    step = SimpleNamespace(
        step_id="step_one", tool=tool_name, node_id="nd-1",
        status=status, error=None if status == "COMPLETED" else "boom", output_files=(),
    )
    ref = SimpleNamespace(
        job_group_id="grp-draft-1", status=status,
        output_dir=str(node_dir.parent),
        failed_at=None if status == "COMPLETED" else "step_one",
        steps=[step],
    )

    async def _fake_submit(**kwargs: Any):
        async def _done() -> Any:
            return ref

        return (
            {"job_group_id": "grp-draft-1", "node_id": "nd-1", "root_id": "rt-1",
             "template_id": "oneshot-draft", "output_dir": str(node_dir.parent)},
            asyncio.create_task(_done()),
        )

    monkeypatch.setattr(adapter, "submit_dag_oneshot", _fake_submit)
    monkeypatch.setattr(adapter, "query_job_group", AsyncMock(return_value=[node]))

    run_tool = next(t for t in build_agent_tools(adapter) if t.name == "run_workflow")
    env = json.loads(await run_tool.ainvoke(
        {"action": "start", "tab_id": tab_id, "scope": "all", "wait": True}, CFG))
    return env, node


@pytest.mark.asyncio
async def test_completed_unregistered_draft_notifies_in_sync_and_wake_envelopes(
    adapter: AgentAdapter, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    _write_pack(tmp_path / ".msryzen" / "toolpacks", "demo-draft-tool")
    env, node = await _run_single_step(
        adapter, monkeypatch, tmp_path, "demo-draft-tool",
        {
            "schema": 2,
            "facts_status": "ok",
            "output_summary": {
                "files": [{"path": str(tmp_path / "run-1/step_one/out.tsv"), "type": "tsv",
                           "records": 5, "counted": True}],
                "total_records": 5, "zero_record_files": [], "uncounted_files": [],
                "has_zero_records": False, "all_zero_records": False,
            },
        },
    )
    assert env["ok"] is True and env["status"] == "COMPLETED"
    assert "register_toolpack(path='.msryzen/toolpacks/demo-draft-tool')" in env["message"]
    assert "register_toolpack" in env["allowed_actions"]

    store = adapter._jm._store
    await seed_thread(store, TID)
    await store.ensure_lineage_root("rt-1", str(tmp_path / "sample.txt"), thread_id=TID)
    await store.insert_node(node)

    wake_env = await run_wake._envelope_from_store(
        lambda: store,
        {"job_id": "grp-draft-1", "submitted": "Submitted step_one", "workspace_root": str(tmp_path)},
    )
    assert wake_env["status"] == "COMPLETED"
    assert "register_toolpack(path='.msryzen/toolpacks/demo-draft-tool')" in wake_env["message"]
    assert "register_toolpack" in wake_env["allowed_actions"]

    # Also when an obligation omits workspace_root on a real JobStore (no fake store.workspace_root),
    # node metadata/path under <ws>/jobs/... still resolves the workspace cleanly.
    jobs_node_dir = tmp_path / "jobs" / "t" / "td" / "run-2" / "step_one"
    jobs_rdir = run_records.run_dir(jobs_node_dir)
    jobs_rdir.mkdir(parents=True, exist_ok=True)
    (jobs_rdir / "facts.json").write_text(json.dumps({
        "schema": 2,
        "facts_status": "ok",
        "output_summary": {
            "files": [{"path": str(jobs_node_dir / "out.tsv"), "type": "tsv", "records": 5, "counted": True}],
            "total_records": 5, "zero_record_files": [], "uncounted_files": [],
            "has_zero_records": False, "all_zero_records": False,
        },
    }), encoding="utf-8")
    await store.insert_node(NodeFact(
        node_id="nd-jobs-2", root_id="rt-1", parent_node_id=None,
        job_group_id="grp-draft-2", tool="demo-draft-tool",
        params={"_workspace_root": str(tmp_path)}, output_dir=str(jobs_node_dir),
        status="COMPLETED", output_files=[],
    ))
    wake_fallback_env = await run_wake._envelope_from_store(
        lambda: store,
        {"job_id": "grp-draft-2", "submitted": "Submitted step_one"},
    )
    assert wake_fallback_env["status"] == "COMPLETED"
    assert "register_toolpack(path='.msryzen/toolpacks/demo-draft-tool')" in wake_fallback_env["message"]
    assert "register_toolpack" in wake_fallback_env["allowed_actions"]


@pytest.mark.asyncio
async def test_zero_record_draft_suppresses_registration_notice(
    adapter: AgentAdapter, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    _write_pack(tmp_path / ".msryzen" / "toolpacks", "demo-zero-tool")
    env, _ = await _run_single_step(
        adapter, monkeypatch, tmp_path, "demo-zero-tool",
        {
            "schema": 2,
            "facts_status": "ok",
            "output_summary": {
                "files": [{"path": str(tmp_path / "run-1/step_one/empty.tsv"), "type": "tsv",
                           "records": 0, "counted": True, "required": True}],
                "total_records": 0,
                "zero_record_files": [str(tmp_path / "run-1/step_one/empty.tsv")],
                "uncounted_files": [],
                "has_zero_records": True,
                "all_zero_records": True,
            },
        },
    )
    assert env["status"] == "COMPLETED"
    assert "register_toolpack" not in env["message"]
    assert env["allowed_actions"] == ["run_workflow", "bash"]


@pytest.mark.asyncio
async def test_registered_and_builtin_tools_emit_no_registration_notice(
    adapter: AgentAdapter, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    # 1) Registered user toolpack under .msryzen/state/registry/toolpacks
    _write_pack(tmp_path / ".msryzen/state/registry" / "toolpacks", "demo-registered-tool")
    env_reg, _ = await _run_single_step(adapter, monkeypatch, tmp_path, "demo-registered-tool", None)
    assert env_reg["status"] == "COMPLETED"
    assert "register_toolpack" not in env_reg["message"]
    assert env_reg["allowed_actions"] == ["run_workflow", "bash"]

    # 2) Built-in tool in TOOL_SPECS
    builtin = next(iter(TOOL_SPECS))
    env_bi, _ = await _run_single_step(adapter, monkeypatch, tmp_path, builtin, None)
    assert env_bi["status"] == "COMPLETED"
    assert "register_toolpack" not in env_bi["message"]
    assert env_bi["allowed_actions"] == ["run_workflow", "bash"]


@pytest.mark.asyncio
async def test_multitab_batch_and_restart_surface_unregistered_draft_notice(
    adapter: AgentAdapter, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Multi-tab start (`batch_envelope`) and its restart recovery bubble draft notices once per pack."""
    _write_pack(tmp_path / ".msryzen" / "toolpacks", "demo-batch-draft")
    store = adapter._jm._store
    await seed_thread(store, TID, tmp_path)
    adapter._resolver = WorkspaceResolver(ThreadStore(store.database))
    raw_in = tmp_path / "batch.txt"
    raw_in.write_text("hello")
    edit_tool = next(t for t in build_agent_tools(adapter) if t.name == "edit_workflow")
    t1 = json.loads(await edit_tool.ainvoke(
        {"new_tab": True, "ops": [{"op": "add_step", "step_id": "step_one", "tool": "demo-batch-draft"}]},
        CFG,
    ))
    assert t1["ok"] is True, t1
    tab_a = t1["data"]["tab_id"]
    t2 = json.loads(await edit_tool.ainvoke(
        {"ops": [{"op": "clone_tab", "source_tab_id": tab_a, "title": "variant-b"}]},
        CFG,
    ))
    assert t2["ok"] is True, t2
    tab_b = t2["data"]["tab_id"]
    assert tab_a != tab_b

    await store.ensure_lineage_root("rt-batch", str(tmp_path / "batch.txt"), thread_id=TID)

    async def _submit_batch(**kwargs: Any):
        tab_id = kwargs["tab_id"]
        idx = 1 if tab_id == tab_a else 2
        jid = f"grp-batch-{idx}"
        node_dir = tmp_path / "jobs" / "t" / "td" / f"run-{idx}" / "step_one"
        rdir = run_records.run_dir(node_dir)
        rdir.mkdir(parents=True, exist_ok=True)
        (rdir / "facts.json").write_text(json.dumps({
            "schema": 2,
            "facts_status": "ok",
            "output_summary": {
                "files": [{"path": str(node_dir / "out.tsv"), "type": "tsv", "records": 3, "counted": True}],
                "total_records": 3, "zero_record_files": [], "uncounted_files": [],
                "has_zero_records": False, "all_zero_records": False,
            },
        }), encoding="utf-8")
        await store.insert_node(NodeFact(
            node_id=f"nd-batch-{idx}", root_id="rt-batch", parent_node_id=None,
            job_group_id=jid, tool="demo-batch-draft", params={},
            output_dir=str(node_dir), status="COMPLETED", output_files=[],
        ))
        step = SimpleNamespace(
            step_id="step_one", tool="demo-batch-draft", node_id=f"nd-batch-{idx}",
            status="COMPLETED", error=None, output_files=(),
        )
        ref = SimpleNamespace(
            job_group_id=jid, status="COMPLETED", output_dir=str(node_dir.parent),
            failed_at=None, steps=[step],
        )

        async def _done() -> Any:
            return ref

        return (
            {"job_group_id": jid, "node_id": f"nd-batch-{idx}", "root_id": "rt-batch",
             "template_id": "oneshot-draft", "output_dir": str(node_dir.parent)},
            asyncio.create_task(_done()),
        )

    async def _query_group(job_group_id: str) -> list[NodeFact]:
        return list(await store.list_nodes_by_job_group(job_group_id))

    monkeypatch.setattr(adapter, "submit_dag_oneshot", _submit_batch)
    monkeypatch.setattr(adapter, "query_job_group", _query_group)

    run_tool = next(t for t in build_agent_tools(adapter) if t.name == "run_workflow")
    env = json.loads(await run_tool.ainvoke(
        {"action": "start", "tab_ids": [tab_a, tab_b], "datasets": [str(raw_in)], "scope": "all", "wait": True},
        CFG,
    ))
    assert env.get("status") == "COMPLETED", env
    assert env["message"].count("Draft registration notice:") == 1
    assert "register_toolpack(path='.msryzen/toolpacks/demo-batch-draft')" in env["message"]
    assert "register_toolpack" in env["allowed_actions"]

    # Restart recovery via _envelope_from_store with batch obligation + real JobStore
    wake_batch = await run_wake._envelope_from_store(
        lambda: store,
        {
            "job_id": "batch_b1",
            "thread_id": TID,
            "workspace_root": str(tmp_path),
            "submitted": "Started 2 tabs",
            "batch": [
                {"tab_id": tab_a, "job_group_id": "grp-batch-1", "data": {}, "submitted": "tab A"},
                {"tab_id": tab_b, "job_group_id": "grp-batch-2", "data": {}, "submitted": "tab B"},
            ],
            "not_started": [],
        },
    )
    assert wake_batch["status"] == "COMPLETED"
    assert wake_batch["message"].count("Draft registration notice:") == 1
    assert "register_toolpack(path='.msryzen/toolpacks/demo-batch-draft')" in wake_batch["message"]
    assert "register_toolpack" in wake_batch["allowed_actions"]

    # Negative: registered/builtin multi-tab batch must not gain register_toolpack
    builtin = next(iter(TOOL_SPECS))
    t_reg_a = await run_wake.batch_envelope(
        batch_id="b-clean", thread_id=TID, store=store, submitted="S",
        runs=[
            {"tab_id": tab_a, "job_group_id": "g-clean-1",
             "envelope": {"status": "COMPLETED", "message": f"{builtin} done.", "allowed_actions": ["run_workflow", "bash"], "data": {}}},
            {"tab_id": tab_b, "job_group_id": "g-clean-2",
             "envelope": {"status": "COMPLETED", "message": f"{builtin} done.", "allowed_actions": ["run_workflow", "bash"], "data": {}}},
        ],
        not_started=[],
    )
    assert "register_toolpack" not in t_reg_a["message"]
    assert t_reg_a["allowed_actions"] == ["run_workflow", "bash"]


@pytest.mark.asyncio
async def test_decide_arms_run_wake_with_workspace_root_and_draft_notice(
    adapter: AgentAdapter, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """_decide (`retry_failed`) passes thread Workspace.root to run_wake.arm and surfaces draft notice on finish."""
    from topdown_agent.workspace import Workspace

    ws2 = tmp_path / "thread-ws"
    ws2.mkdir()
    _write_pack(ws2 / ".msryzen" / "toolpacks", "demo-decide-draft")
    store = adapter._jm._store
    await seed_thread(store, TID)
    await store.create_run(
        run_id="run-dec-1",
        thread_id=TID,
        panel="bottom-up",
        tab_id="tab-d1",
        job_group_id="grp-decide-1",
        plan={"steps": [{"step_id": "step_one", "tool": "demo-decide-draft"}]},
        metadata={"output_dir": str(ws2 / "jobs" / "t" / "bu" / "run-dec-1")},
    )
    node_dir = ws2 / "jobs" / "t" / "bu" / "run-dec-1" / "step_one"
    rdir = run_records.run_dir(node_dir)
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / "facts.json").write_text(json.dumps({
        "schema": 2,
        "facts_status": "ok",
        "output_summary": {
            "files": [{"path": str(node_dir / "out.tsv"), "type": "tsv", "records": 4, "counted": True}],
            "total_records": 4, "zero_record_files": [], "uncounted_files": [],
            "has_zero_records": False, "all_zero_records": False,
        },
    }), encoding="utf-8")
    node = NodeFact(
        node_id="nd-dec-1", root_id="rt-dec", parent_node_id=None,
        job_group_id="grp-decide-1", tool="demo-decide-draft", params={},
        output_dir=str(node_dir), status="COMPLETED", output_files=[],
    )
    await store.ensure_lineage_root("rt-dec", str(ws2 / "in.txt"), thread_id=TID)
    await store.insert_node(node)

    # Clear fallback attributes so _resolve_workspace_root MUST read Workspace.root from resolver.
    adapter._workspace_root = None  # type: ignore[assignment]
    adapter._jm._workspace_root = None  # type: ignore[assignment]
    adapter._resolver = SimpleNamespace(for_thread=AsyncMock(return_value=Workspace(str(ws2))))

    gate = asyncio.Event()

    async def _pending_retry():
        await gate.wait()
        return SimpleNamespace(
            job_group_id="grp-decide-1", status="COMPLETED",
            output_dir=str(node_dir.parent), failed_at=None,
            steps=[SimpleNamespace(
                step_id="step_one", tool="demo-decide-draft", node_id="nd-dec-1",
                status="COMPLETED", error=None, output_files=(),
            )],
        )

    adapter._tables.tasks["grp-decide-1"] = asyncio.create_task(_pending_retry())
    monkeypatch.setattr(adapter, "decide_run", AsyncMock(return_value={"pass": 2}))
    monkeypatch.setattr(adapter, "query_job_group", AsyncMock(return_value=[node]))
    monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "0.01")

    armed: dict[str, Any] = {}

    async def _fake_arm(task, **kwargs):
        armed["task"] = task
        armed.update(kwargs)
        return True

    monkeypatch.setattr(run_wake, "available", lambda: True)
    monkeypatch.setattr(run_wake, "arm", _fake_arm)

    run_tool = next(t for t in build_agent_tools(adapter) if t.name == "run_workflow")
    pending_env = json.loads(await run_tool.ainvoke(
        {"action": "retry_failed", "id": "grp-decide-1"}, CFG,
    ))
    assert pending_env["status"] == "background"
    assert armed["workspace_root"] == str(ws2.resolve())

    gate.set()
    await armed["task"]
    assert armed.get("report") is None
    done_env = await run_wake._envelope_from_store(
        lambda: store,
        {"job_id": "grp-decide-1", "workspace_root": armed["workspace_root"]},
    )
    assert done_env["status"] == "COMPLETED"
    assert "register_toolpack(path='.msryzen/toolpacks/demo-decide-draft')" in done_env["message"]
    assert "register_toolpack" in done_env["allowed_actions"]
