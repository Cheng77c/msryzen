"""L3-S5 tests: resumable workflow execution after backend stop or crash.

Covers L3 section 4.4 (decision boundary), section 4.5 (attacks C1-C6),
section 10 S5 acceptance (1)-(5), and D-420 / D-496 rulings.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
import pytest_asyncio
from langchain_core.messages import AIMessage

from tests.helpers.state import make_job_store, seed_thread, state_env
from topdown_agent.agent import goal_ledger
from topdown_agent.agent import graph as agent_graph
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.approval import approval_graph_key, build_run_workflow_approval
from topdown_agent.agent.tools.run_workflow import build_run_workflow_tools
from topdown_agent.agent.wake import WakePlan, plan_wake
from topdown_agent.runtime import (
    decision_seed,
    deletion_gate,
    identity,
    run_records,
    run_table,
    sample_manifest,
    state_db,
    supervision,
)
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.models import InputSpec, NodeFact, _utcnow
from topdown_agent.runtime.run_naming import group_dirname, step_dirname
from topdown_agent.service.models import ToolResult
from topdown_agent.service.registry import RegistryView
from topdown_agent.service.service import RunHandle
from topdown_agent.service.specs import ToolSpec

TH = "th-auto-resume"
PANEL = "bottom-up"
TAB = "tab-main"


def _make_fake_spec(name: str, *, fanout: bool = False) -> ToolSpec:
    return ToolSpec(
        name=name,
        default_binary=f"/bin/{name}",
        version="1.0",
        supported_input_extensions=(".mzML", ".out"),
        param_defs={},
        expected_output_patterns=("*.out",),
        build_command=lambda *a: [],
        fanout_with_upstream=fanout,
        capabilities=("spectra_producer",) if name == "s1" else (),
    )


class FakeWorkflowService:
    """In-memory tool service driving deterministic 3-step and sharded workflows."""

    def __init__(self, specs: dict[str, ToolSpec] | None = None) -> None:
        self.specs = specs or {n: _make_fake_spec(n) for n in ("s1", "s2", "s3")}
        self.calls: list[tuple[str, str]] = []
        self.fail_labels: set[str] = set()
        self.crash_labels: set[str] = set()
        self.block_label: str | None = None
        self.interrupt_on_cancel: bool = False
        self.blocked = asyncio.Event()
        self.release = asyncio.Event()
        self.release.set()
        self.handles: dict[str, RunHandle] = {}

    def build_view(self, _ws_root: Any = None, **_kw: Any) -> RegistryView:
        return RegistryView(tools=dict(self.specs), invalid={})

    def list_tools(self) -> list[str]:
        return list(self.specs)

    def locate(self, _spec: Any) -> tuple[str, str | None]:
        return "/bin/true", None

    async def submit(
        self,
        tool: str,
        input_specs: list[InputSpec],
        output_dir: Path,
        params: dict[str, Any] | None = None,
        **_kw: Any,
    ) -> RunHandle:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        run_id = uuid.uuid4().hex
        cancel = asyncio.Event()
        label = out_dir.name
        self.calls.append((tool, label))
        task = asyncio.create_task(
            self._run_step(tool, label, run_id, input_specs, out_dir, params or {}, cancel)
        )
        handle = RunHandle(run_id, tool, None, task, str(out_dir / f"{tool}.log"), cancel)
        handle._attach()
        self.handles[label] = handle
        return handle

    async def _run_step(
        self,
        tool: str,
        label: str,
        run_id: str,
        input_specs: list[InputSpec],
        out_dir: Path,
        params: dict[str, Any],
        cancel: asyncio.Event,
    ) -> ToolResult:
        started = _utcnow()
        (out_dir / f"{tool}.log").write_text("started\n", encoding="utf-8")
        if label == self.block_label or tool == self.block_label:
            (out_dir / "partial.tmp").write_text("half-baked", encoding="utf-8")
            self.blocked.set()
            w_rel = asyncio.create_task(self.release.wait())
            w_can = asyncio.create_task(cancel.wait())
            _, pending = await asyncio.wait({w_rel, w_can}, return_when=asyncio.FIRST_COMPLETED)
            for p in pending:
                p.cancel()
        if cancel.is_set():
            st = "failed" if self.interrupt_on_cancel else "cancelled"
            ec = "LOST" if self.interrupt_on_cancel else None
            return ToolResult(
                tool=tool, run_id=run_id, status=st, error_code=ec,
                output_dir=str(out_dir), output_files=(), params_used=params,
                exit_code=None, started_at=started, finished_at=_utcnow(), duration_seconds=0.0,
            )
        if label in self.crash_labels or tool in self.crash_labels:
            (out_dir / "partial.tmp").write_text("crashed-partial", encoding="utf-8")
            raise RuntimeError(f"simulated crash on {tool} ({label})")
        if label in self.fail_labels or tool in self.fail_labels:
            (out_dir / "failed.tmp").write_text("failed-partial", encoding="utf-8")
            return ToolResult(
                tool=tool, run_id=run_id, status="failed", error_code="STEP_FAIL",
                error_message=f"{label} failed", output_dir=str(out_dir), output_files=(),
                params_used=params, exit_code=1, started_at=started, finished_at=_utcnow(),
                duration_seconds=0.01,
            )
        prefix = label.replace("[", "_").replace("]", "")
        out_file = out_dir / f"{prefix}.out"
        payload = f"{tool}:{label}:" + ",".join(Path(i.path).name for i in input_specs)
        out_file.write_text(payload, encoding="utf-8")
        dig = identity.digest_path(out_file)
        manifest_rel = run_records.write_manifest(
            out_dir, run_id, {"outputs": [{"path": str(out_file), "sha256": dig[0] if dig else None}]},
        )
        return ToolResult(
            tool=tool, run_id=run_id, status="completed", output_dir=str(out_dir),
            output_files=(str(out_file),), params_used=params, exit_code=0,
            started_at=started, finished_at=_utcnow(), duration_seconds=0.01,
            metadata={"execution": {"manifest": manifest_rel}},
        )


def _auto_resume() -> Any:
    from topdown_agent.runtime import auto_resume

    return auto_resume


def _three_step_dag() -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    steps = [
        {"step_id": "s1", "tool": "s1", "params": {}},
        {"step_id": "s2", "tool": "s2", "params": {}},
        {"step_id": "s3", "tool": "s3", "params": {}},
    ]
    edges = [{"from": "s1", "to": "s2"}, {"from": "s2", "to": "s3"}]
    return steps, edges


def _sharded_dag() -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    steps = [
        {"step_id": "s1", "tool": "s1", "params": {}, "map_over": "samples"},
        {"step_id": "s2", "tool": "s2", "params": {}},
    ]
    edges = [{"from": "s1", "to": "s2"}]
    return steps, edges


@dataclass
class _Rig:
    tmp_path: Path
    ws: Path
    store: Any
    service: FakeWorkflowService
    jm: JobManager
    adapter: AgentAdapter
    raw_files: list[Path] = field(default_factory=list)


@contextlib.asynccontextmanager
async def _open_rig(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, sharded: bool = False,
):
    state_env(monkeypatch, tmp_path).mkdir(parents=True, exist_ok=True)
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    raw1 = ws / "S1.mzML"
    raw2 = ws / "S2.mzML"
    raw1.write_text("<mzML>mzml-1</mzML>", encoding="utf-8")
    raw2.write_text("<mzML>mzml-2</mzML>", encoding="utf-8")
    store = await make_job_store(tmp_path)
    await seed_thread(store, TH, ws)
    specs = {
        "s1": _make_fake_spec("s1"),
        "s2": _make_fake_spec("s2", fanout=sharded),
        "s3": _make_fake_spec("s3"),
    }
    service = FakeWorkflowService(specs)
    monkeypatch.setattr("topdown_agent.service.registry.view", service.build_view)
    jm = JobManager(service, ws, store, LineageStore())
    adapter = AgentAdapter(jm, service, ws)
    try:
        yield _Rig(
            tmp_path=tmp_path, ws=ws, store=store, service=service,
            jm=jm, adapter=adapter, raw_files=[raw1, raw2],
        )
    finally:
        service.release.set()
        for t in list(jm.pipeline_tables.tasks.values()):
            t.cancel()
        if jm.pipeline_tables.tasks:
            await asyncio.gather(*jm.pipeline_tables.tasks.values(), return_exceptions=True)
        if jm._watchers:
            await asyncio.gather(*list(jm._watchers.values()), return_exceptions=True)
        await store.close()
        await state_db.aclose_stores()


@pytest_asyncio.fixture
async def rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    async with _open_rig(tmp_path, monkeypatch, sharded=False) as built:
        yield built


@pytest_asyncio.fixture
async def sharded_rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    async with _open_rig(tmp_path, monkeypatch, sharded=True) as built:
        yield built


async def _wait_tasks(jm: JobManager, group_id: str, timeout: float = 5.0) -> None:
    for _ in range(int(timeout / 0.02)):
        task = jm.pipeline_tables.tasks.get(group_id)
        if task is not None and task.done():
            await task
            return
        await asyncio.sleep(0.02)


async def _outbox_rows(store: Any, thread_id: str) -> list[dict[str, Any]]:
    sql = "SELECT * FROM wake_outbox WHERE thread_id = ? ORDER BY created_at, notice_id"
    async with store.read() as db, db.execute(sql, (thread_id,)) as cur:
        return [dict(r) for r in await cur.fetchall()]


async def _mark_interrupted(
    rig: _Rig, run_id: str, *, error_code: str = run_table.BACKEND_SHUTDOWN,
    attempt: int | None = None, plan_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    await rig.store.transition_run(run_id=run_id, to=run_table.INTERRUPTED, error_code=error_code)
    async with rig.store.transaction() as db:
        await db.execute("UPDATE runs SET error_code = ? WHERE run_id = ?", (error_code, run_id))
        if attempt is not None:
            await db.execute("UPDATE runs SET attempt = ? WHERE run_id = ?", (attempt, run_id))
        if plan_override is not None:
            await db.execute(
                "UPDATE runs SET plan_json = ? WHERE run_id = ?",
                (json.dumps(plan_override), run_id),
            )
    row = await rig.store.get_run(run_id=run_id)
    assert row is not None
    return row


async def _seed_request(store: Any, thread_id: str, request_id: str) -> None:
    async with store.transaction() as db:
        await db.execute(
            "INSERT OR IGNORE INTO agent_request (request_id, thread_id, opened_by, state, created_at, updated_at) "
            "VALUES (?, ?, 'goal', 'waiting_background', ?, ?)",
            (request_id, thread_id, _utcnow(), _utcnow()),
        )


async def _wait_step_node(store: Any, group_id: str, step_prefix: str) -> None:
    for _ in range(100):
        nodes = await store.list_nodes_by_job_group(group_id)
        if any(
            (n.metadata or {}).get("workflow_step_id", "").startswith(step_prefix)
            and n.status == "RUNNING"
            for n in nodes
        ):
            return
        await asyncio.sleep(0.02)


async def _submit_and_interrupt_step2(
    rig: _Rig, *, raw_count: int = 1, notify: int = 1, request_id: str | None = "req-1",
) -> tuple[str, str, Path]:
    if request_id:
        await _seed_request(rig.store, TH, request_id)
    steps, edges = _three_step_dag()
    rig.service.block_label = "s2"
    rig.service.release.clear()
    await rig.store.save_graph_doc(TH, {
        "schema_version": 3,
        "active_panel": PANEL,
        "tabs": [{
            "tab_id": TAB, "panel": PANEL, "title": "Main",
            "steps": steps, "edges": edges,
            "raw_paths": [str(p) for p in rig.raw_files[:raw_count]],
            "fasta_path": None, "dataset_context": {},
        }],
    })
    pre_ref, task = await rig.adapter.submit_dag_oneshot(
        steps=steps, edges=edges,
        raw_paths=[str(p) for p in rig.raw_files[:raw_count]],
        fasta_path=None, overrides=None, idempotency_key=None, thread_id=TH, panel=PANEL, tab_id=TAB,
        request_id=request_id, by_user=True,
    )
    run_id = (await rig.store.get_run(job_group_id=pre_ref["job_group_id"]))["run_id"]
    if notify:
        await rig.store.mark_backgrounded(run_id)
    await asyncio.wait_for(rig.service.blocked.wait(), timeout=3.0)
    await _wait_step_node(rig.store, pre_ref["job_group_id"], "s2")
    await rig.store.transition_run(run_id=run_id, to=run_table.INTERRUPTED, error_code=run_table.BACKEND_SHUTDOWN)
    rig.service.interrupt_on_cancel = True
    if (h := rig.service.handles.get("s2")) is not None:
        h.cancel()
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError, RuntimeError):
        await task
    if (watchers := list(rig.jm._watchers.values())):
        await asyncio.gather(*watchers, return_exceptions=True)
    rig.service.interrupt_on_cancel = False
    rig.service.block_label = None
    rig.service.release.set()
    run = await rig.store.get_run(run_id=run_id)
    meta = await rig.store.get_run_metadata(run_id)
    base = Path(meta["output_dir"]) / group_dirname(meta["oneshot_id"], pre_ref["job_group_id"])
    # Ensure step 2 node is marked failed/interrupted as closeout would on restart.
    nodes = await rig.store.list_nodes_by_job_group(pre_ref["job_group_id"])
    for n in nodes:
        if n.status not in ("COMPLETED", "FAILED", "CANCELLED"):
            await rig.store.finalize_node(n.node_id, ToolResult(
                tool=n.tool, run_id=n.run_id or "", status="failed",
                error_code="LOST", error_message="backend stopped",
                output_dir=n.output_dir or "", output_files=(), params_used={},
                exit_code=None, started_at=_utcnow(), finished_at=_utcnow(), duration_seconds=0.0,
            ))
    return run["run_id"], pre_ref["job_group_id"], base


# ── S5 acceptance (1): 3-step interrupt at step 2 -> resume ─────────────────

@pytest.mark.asyncio
async def test_s5_accept_1_resume_after_step2_interrupt_reuses_step1_and_rotates_dir(rig: _Rig) -> None:
    """L3 section 10 S5 (1): step 1 is reused with no new node; step 2 moves to .attempt-1 and reruns."""
    run_id, group_id, base = await _submit_and_interrupt_step2(rig)
    plan = await rig.store.get_run_plan(run_id)
    assert "input_digests" in plan, "create_run must record plan_json['input_digests']"

    calls_before = list(rig.service.calls)
    resumed = await _auto_resume().resume_startup(rig.jm)
    assert run_id in resumed
    # Non-blocking: resume_startup schedules background task rather than waiting on step completion.
    await _wait_tasks(rig.jm, group_id, timeout=5.0)

    final_run = await rig.store.get_run(run_id=run_id)
    assert final_run["state"] == run_table.COMPLETED
    assert final_run["attempt"] == 2
    assert final_run["finished_at"] is not None

    nodes = await rig.store.list_nodes_by_job_group(group_id)
    s1_nodes = [n for n in nodes if (n.metadata or {}).get("workflow_step_id") == "s1"]
    s2_nodes = [n for n in nodes if (n.metadata or {}).get("workflow_step_id") == "s2"]
    s3_nodes = [n for n in nodes if (n.metadata or {}).get("workflow_step_id") == "s3"]
    assert len(s1_nodes) == 1 and s1_nodes[0].status == "COMPLETED"
    assert len(s2_nodes) == 2 and s2_nodes[-1].status == "COMPLETED"
    assert len(s3_nodes) == 1 and s3_nodes[0].status == "COMPLETED"
    assert ("s1", "s1") not in rig.service.calls[len(calls_before):]
    assert (base / "s2.attempt-1" / "partial.tmp").read_text() == "half-baked"
    assert (base / "s2" / "s2.out").exists() and not (base / "s2" / "partial.tmp").exists()
    outbox = await _outbox_rows(rig.store, TH)
    resumed_rows = [r for r in outbox if r["event"] == "resumed"]
    assert len(resumed_rows) == 1
    assert plan_wake(resumed_rows[0], None, None, None, attempt_advanced=False) == WakePlan(deliver="history")


# ── S5 acceptance (2) & D-420 Ruling 1: changed or missing input digests ────

@pytest.mark.asyncio
async def test_s5_accept_2_changed_inputs_skips_auto_resume_and_updates_outbox(rig: _Rig) -> None:
    """L3 section 10 S5 (2): modified input skips auto-resume and annotates wake_outbox."""
    run_id, _group_id, _base = await _submit_and_interrupt_step2(rig)
    rig.raw_files[0].write_text("<mzML>modified-mzml-during-downtime</mzML>", encoding="utf-8")

    resumed = await _auto_resume().resume_startup(rig.jm)
    assert resumed == []
    run = await rig.store.get_run(run_id=run_id)
    assert run["state"] == run_table.INTERRUPTED
    rows = [r for r in await _outbox_rows(rig.store, TH) if r["event"] == "interrupted"]
    assert len(rows) == 1
    facts = json.loads(rows[0]["facts_json"])
    assert facts["resumable"] is True
    assert str(rig.raw_files[0]) in facts["changed_inputs"]


@pytest.mark.asyncio
async def test_legacy_run_without_input_digests_never_auto_resumes(rig: _Rig) -> None:
    """D-420 Ruling 1: runs without plan_json['input_digests'] only notify, never auto-resume."""
    run_id, _group_id, _base = await _submit_and_interrupt_step2(rig)
    plan = await rig.store.get_run_plan(run_id)
    plan.pop("input_digests", None)
    await _mark_interrupted(rig, run_id, plan_override=plan)

    assert await _auto_resume().resume_startup(rig.jm) == []
    assert (await rig.store.get_run(run_id=run_id))["state"] == run_table.INTERRUPTED


# ── S5 acceptance (3) & C6: attempt limit ───────────────────────────────────

@pytest.mark.asyncio
async def test_s5_accept_3_c6_stops_auto_resume_at_attempt_3(rig: _Rig) -> None:
    """L3 section 4.5 C6 & S5 (3): attempt >= 3 refuses auto-resume, keeps INTERRUPTED, and updates outbox."""
    run_id, _group_id, _base = await _submit_and_interrupt_step2(rig)
    async with rig.store.transaction() as db:
        await db.execute("UPDATE runs SET attempt = 3 WHERE run_id = ?", (run_id,))
    assert await _auto_resume().resume_startup(rig.jm) == []
    row = await rig.store.get_run(run_id=run_id)
    assert row["state"] == run_table.INTERRUPTED and row["attempt"] == 3
    rows = [r for r in await _outbox_rows(rig.store, TH) if r["event"] == "interrupted"]
    assert len(rows) == 1
    facts = json.loads(rows[0]["facts_json"])
    assert facts["resumable"] is True and facts["attempt"] == 3
    assert "limit" in facts["reason"].lower()


@pytest.mark.asyncio
async def test_p2_auto_resume_allows_attempt_2_boundary(rig: _Rig) -> None:
    """P2 C6 boundary: attempt=2 is still below limit 3 and auto-resumes to completion."""
    run_id, group_id, _base = await _submit_and_interrupt_step2(rig)
    async with rig.store.transaction() as db:
        await db.execute("UPDATE runs SET attempt = 2 WHERE run_id = ?", (run_id,))
    assert run_id in await _auto_resume().resume_startup(rig.jm)
    await _wait_tasks(rig.jm, group_id, timeout=5.0)
    row = await rig.store.get_run(run_id=run_id)
    assert row["state"] == run_table.COMPLETED and row["attempt"] == 3


# ── S5 acceptance (4) & C3: interrupt in second pass preserves excluded ─────

async def _seed_samples_tab(rig: _Rig, steps: list[dict[str, Any]], edges: list[dict[str, str]]) -> None:
    m = await sample_manifest.create_manifest(
        rig.store,
        project_key=str(rig.ws.resolve()),
        name=f"sm-{uuid.uuid4().hex[:8]}",
        rows=[
            {"file": str(rig.raw_files[0]), "sample_key": "S1"},
            {"file": str(rig.raw_files[1]), "sample_key": "S2"},
        ],
        origin="user",
    )
    await rig.store.save_graph_doc(TH, {
        "schema_version": 3,
        "active_panel": PANEL,
        "tabs": [{
            "tab_id": TAB, "panel": PANEL, "title": "Main",
            "steps": steps, "edges": edges,
            "raw_paths": [str(p) for p in rig.raw_files],
            "fasta_path": None, "dataset_context": {},
            "samples": {"manifest_id": m["manifest_id"], "version": m["version"], "excluded": []},
        }],
    })


@pytest.mark.asyncio
async def test_s5_accept_4_c3_second_pass_interrupt_keeps_excluded_samples(rig: _Rig) -> None:
    """L3 section 4.5 C3 & S5 (4): resume after second-pass interrupt keeps excluded samples out."""
    steps, edges = _sharded_dag()
    await _seed_samples_tab(rig, steps, edges)
    rig.service.fail_labels.add(step_dirname("s1", "S2"))
    pre_ref, task = await rig.adapter.submit_dag_oneshot(
        steps=steps, edges=edges, raw_paths=[str(p) for p in rig.raw_files],
        fasta_path=None, overrides=None, idempotency_key=None, thread_id=TH, panel=PANEL, tab_id=TAB, by_user=True,
    )
    await task
    group_id = pre_ref["job_group_id"]
    run = await rig.store.get_run(job_group_id=group_id)
    assert run["state"] == run_table.NEEDS_DECISION

    # Exclude S2 and start pass 2, then interrupt during aggregating s2.
    rig.service.fail_labels.clear()
    rig.service.block_label = "s2"
    rig.service.release.clear()
    await rig.adapter.decide_run(group_id, "exclude_and_continue", exclude=["S2"], expect_pass=1)
    await asyncio.wait_for(rig.service.blocked.wait(), timeout=3.0)
    await _wait_step_node(rig.store, group_id, "s2")
    await rig.store.transition_run(run_id=run["run_id"], to=run_table.INTERRUPTED, error_code=run_table.BACKEND_CRASH)
    rig.service.interrupt_on_cancel = True
    if (h := rig.service.handles.get("s2")) is not None:
        h.cancel()
    rig.jm.pipeline_tables.tasks[group_id].cancel()
    with contextlib.suppress(asyncio.CancelledError, RuntimeError):
        await rig.jm.pipeline_tables.tasks[group_id]
    if (watchers := list(rig.jm._watchers.values())):
        await asyncio.gather(*watchers, return_exceptions=True)
    rig.service.interrupt_on_cancel = False
    for n in await rig.store.list_nodes_by_job_group(group_id):
        if n.status not in ("COMPLETED", "FAILED", "CANCELLED"):
            await rig.store.finalize_node(n.node_id, ToolResult(
                tool=n.tool, run_id=n.run_id or "", status="failed", error_code="LOST",
                output_dir=n.output_dir or "", output_files=(), params_used={},
                exit_code=None, started_at=_utcnow(), finished_at=_utcnow(), duration_seconds=0.0,
            ))
    rig.service.block_label = None
    rig.service.release.set()
    rig.service.calls.clear()

    await _auto_resume().resume_startup(rig.jm)
    await _wait_tasks(rig.jm, group_id, timeout=5.0)
    final_run = await rig.store.get_run(run_id=run["run_id"])
    assert final_run["state"] == run_table.COMPLETED
    assert all("S2" not in label for _, label in rig.service.calls), f"S2 re-included: {rig.service.calls}"


# ── S5 acceptance (5) & C1 & C2: concurrency & tab active lock ──────────────

@pytest.mark.asyncio
async def test_c1_resume_blocked_when_tab_has_active_run(
    rig: _Rig, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """L3 section 4.5 C1 & P0: RunActive refuses before any dir rename or process check."""
    run_id, group_id, base = await _submit_and_interrupt_step2(rig)
    proc_calls: list[Any] = []

    async def _alive(ident: Any) -> bool:
        proc_calls.append(("alive", ident))
        return False

    async def _term(ident: Any) -> dict[str, Any]:
        proc_calls.append(("term", ident))
        return {"killed": False}

    monkeypatch.setattr(supervision, "is_alive", _alive)
    monkeypatch.setattr(supervision, "terminate_residual", _term)
    async with rig.store.transaction() as db:
        await run_table.insert_run(
            db, run_id="other-active", job_group_id="g-other-active", thread_id=TH,
            panel=PANEL, tab_id=TAB, plan={"steps": [], "edges": []},
        )
    with pytest.raises(run_table.RunActive):
        await rig.store.resume_run(run_id)
    with pytest.raises(run_table.RunActive):
        await rig.adapter.resume_run(group_id, actor="user", entry="rest")
    assert await _auto_resume().resume_startup(rig.jm) == []
    assert (await rig.store.get_run(run_id=run_id))["state"] == run_table.INTERRUPTED
    assert (base / "s2" / "partial.tmp").read_text() == "half-baked"
    assert not (base / "s2.attempt-1").exists()
    assert proc_calls == []


@pytest.mark.asyncio
async def test_s5_accept_5_c2_concurrent_auto_and_manual_resume_only_one_wins(
    rig: _Rig, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """L3 section 4.5 C2, P0 & S5 (5): only the CAS winner archives incomplete step dirs."""
    run_id, group_id, base = await _submit_and_interrupt_step2(rig)
    ar = _auto_resume()
    orig_archive = ar.archive_incomplete_step_dirs
    archive_calls = 0

    async def _counting_archive(*args: Any, **kwargs: Any) -> list[Path]:
        nonlocal archive_calls
        archive_calls += 1
        return await orig_archive(*args, **kwargs)

    monkeypatch.setattr(ar, "archive_incomplete_step_dirs", _counting_archive)
    r1, r2 = await asyncio.gather(
        ar.resume_startup(rig.jm),
        rig.adapter.resume_run(group_id, actor="user", entry="rest"),
        return_exceptions=True,
    )
    await _wait_tasks(rig.jm, group_id, timeout=5.0)
    final_run = await rig.store.get_run(run_id=run_id)
    assert final_run["state"] == run_table.COMPLETED
    assert final_run["attempt"] == 2
    assert isinstance(r1, list) and isinstance(r2, dict) or (isinstance(r1, list) and isinstance(r2, Exception))
    wins = (1 if isinstance(r1, list) and run_id in r1 else 0) + (0 if isinstance(r2, Exception) else 1)
    assert wins == 1
    assert archive_calls == 1
    assert (base / "s2.attempt-1" / "partial.tmp").read_text() == "half-baked"
    assert not (base / "s2.attempt-2").exists()


def test_p0_prepare_resume_step_dir_handles_collision_and_oserror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0: concurrent attempt-dir name collisions advance to next attempt; fatal OSError surfaces."""
    import errno

    from topdown_agent.runtime import run_io
    ar, step_out = _auto_resume(), tmp_path / "s2"
    step_out.mkdir()
    (step_out / "partial.tmp").write_text("half-baked", encoding="utf-8")
    orig_rename, counts = run_io.os.rename, [0, 0]
    def _racy_rename(src: Any, dst: Any, **kw: Any) -> None:
        if kw.get("src_dir_fd") is not None and src == step_out.name and dst == "s2.attempt-1" and counts[0] == 0:
            counts[0] += 1
            raise OSError(errno.ENOTEMPTY, "Directory not empty")
        orig_rename(src, dst, **kw)
    monkeypatch.setattr(run_io.os, "rename", _racy_rename)
    ar.prepare_resume_step_dir(step_out)
    assert (tmp_path / "s2.attempt-2" / "partial.tmp").read_text() == "half-baked"
    assert step_out.is_dir() and not any(step_out.iterdir())
    def _denied(src: Any, dst: Any, **kw: Any) -> None:
        if kw.get("src_dir_fd") is not None:
            counts[1] += 1
            raise PermissionError(errno.EACCES, "Permission denied")
        orig_rename(src, dst, **kw)
    monkeypatch.setattr(run_io.os, "rename", _denied)
    (step_out / "more.tmp").write_text("x", encoding="utf-8")
    with pytest.raises(OSError, match="archive|Permission denied"):
        ar.prepare_resume_step_dir(step_out)
    assert counts == [1, 1]


# ── C4 & C5: tampered reused output and residual alive process ──────────────

@pytest.mark.asyncio
async def test_c4_tampered_step1_output_reruns_step1_on_resume(rig: _Rig) -> None:
    """L3 section 4.5 C4: step 1 output rewritten on disk during downtime is re-run, not reused."""
    _run_id, group_id, base = await _submit_and_interrupt_step2(rig)
    out_file = base / "s1" / "s1.out"
    assert out_file.exists()
    out_file.write_text("tampered-by-hand", encoding="utf-8")

    rig.service.calls.clear()
    await _auto_resume().resume_startup(rig.jm)
    await _wait_tasks(rig.jm, group_id, timeout=5.0)
    assert ("s1", "s1") in rig.service.calls
    assert out_file.read_text(encoding="utf-8") != "tampered-by-hand"


@pytest.mark.asyncio
async def test_c4_tampered_shard_output_reruns_tampered_shard(sharded_rig: _Rig) -> None:
    """L3 section 4.5 C4: tampered or deleted shard product in resume_shards is detected and rerun."""
    rig = sharded_rig
    steps, edges = _sharded_dag()
    await _seed_samples_tab(rig, steps, edges)
    await _seed_request(rig.store, TH, "req-shard-c4")
    rig.service.block_label = step_dirname("s1", "S2")
    rig.service.release.clear()
    pre_ref, task = await rig.adapter.submit_dag_oneshot(
        steps=steps, edges=edges, raw_paths=[str(p) for p in rig.raw_files],
        fasta_path=None, overrides=None, idempotency_key=None, thread_id=TH, panel=PANEL, tab_id=TAB,
        request_id="req-shard-c4", by_user=True,
    )
    group_id = pre_ref["job_group_id"]
    run_id = (await rig.store.get_run(job_group_id=group_id))["run_id"]
    await rig.store.mark_backgrounded(run_id)
    await asyncio.wait_for(rig.service.blocked.wait(), timeout=3.0)
    await _wait_step_node(rig.store, group_id, "s1[S2]")
    await rig.store.transition_run(run_id=run_id, to=run_table.INTERRUPTED, error_code=run_table.BACKEND_SHUTDOWN)
    rig.service.interrupt_on_cancel = True
    if (h := rig.service.handles.get(step_dirname("s1", "S2"))) is not None:
        h.cancel()
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError, RuntimeError):
        await task
    if (watchers := list(rig.jm._watchers.values())):
        await asyncio.gather(*watchers, return_exceptions=True)
    rig.service.interrupt_on_cancel = False
    rig.service.block_label = None
    rig.service.release.set()

    nodes = await rig.store.list_nodes_by_job_group(group_id)
    s1_s1 = next(n for n in nodes if (n.metadata or {}).get("workflow_step_id") == "s1[S1]")
    shard_out = Path(s1_s1.output_files[0])
    assert shard_out.exists()
    shard_out.write_text("tampered-shard-bytes", encoding="utf-8")

    rig.service.calls.clear()
    assert run_id in await _auto_resume().resume_startup(rig.jm)
    await _wait_tasks(rig.jm, group_id, timeout=5.0)
    assert ("s1", step_dirname("s1", "S1")) in rig.service.calls
    assert shard_out.read_text(encoding="utf-8") != "tampered-shard-bytes"


@pytest.mark.asyncio
async def test_c5_live_residual_process_prevents_unclean_rename(
    rig: _Rig, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """L3 section 4.5 C5: alive residual step process must be checked before renaming dir."""
    run_id, group_id, base = await _submit_and_interrupt_step2(rig)
    nodes = await rig.store.list_nodes_by_job_group(group_id)
    s2_node = next(n for n in nodes if (n.metadata or {}).get("workflow_step_id") == "s2")
    terminated: list[Any] = []

    async def _is_alive(_ident: Any) -> bool:
        return not terminated

    async def _term(ident: Any) -> dict[str, Any]:
        terminated.append(ident or "checked")
        return {"killed": True}

    monkeypatch.setattr(supervision, "is_alive", _is_alive)
    monkeypatch.setattr(supervision, "terminate_residual", _term)
    await _auto_resume().archive_incomplete_step_dirs(rig.store, [s2_node])
    assert terminated
    assert (base / "s2.attempt-1").is_dir()


# ── L3 section 4.4 decision boundary + D-420 Rulings 2 & 3 ──────────────────

@pytest.mark.asyncio
async def test_p1_other_live_owner_skips_startup_auto_resume(
    rig: _Rig, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """L3 section 2.7 A10 & P1: skip startup auto-resume while another owner process is still alive."""
    run_id, group_id, _base = await _submit_and_interrupt_step2(rig)
    async with rig.store.transaction() as db:
        await db.execute("UPDATE runs SET owner_pid = 999998, owner_ctime = 1.0 WHERE run_id = ?", (run_id,))
    monkeypatch.setattr(supervision, "other_live_owner", lambda pid, _ct: pid == 999998)
    assert await _auto_resume().resume_startup(rig.jm) == []
    assert (await rig.store.get_run(run_id=run_id))["state"] == run_table.INTERRUPTED
    assert not [r for r in await _outbox_rows(rig.store, TH) if r["event"] == "resumed"]

    monkeypatch.setattr(supervision, "other_live_owner", lambda _p, _c: False)
    assert run_id in await _auto_resume().resume_startup(rig.jm)
    await _wait_tasks(rig.jm, group_id, timeout=5.0)
    assert (await rig.store.get_run(run_id=run_id))["state"] == run_table.COMPLETED


@pytest.mark.asyncio
async def test_p1_content_hash_reused_step_dir_not_rotated_when_missing_from_manifest(rig: _Rig) -> None:
    """P1: defer prepare_resume_step_dir until after reuse/halt checks so reused dirs stay intact."""
    rig.service.specs["s1"] = replace(rig.service.specs["s1"], reuse_completed_runs=True)
    run_id, group_id, base = await _submit_and_interrupt_step2(rig)
    run_json = base / ".run" / "run.json"
    run_json.parent.mkdir(parents=True, exist_ok=True)
    run_json.write_text(
        json.dumps({"steps": [{"step_id": "s1", "status": "RUNNING"}]}),
        encoding="utf-8",
    )

    rig.service.calls.clear()
    assert run_id in await _auto_resume().resume_startup(rig.jm)
    await _wait_tasks(rig.jm, group_id, timeout=5.0)

    assert (await rig.store.get_run(run_id=run_id))["state"] == run_table.COMPLETED
    assert ("s1", "s1") not in rig.service.calls
    assert not (base / "s1.attempt-1").exists()
    assert (base / "s1" / "s1.out").exists()


@pytest.mark.asyncio
async def test_executor_lost_non_workflow_and_deletion_gate_not_auto_resumed(rig: _Rig) -> None:
    """L3 section 4.4: EXECUTOR_LOST, non-workflow kinds, and deleting threads stay untouched."""
    run_id, _group_id, _base = await _submit_and_interrupt_step2(rig)
    await _mark_interrupted(rig, run_id, error_code=run_table.EXECUTOR_LOST)
    await rig.store.create_job_run(
        run_id="bash-int", kind="bash", thread_id=TH,
        options={"state": run_table.RUNNING, "notify": 1, "plan": {"cmd": "ls"}},
    )
    await rig.store.transition_run(run_id="bash-int", to=run_table.INTERRUPTED, error_code=run_table.BACKEND_SHUTDOWN)
    assert await _auto_resume().resume_startup(rig.jm) == []

    await _mark_interrupted(rig, run_id, error_code=run_table.BACKEND_SHUTDOWN)
    deletion_gate.mark(TH)
    try:
        assert await _auto_resume().resume_startup(rig.jm) == []
    finally:
        deletion_gate.unmark(TH)


@pytest.mark.asyncio
async def test_corrupt_plan_marks_resume_impossible_and_enqueues_without_notify(rig: _Rig) -> None:
    """L3 section 4.4 & D-420 Ruling 2: unreadable plan -> FAILED(RESUME_IMPOSSIBLE) + final outbox."""
    await _seed_request(rig.store, TH, "req-bad")
    await rig.store.create_run(
        run_id="bad-plan", thread_id=TH, panel=PANEL, tab_id=TAB,
        job_group_id="g-bad-plan", plan={}, request_id="req-bad",
    )
    async with rig.store.transaction() as db:
        await run_table.apply_transition(
            db, "bad-plan", run_table.INTERRUPTED, error_code=run_table.BACKEND_CRASH,
        )
        await db.execute("UPDATE runs SET plan_json = '{\"steps\": \"unreadable\"}' WHERE run_id = 'bad-plan'")

    assert await _auto_resume().resume_startup(rig.jm) == []
    row = await rig.store.get_run(run_id="bad-plan")
    assert row["state"] == run_table.FAILED and row["error_code"] == "RESUME_IMPOSSIBLE"
    finals = [r for r in await _outbox_rows(rig.store, TH) if r["event"] == "final" and r["run_id"] == "bad-plan"]
    assert len(finals) == 1


@pytest.mark.asyncio
async def test_d420_ruling_3_partial_shards_without_sample_manifest(sharded_rig: _Rig) -> None:
    """D-420 Ruling 3: partial sharded step without samples is not marked done."""
    rig = sharded_rig
    steps, edges = _sharded_dag()
    rig.service.block_label = step_dirname("s2", "S2")
    rig.service.release.clear()
    # Submit workflow with root fanout over raw files and samples=None.
    await rig.store.create_run(
        run_id="r-noman", thread_id=TH, panel=PANEL, tab_id=TAB, job_group_id="g-noman",
        plan={
            "source": "inline", "tab_version": None, "steps": steps, "edges": edges,
            "raw_paths": [str(p) for p in rig.raw_files],
            "abs_raws": [str(p) for p in rig.raw_files],
            "abs_fasta": None, "reused": {}, "overrides": {}, "annotation_path": None,
        },
        metadata={"oneshot_id": "oneshot-g-noman", "output_dir": str(rig.ws / "jobs")},
    )
    await rig.store.ensure_lineage_root("r-root", str(rig.raw_files[0]), thread_id=TH)
    await rig.store.insert_node(NodeFact(
        node_id="n-s1", root_id="r-root", parent_node_id=None, job_group_id="g-noman",
        tool="s1", status="COMPLETED", output_dir=str(rig.ws / "jobs" / "s1"),
        output_files=[str(rig.ws / "S1.out"), str(rig.ws / "S2.out")],
        metadata={"workflow_step_id": "s1"},
    ))
    await rig.store.insert_node(NodeFact(
        node_id="n-s2-1", root_id="r-root", parent_node_id="n-s1", job_group_id="g-noman",
        tool="s2", status="COMPLETED", output_dir=str(rig.ws / "jobs" / step_dirname("s2", "S1")),
        output_files=[str(rig.ws / "jobs" / step_dirname("s2", "S1") / "s2_S1.out")],
        metadata={"workflow_step_id": "s2[S1]"},
    ))
    await rig.store.insert_node(NodeFact(
        node_id="n-s2-2", root_id="r-root", parent_node_id="n-s1", job_group_id="g-noman",
        tool="s2", status="FAILED", error_code="LOST", output_dir=str(rig.ws / "jobs" / step_dirname("s2", "S2")),
        metadata={"workflow_step_id": "s2[S2]"},
    ))

    seed = await decision_seed.load_seed(
        rig.store, "g-noman", {"failed": [], "skipped_steps": []},
        action="retry_failed", excluded=[], pass_no=2, manifest=None,
    )
    assert seed.seeds["s1"]["done"] is True
    assert seed.seeds["s2"]["done"] is False
    assert list(seed.seeds["s2"]["shards"].keys()) == ["S1"]

    # Also when shard S2 never inserted a node before interruption, expected_shards keeps done=False.
    await rig.store.create_run(
        run_id="r-noman2", thread_id=TH, panel=PANEL, tab_id="tab-2", job_group_id="g-noman2",
        plan={"steps": steps, "edges": edges, "abs_raws": [str(p) for p in rig.raw_files]},
        metadata={"oneshot_id": "oneshot-g-noman2", "output_dir": str(rig.ws / "jobs")},
    )
    await rig.store.insert_node(NodeFact(
        node_id="n2-s2-1", root_id="r-root", parent_node_id=None, job_group_id="g-noman2",
        tool="s2", status="COMPLETED", output_dir=str(rig.ws / "jobs" / step_dirname("s2", "S1")),
        output_files=[str(rig.ws / "jobs" / step_dirname("s2", "S1") / "s2_S1.out")],
        metadata={"workflow_step_id": "s2[S1]"},
    ))
    seed2 = await decision_seed.load_seed(
        rig.store, "g-noman2", {"failed": [], "skipped_steps": []},
        action="retry_failed", excluded=[], pass_no=2, manifest=None,
        expected_shards={"s2": ["S1", "S2"]},
    )
    assert seed2.seeds["s2"]["done"] is False

    row = await rig.store.get_run(run_id="r-noman")
    plan = await rig.store.get_run_plan("r-noman")
    graph = await rig.adapter._graph_from_snapshot(row, plan, {"oneshot_id": "oneshot-g-noman"})
    assert graph.samples is None


@pytest.mark.asyncio
async def test_k9_retry_failed_second_pass_archives_half_baked_shard_dir(sharded_rig: _Rig) -> None:
    """K9 unification: second-pass retry_failed also preserves prior failed shard dir as .attempt-1."""
    rig = sharded_rig
    steps, edges = _sharded_dag()
    await _seed_samples_tab(rig, steps, edges)
    rig.service.fail_labels.add(step_dirname("s1", "S2"))
    pre_ref, task = await rig.adapter.submit_dag_oneshot(
        steps=steps, edges=edges, raw_paths=[str(p) for p in rig.raw_files],
        fasta_path=None, overrides=None, idempotency_key=None, thread_id=TH, panel=PANEL, tab_id=TAB, by_user=True,
    )
    await task
    group_id = pre_ref["job_group_id"]
    run = await rig.store.get_run(job_group_id=group_id)
    meta = await rig.store.get_run_metadata(run["run_id"])
    base = Path(meta["output_dir"]) / group_dirname(meta["oneshot_id"], group_id)

    rig.service.fail_labels.clear()
    await rig.adapter.decide_run(group_id, "retry_failed", expect_pass=1)
    await _wait_tasks(rig.jm, group_id, timeout=5.0)
    assert (base / f"{step_dirname('s1', 'S2')}.attempt-1" / "failed.tmp").read_text() == "failed-partial"
    assert (await rig.store.get_run(run_id=run["run_id"]))["state"] == run_table.COMPLETED


# ── K9 & Tool layer: run_workflow(action="resume") and approval ──────────────

@pytest.mark.asyncio
async def test_run_workflow_resume_tool_and_approval_gates(rig: _Rig) -> None:
    """D-420 Ruling 4 & D-496: run_workflow(action='resume') honors gates and resumes workflow."""
    run_id, group_id, _base = await _submit_and_interrupt_step2(rig)

    assert await approval_graph_key(rig.adapter, TH, "run_workflow", {"action": "resume", "id": group_id}) == ""
    card, err = await build_run_workflow_approval(rig.adapter, {"action": "resume", "id": group_id}, TH, "tc-1")
    assert err is None and card is not None and card["permission"]["category"] == "op:run_workflow.resume"

    tool = next(t for t in build_run_workflow_tools(rig.adapter) if t.name == "run_workflow")
    raw = await tool.ainvoke(
        {"action": "resume", "id": group_id},
        config={"configurable": {"thread_id": TH}},
    )
    payload = json.loads(raw)
    assert payload["ok"] is True and payload["status"] in ("RUNNING", "COMPLETED", "background")
    await _wait_tasks(rig.jm, group_id, timeout=5.0)
    assert (await rig.store.get_run(run_id=run_id))["state"] == run_table.COMPLETED


@pytest.mark.asyncio
async def test_p2_run_workflow_resume_blocked_by_launch_freeze_gate(
    rig: _Rig, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P2: L7-3 compute_launch_refusal blocks run_workflow(action='resume') until ledger is frozen."""
    run_id, group_id, _base = await _submit_and_interrupt_step2(rig)
    real_resume, resume_calls = rig.adapter.resume_run, 0

    async def _spy_resume(*args: Any, **kwargs: Any) -> Any:
        nonlocal resume_calls
        resume_calls += 1
        return await real_resume(*args, **kwargs)

    monkeypatch.setattr(rig.adapter, "resume_run", _spy_resume)
    tool = next(t for t in build_run_workflow_tools(rig.adapter) if t.name == "run_workflow")
    cfg = {"configurable": {"thread_id": TH}}
    monkeypatch.setattr(goal_ledger.goal_store, "load", lambda _t: {"status": "active", "ledger_state": "draft"})
    res_draft = json.loads(await tool.ainvoke({"action": "resume", "id": group_id}, config=cfg))
    assert res_draft["ok"] is False and res_draft["error_code"] == "GOAL_REQUIREMENTS_FIRST"
    assert (await rig.store.get_run(run_id=run_id))["state"] == run_table.INTERRUPTED and resume_calls == 0

    monkeypatch.setattr(goal_ledger.goal_store, "load", lambda _t: {"status": "active", "ledger_state": "frozen"})
    res_frozen = json.loads(await tool.ainvoke({"action": "resume", "id": group_id}, config=cfg))
    assert res_frozen["ok"] is True and resume_calls == 1
    await _wait_tasks(rig.jm, group_id, timeout=5.0)
    assert (await rig.store.get_run(run_id=run_id))["state"] == run_table.COMPLETED


@pytest.mark.asyncio
async def test_p2_graph_not_a_start_skips_fingerprints_for_resume(
    rig: _Rig, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P2: graph gate must treat run_workflow(action='resume') as non-start and skip run_core_fingerprints."""
    _run_id, group_id, _base = await _submit_and_interrupt_step2(rig)
    fp_calls: list[dict[str, Any]] = []
    real_fps = agent_graph.run_core_fingerprints

    async def _spy_fps(adapter_arg: Any, tid_arg: str, args_arg: dict[str, Any]) -> dict[str, str]:
        fp_calls.append(dict(args_arg))
        return await real_fps(adapter_arg, tid_arg, args_arg)

    monkeypatch.setattr(agent_graph, "run_core_fingerprints", _spy_fps)
    model = Mock()
    model.bind_tools = Mock(return_value=Mock())
    gate_node = agent_graph.build_agent_graph(
        model, build_run_workflow_tools(rig.adapter), rig.adapter,
    ).nodes["gate"].runnable
    ai_msg = AIMessage(
        content="", id="ai-res-1",
        tool_calls=[{
            "name": "run_workflow",
            "args": {"action": "resume", "id": group_id},
            "id": "tc-res",
            "type": "tool_call",
        }],
    )
    cmd = await gate_node.ainvoke(
        {"messages": [ai_msg], "approval_mode": "interactive", "pending_approval": None},
        {"configurable": {"thread_id": TH}},
    )
    assert fp_calls == []
    assert "resume" in agent_graph._NOT_A_START
    assert cmd.goto == "tools"
    verdict = cmd.update["batch_verdicts"]["tc-res"]
    assert verdict["action"] == "execute" and "run_fp" not in verdict

@pytest.mark.parametrize("req_id,init_n,want_n", [("req-fg", 0, 1), (None, 0, 0), ("req-bg", 1, 1)])
async def test_auto_resume_notify_and_final(rig: _Rig, req_id: str | None, init_n: int, want_n: int) -> None:
    rid, gid, _ = await _submit_and_interrupt_step2(rig, notify=init_n, request_id=req_id)
    assert rid in await _auto_resume().resume_startup(rig.jm) and await _wait_tasks(rig.jm, gid) is None
    row, outs = await rig.store.get_run(run_id=rid), await _outbox_rows(rig.store, TH)
    assert len([r for r in outs if r["event"] == "final" and r["is_last"] == 1]) == want_n == row["notify"]
