"""L7-4: audit_run_refusal is replaced by claim_superseded + GOAL_CLAIM_PENDING + GOAL_RUNS_PENDING."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tests.agent.test_run_workflow import TID, adapter  # noqa: F401
from tests.agent.test_run_workflow_multitab import _variants
from tests.helpers.state import state_env
from topdown_agent.agent import goal as goal_mode
from topdown_agent.agent import goal_ledger, goal_store, goal_verify, run_wake
from topdown_agent.agent.tools.goal import build_goal_tools
from topdown_agent.agent.tools.run_workflow import build_run_workflow_tools
from topdown_agent.agent.tools.sweep import build_sweep_tools
from topdown_agent.repos import goals as goals_repo

CFG = {"configurable": {"thread_id": TID}}
LAUNCHES = ["all", "from", "single", "to_target", "batch",
            "retry_failed", "exclude_and_continue", "autosearch", "resume"]


@pytest.fixture(autouse=True)
def isolated_goal(tmp_path, monkeypatch):
    state_env(monkeypatch, tmp_path)
    monkeypatch.setattr(goal_ledger, "_runs_pending", AsyncMock(return_value=False))
    monkeypatch.setattr(run_wake, "available", lambda: False)


async def _goal_call(ws: Path | None = None, **args):
    adp = SimpleNamespace(_workspace_root=ws, _resolver=None) if ws is not None else None
    tool = next(t for t in build_goal_tools(adp) if t.name == "update_goal")
    return json.loads(await tool.ainvoke(args, CFG))


def _judgment_claim(note: str = "results ready") -> dict:
    return {
        "action": "claim",
        "requirements": [{
            "id": "R1", "outcome": "met",
            "evidence": [
                {"kind": "file", "path": "out.tsv"},
                {"kind": "judgment", "text": note, "refs": ["R1#0"]},
            ],
        }],
        "note": note,
    }


async def _pending_claim(ws: Path):
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "out.tsv").write_text("col\n1\n", encoding="utf-8")
    await asyncio.to_thread(goal_mode.create, TID, "Compare the three tolerance settings")
    await _goal_call(
        action="set_requirements",
        requirements=[{
            "excerpt": "Compare the three tolerance settings", "source": "objective",
            "check_kind": "judgment", "acceptance": "settings compared",
        }],
    )
    receipt = await _goal_call(ws, **_judgment_claim())
    assert receipt["ok"], receipt
    return goal_mode.load(TID)


@pytest.fixture
async def launch(kind, adapter, tmp_path, monkeypatch):
    """Real tool dispatch/planning; only the execution backend is replaced."""
    from topdown_agent.runtime.experimentalist import agent_bridge

    monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "0")
    pending = []
    backend = AsyncMock()
    if kind in ("autosearch", "resume"):
        if kind == "autosearch":
            (tmp_path / "db.fasta").write_text(">fixture\nPEPTIDE\n", encoding="utf-8")
        backend.return_value = SimpleNamespace(
            run_id="sweep", pid=1, outputs_dir=tmp_path,
            config_path=tmp_path / "config", log_path=tmp_path / "log")
        manager = SimpleNamespace(start_run=backend, resume=backend, register_end_notice=AsyncMock())
        monkeypatch.setattr(agent_bridge, "SweepManager", lambda **kw: manager)
        name = "start_autosearch" if kind == "autosearch" else "control_autosearch"
        args = ({"fasta_path": "db.fasta", "goal_value": 1}
                if kind == "autosearch" else {"run_id": "sweep", "action": "resume"})
        tool = next(t for t in build_sweep_tools(adapter) if t.name == name)
    else:
        tool = build_run_workflow_tools(adapter)[0]
        if kind in ("retry_failed", "exclude_and_continue"):
            store = adapter._jm._store
            monkeypatch.setattr(store, "get_run", AsyncMock(return_value={"run_id": "r"}))
            monkeypatch.setattr(store, "get_decisions", AsyncMock(return_value=[]))
            monkeypatch.setattr(store, "get_run_metadata", AsyncMock(return_value={}))
            backend.return_value = {"pass": 2}
            monkeypatch.setattr(adapter, "decide_run", backend)
            args = {"action": kind, "id": "group", "exclude": ["failed-sample"]}
        else:
            tabs = await _variants(adapter, 6 if kind == "batch" else 1)
            raw = tmp_path / "input.raw"
            raw.write_text("test input", encoding="utf-8")

            async def submit(**kw):
                task = asyncio.get_running_loop().create_future()
                pending.append(task)
                grp = f"group-{len(pending)}"
                await adapter._jm._store.create_run(
                    run_id=f"r-aud-{len(pending)}", thread_id=kw["thread_id"],
                    panel=kw.get("panel") or "top-down", tab_id=kw.get("tab_id"),
                    job_group_id=grp, plan={},
                )
                return ({"job_group_id": grp, "node_id": "node"}, task)

            backend.side_effect = submit
            monkeypatch.setattr(adapter, "submit_dag_oneshot", backend)
            args = {"action": "start", "datasets": [str(raw)]}
            if kind == "batch":
                args["tab_ids"] = tabs
            else:
                args.update(tab_id=tabs[0], scope=kind, step_id="convert")
    yield SimpleNamespace(tool=tool, args=args, backend=backend)
    for task in pending:
        task.cancel()


@pytest.mark.parametrize("kind", LAUNCHES)
async def test_launch_not_refused_during_pending_claim_and_compute_run_supersedes_claim(launch, kind, tmp_path):
    before = await _pending_claim(tmp_path)
    receipt = json.loads(await launch.tool.ainvoke(launch.args, CFG))
    assert receipt["ok"], receipt
    assert launch.backend.await_count == (6 if kind == "batch" else 1)

    if kind in ("all", "from", "single", "to_target", "batch"):
        # Compute run submitted after claimed_at supersedes the pending claim during verification.
        await asyncio.sleep(0.01)
        conn_db = goal_store._database()
        res = await goal_verify.verify_and_apply_pending_claim(
            conn_db, goal_id=before["goal_id"], workspace=Path(tmp_path),
        )
        assert res is not None and res.claim_state == "superseded"
        assert res.failures[0].code == "claim_superseded"
        after = goal_mode.load(TID)
        assert after["status"] == "active" and "completion_claim" not in after


async def test_duplicate_claim_returns_goal_claim_pending_and_runs_pending_blocks_first_claim(tmp_path: Path):
    (tmp_path / "out.tsv").write_text("col\n1\n", encoding="utf-8")
    await asyncio.to_thread(goal_mode.create, TID, "Compare the three tolerance settings")
    await _goal_call(
        action="set_requirements",
        requirements=[{
            "excerpt": "Compare the three tolerance settings", "source": "objective",
            "check_kind": "judgment", "acceptance": "settings compared",
        }],
    )
    goal_ledger._runs_pending.return_value = True
    pending = await _goal_call(tmp_path, **_judgment_claim("too early"))
    assert not pending["ok"] and pending["error_code"] == "GOAL_RUNS_PENDING"

    goal_ledger._runs_pending.return_value = False
    first = await _goal_call(tmp_path, **_judgment_claim("first claim"))
    assert first["ok"], first
    claim_id = goal_mode.load(TID)["completion_claim"]["id"]
    dup = await _goal_call(tmp_path, **_judgment_claim("second claim"))
    assert not dup["ok"] and dup["error_code"] == "GOAL_CLAIM_PENDING"
    assert dup["error_code"] in goal_mode.TURN_ENDING_CODES
    assert goal_mode.load(TID)["completion_claim"]["id"] == claim_id


@pytest.mark.parametrize("kind", LAUNCHES)
async def test_non_goal_launches_are_unchanged(launch, kind):
    receipt = json.loads(await launch.tool.ainvoke(launch.args, {"configurable": {"thread_id": TID}}))
    assert receipt["ok"], receipt
    assert launch.backend.await_count == (6 if kind == "batch" else 1)


async def test_queries_and_stop_controls_remain_available_with_pending_claim(adapter, monkeypatch, tmp_path):
    from topdown_agent.runtime.experimentalist import agent_bridge

    before = await _pending_claim(tmp_path)
    manager = SimpleNamespace(
        get_status=AsyncMock(return_value={"run_id": "sweep", "state": "RUNNING"}),
        pause=AsyncMock(return_value={"ok": True}),
        abort=AsyncMock(return_value={"ok": True}),
        inject_steering=AsyncMock(return_value={"ok": True}))
    monkeypatch.setattr(agent_bridge, "SweepManager", lambda **kw: manager)
    monkeypatch.setattr(adapter, "cancel", AsyncMock(return_value=True))
    tools = {t.name: t for t in (build_goal_tools(None) + build_sweep_tools(adapter)
                                + build_run_workflow_tools(adapter))}
    for name, args in [
        ("inspect_autosearch", {"view": "status", "run_id": "sweep"}),
        ("control_autosearch", {"action": "pause", "run_id": "sweep"}),
        ("control_autosearch", {"action": "abort", "run_id": "sweep"}),
        ("control_autosearch", {"action": "steer", "run_id": "sweep", "directive": "check"}),
        ("run_workflow", {"action": "cancel", "target": "job_group", "id": "group"}),
    ]:
        receipt = json.loads(await tools[name].ainvoke(args, CFG))
        assert receipt["ok"], receipt
    assert goal_mode.load(TID) == before
    async with goal_store._database().read() as conn:
        assert await goals_repo.pending_claim(conn, before["goal_id"]) is not None
