"""R1-PROD: PD-2 (a refused file is named, the others are listed) and the edit_workflow
split between "the edit was applied" and "the workflow can run"."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import build_agent_tools
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore

CFG = {"configurable": {"thread_id": "t-r1p"}}
HEAD = (b'<?xml version="1.0"?>\n<mzML><run id="r"><spectrumList count="2">'
        b'<spectrum index="0" id="scan=1"><binary>AAAA</binary></spectrum>\n')
TAIL = b'</spectrumList></run></mzML>\n'
NOTE = "其余文件已通过检查，去掉上面列出的文件后可以重新提交"


class _FakeService:
    def list_tools(self) -> list[str]:
        return []

    def locate(self, spec: Any) -> tuple[str, str | None]:
        return "/bin/true", None


@pytest_asyncio.fixture
async def adapter(tmp_path: Path) -> AgentAdapter:  # type: ignore[misc]
    store = await make_job_store(tmp_path)
    await seed_thread(store, CFG["configurable"]["thread_id"], tmp_path)
    jm = JobManager(service=_FakeService(), workspace_root=tmp_path,
                    store=store, lineage_store=LineageStore())
    yield AgentAdapter(jm, _FakeService(), tmp_path)
    await store.close()


def _files(tmp_path: Path, bad: dict[str, bytes]) -> list[str]:
    out = []
    for name in ("A.mzML", "B.mzML"):
        (tmp_path / name).write_bytes(HEAD + TAIL)
        out.append(str(tmp_path / name))
    for name, data in bad.items():
        (tmp_path / name).write_bytes(data)
        out.append(str(tmp_path / name))
    return out


async def _call(adapter: AgentAdapter, name: str, **args: Any) -> dict:
    tool = next(t for t in build_agent_tools(adapter) if t.name == name)
    return json.loads(await tool.ainvoke(args, CFG))


async def _refuse_unready_run(adapter: AgentAdapter, root_inputs: list[str],
                              fasta: str | None = None) -> None:
    """The refusal of a submission's input checks, as plan_run (M1) now makes it."""
    from topdown_agent.runtime.plan_run import RunRequest, plan_run

    plan = await plan_run(adapter, RunRequest(
        steps=[{"step_id": "convert", "tool": "msconvert", "params": {}}], edges=[],
        thread_id=CFG["configurable"]["thread_id"],
        raw_paths=[p for p in root_inputs if p != fasta], fasta_path=fasta), submitting=True)
    plan.raise_for_errors()


async def _start_refused(adapter: AgentAdapter, monkeypatch, paths: list[str]) -> dict:
    env = await _call(adapter, "edit_workflow", ops=[
        {"op": "add_step", "step_id": "convert", "tool": "msconvert"}])
    assert env["ok"] is True, env

    async def _submit(**kwargs: Any):
        await _refuse_unready_run(adapter, paths)
        raise AssertionError("the run should have been refused")

    monkeypatch.setattr(adapter, "submit_dag_oneshot", _submit)
    return await _call(adapter, "run_workflow", action="start",
                       tab_id=env["data"]["tab_id"], datasets=paths)


@pytest.mark.asyncio
async def test_pd2_one_bad_file_is_named_and_the_others_listed(
    adapter: AgentAdapter, monkeypatch, tmp_path: Path,
) -> None:
    paths = _files(tmp_path, {"C.mzML": HEAD})           # cut off: no closing tag
    env = await _start_refused(adapter, monkeypatch, paths)
    assert env["ok"] is False and env["error_code"] == "INVALID_ARGUMENT", env
    assert "retryable" not in env and env["next_step"]     # correctable: fix the inputs and resend
    data = env["data"]
    assert [b["path"] for b in data["bad_files"]] == [paths[2]]
    assert "INPUT_TRUNCATED" in data["bad_files"][0]["reason"]
    assert data["ok_files"] == paths[:2]
    assert data["resubmit_without_bad_files"] is True
    assert NOTE in env["message"]


@pytest.mark.asyncio
async def test_pd2_empty_and_missing_files_are_named_too(
    adapter: AgentAdapter, monkeypatch, tmp_path: Path,
) -> None:
    from topdown_agent.service import submit_guard

    paths = _files(tmp_path, {"E.mzML": b""})
    missing = tmp_path / "gone.mzML"
    missing.write_bytes(HEAD + TAIL)
    paths.append(str(missing))
    check_root_inputs = submit_guard.check_root_inputs

    def check_after_disappearance(*args, **kwargs):
        # The run's input guard must collect both failures after path resolution.
        missing.unlink(missing_ok=True)
        return check_root_inputs(*args, **kwargs)

    monkeypatch.setattr(submit_guard, "check_root_inputs", check_after_disappearance)
    env = await _start_refused(adapter, monkeypatch, paths)
    bad = {b["path"]: b["reason"] for b in env["data"]["bad_files"]}
    assert set(bad) == {paths[2], paths[3]}
    assert "INPUT_EMPTY" in bad[paths[2]] and "INPUT_NOT_FOUND" in bad[paths[3]]
    assert env["data"]["ok_files"] == paths[:2] and NOTE in env["message"]


@pytest.mark.asyncio
async def test_pd2_a_single_refused_file_keeps_the_old_message(
    adapter: AgentAdapter, monkeypatch, tmp_path: Path,
) -> None:
    """Nothing passed, so there is nothing to resubmit: no such sentence."""
    only = tmp_path / "only.mzML"
    only.write_bytes(HEAD)
    env = await _start_refused(adapter, monkeypatch, [str(only)])
    assert env["error_code"] == "INVALID_ARGUMENT"
    assert NOTE not in env["message"]
    assert env["data"]["ok_files"] == [] and env["data"]["resubmit_without_bad_files"] is False
    assert only.name in env["message"] and str(only) not in env["message"]  # server paths are cut (E4)


@pytest.mark.asyncio
async def test_pd2_a_refusal_that_is_not_about_a_file_has_no_file_lists(
    adapter: AgentAdapter, monkeypatch, tmp_path: Path,
) -> None:
    from topdown_agent.service import submit_guard
    paths = _files(tmp_path, {})
    monkeypatch.setattr(submit_guard, "check_disk", lambda *a, **k: [
        submit_guard.GuardIssue("DISK_FULL", "output", "磁盘空间不足")])
    env = await _start_refused(adapter, monkeypatch, paths)
    assert env["error_code"] == "INVALID_ARGUMENT" and "DISK_FULL" in env["message"]
    assert NOTE not in env["message"] and not env.get("data")


# ── edit_workflow: applied vs. ready to run ─────────────────────────────────


@pytest.mark.asyncio
async def test_edit_with_preflight_errors_is_applied_but_not_ready(adapter: AgentAdapter) -> None:
    env = await _call(adapter, "edit_workflow", ops=[
        {"op": "add_step", "step_id": "convert", "tool": "msconvert"},
        {"op": "add_step", "step_id": "nope", "tool": "msconvert",
         "params": {"output_format": 42}}])
    assert env["ok"] is True                              # the edit was applied
    assert env["data"]["preflight"]["valid"] is False
    assert env["data"]["ready_to_run"] is False
    errs = env["data"]["preflight_errors"]
    assert errs and all("message" in e and "code" in e for e in errs)


@pytest.mark.asyncio
async def test_a_clean_edit_is_ready_to_run(adapter: AgentAdapter) -> None:
    env = await _call(adapter, "edit_workflow", ops=[
        {"op": "add_step", "step_id": "convert", "tool": "msconvert"}])
    assert env["ok"] is True and env["data"]["preflight"]["valid"] is True, env
    assert env["data"]["ready_to_run"] is True
    assert env["data"]["preflight_errors"] == []


# ── the remaining files must still satisfy the workflow before "resubmit" is said ──


async def _refuse(adapter, paths, fasta):
    try:
        await _refuse_unready_run(adapter, paths, fasta=fasta)
    except Exception as exc:  # noqa: BLE001
        return exc
    raise AssertionError("not refused")


def _db(tmp_path: Path, good: bool = True) -> str:
    f = tmp_path / "db.fasta"
    f.write_bytes(b">x\nACDE\n" if good else b"")
    return str(f)


@pytest.mark.asyncio
async def test_pd2_ok_files_include_a_fasta_that_passed(adapter, tmp_path) -> None:
    paths = _files(tmp_path, {"C.mzML": HEAD})
    fasta = _db(tmp_path)
    exc = await _refuse(adapter, [*paths, fasta], fasta)
    assert exc.refusal["ok_files"] == [*paths[:2], fasta]
    assert exc.refusal["resubmit_without_bad_files"] is True and NOTE in str(exc)


@pytest.mark.asyncio
async def test_pd2_all_spectra_bad_and_only_the_fasta_left_is_not_resubmittable(
        adapter, tmp_path) -> None:
    bad = tmp_path / "C.mzML"
    bad.write_bytes(HEAD)
    fasta = _db(tmp_path)
    exc = await _refuse(adapter, [str(bad), fasta], fasta)
    assert exc.refusal["ok_files"] == [fasta]
    assert exc.refusal["resubmit_without_bad_files"] is False and NOTE not in str(exc)


@pytest.mark.asyncio
async def test_pd2_a_bad_required_fasta_with_good_spectra_is_not_resubmittable(
        adapter, tmp_path) -> None:
    paths = _files(tmp_path, {})
    fasta = _db(tmp_path, good=False)
    exc = await _refuse(adapter, [*paths, fasta], fasta)
    assert exc.refusal["ok_files"] == paths
    assert exc.refusal["resubmit_without_bad_files"] is False and NOTE not in str(exc)


async def _two_db_edit(adapter, db_a: str, db_b: str) -> dict:
    return await _call(adapter, "edit_workflow", ops=[
        {"op": "add_step", "step_id": "a", "tool": "msfragger-closed",
         "params": {"database_path": db_a}},
        {"op": "add_step", "step_id": "b", "tool": "msfragger-closed",
         "params": {"database_path": db_b}},
        {"op": "add_step", "step_id": "r", "tool": "peptideprophet"},
        {"op": "connect", "from": "a", "to": "r"},
        {"op": "connect", "from": "b", "to": "r"}], new_tab=True)


@pytest.mark.asyncio
async def test_pd5_the_thread_workspace_reaches_the_database_comparison(
        adapter, tmp_path, monkeypatch) -> None:
    """Through the real preview entry: 'db/a.fasta' and 'sub/../db/a.fasta' are the
    workspace's one file; 'db/b.fasta' is another."""
    ws = tmp_path / "thread-ws"
    ws.mkdir()

    async def _ws(_thread_id):
        return ws

    monkeypatch.setattr(adapter, "_workspace_root_for", _ws)
    (ws / "db").mkdir(exist_ok=True)
    (ws / "db" / "a.fasta").write_text(">a\n")
    (ws / "db" / "b.fasta").write_text(">b\n")
    same = await _two_db_edit(adapter, "db/a.fasta", "db/../db/a.fasta")
    assert same["ok"], same
    assert "MULTIPLE_DATABASES" not in {e["code"] for e in same["data"]["preflight_errors"]}
    diff = await _two_db_edit(adapter, "db/a.fasta", "db/b.fasta")
    assert "MULTIPLE_DATABASES" in {e["code"] for e in diff["data"]["preflight_errors"]}


# ── cx review of M1-SYNC: "resubmit without them" only when the files are the ONLY blocker ──


async def _plan(adapter, steps, paths, fasta=None, edges=()):
    from topdown_agent.runtime.plan_run import RunRequest, plan_run

    return await plan_run(adapter, RunRequest(
        steps=steps, edges=list(edges), thread_id=CFG["configurable"]["thread_id"],
        raw_paths=paths, fasta_path=fasta), submitting=True)


@pytest.mark.asyncio
async def test_pd2_bad_file_plus_unavailable_tool_is_not_resubmittable(
        adapter, tmp_path, monkeypatch) -> None:
    class _Stopped:
        reason = "msconvert is switched off"
        blocks_run = True

    async def _blocked(view, steps):
        return {"msconvert": _Stopped()}

    monkeypatch.setattr(adapter, "_blocked_tools", _blocked)
    paths = _files(tmp_path, {"C.mzML": HEAD})
    plan = await _plan(adapter, [{"step_id": "a", "tool": "msconvert", "params": {}}], paths)
    assert "TOOL_UNAVAILABLE" in plan.codes() and "INPUT_TRUNCATED" in plan.codes()
    assert plan.refusal["bad_files"] and plan.refusal["resubmit_without_bad_files"] is False
    with pytest.raises(Exception) as ei:
        plan.raise_for_errors()
    assert NOTE not in str(ei.value) and NOTE not in str(plan.errors)


@pytest.mark.asyncio
async def test_pd2_bad_file_plus_multiple_databases_is_not_resubmittable(
        adapter, tmp_path) -> None:
    (tmp_path / "a.fasta").write_text(">a\n")
    (tmp_path / "b.fasta").write_text(">b\n")
    paths = _files(tmp_path, {"C.mzML": HEAD})
    steps = [{"step_id": s, "tool": "msfragger-closed",
              "params": {"database_path": str(tmp_path / f"{s}.fasta")}} for s in "ab"]
    steps.append({"step_id": "r", "tool": "peptideprophet", "params": {}})
    plan = await _plan(adapter, steps, paths,
                       edges=[{"from": "a", "to": "r"}, {"from": "b", "to": "r"}])
    assert "MULTIPLE_DATABASES" in plan.codes() and "INPUT_TRUNCATED" in plan.codes()
    assert plan.refusal["resubmit_without_bad_files"] is False
    with pytest.raises(Exception) as ei:
        plan.raise_for_errors()
    assert NOTE not in str(ei.value)
