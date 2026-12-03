"""X9: the completion receipt must not be forgeable by the tool that is running.

Live path: the runner judges from the supervisor's status pipe and the exit code,
never from files under ``<node>/.run/``. Restart path: the close-out reads
``.run/result-<run id>.json``; the tool can write there, so the file must carry a
token the tool never saw (kept in the active-run row)."""
from __future__ import annotations

import asyncio
import dataclasses
import json
from pathlib import Path

import pytest

from tests.helpers.state import make_job_store, seed_thread, state_db_file
from tests.runtime.test_closeout import _node, _result, _Svc
from topdown_agent.runtime import run_records
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.store import JobStore

TH = "t-test"

TOKEN = "tok-held-by-the-backend"


@pytest.fixture
async def store(tmp_path: Path):
    s = await make_job_store(tmp_path)
    await seed_thread(s, TH)
    yield s
    await s.close()


def _manager(store: JobStore, tmp_path: Path) -> JobManager:
    return JobManager(service=_Svc(), workspace_root=tmp_path, store=store, lineage_store=LineageStore())


def _forge(out: Path, run_id: str, **over) -> None:
    """What a tool (or its leftover child) can do: write the record by the file's public name."""
    d = out / ".run"
    d.mkdir(parents=True, exist_ok=True)
    doc = {"schema": run_records.RESULT_SCHEMA, "run_id": run_id,
           "written_at": "2026-01-01T00:00:30+00:00",
           "result": dataclasses.asdict(_result(out, run_id))}
    doc.update(over)
    (d / f"result-{run_id}.json").write_text(json.dumps(doc))


async def _tokened(store: JobStore, out: Path) -> str:
    """A node whose registration row carries the receipt token, as submit now commits it."""
    run_id = await _node(store, "n", out)
    await store.upsert_active_run("n", run_id, node_run_id="nr-n", receipt_token=TOKEN)
    return run_id


async def _recover(store: JobStore, tmp_path: Path) -> object:
    await _manager(store, tmp_path).recover_jobs()
    return await store.get_node("n")


@pytest.mark.asyncio
async def test_forged_record_without_a_receipt_is_lost(store, tmp_path):
    out = tmp_path / "n"
    run_id = await _tokened(store, out)
    _forge(out, run_id)
    n = await _recover(store, tmp_path)
    assert (n.status, n.error_code) == ("FAILED", "LOST")


@pytest.mark.asyncio
async def test_copied_receipt_on_a_changed_result_is_lost(store, tmp_path):
    """A surviving descendant keeps the real receipt but turns failed into completed."""
    out = tmp_path / "n"
    run_id = await _tokened(store, out)
    failed = dataclasses.asdict(_result(out, run_id, status="failed"))
    assert run_records.write_result_record(out, run_id, failed, receipt_token=TOKEN)
    path = run_records.result_record_path(out, run_id)
    doc = json.loads(path.read_text())
    doc["result"]["status"] = "completed"
    doc["result"]["exit_code"] = 0
    path.write_text(json.dumps(doc))
    n = await _recover(store, tmp_path)
    assert (n.status, n.error_code) == ("FAILED", "LOST")


@pytest.mark.asyncio
async def test_record_with_a_valid_receipt_completes(store, tmp_path):
    out = tmp_path / "n"
    run_id = await _tokened(store, out)
    assert run_records.write_result_record(
        out, run_id, dataclasses.asdict(_result(out, run_id)), receipt_token=TOKEN)
    assert (await _recover(store, tmp_path)).status == "COMPLETED"


@pytest.mark.asyncio
async def test_row_from_before_receipts_still_accepts_a_plain_record(store, tmp_path):
    out = tmp_path / "n"
    run_id = await _node(store, "n", out)               # no token: an upgrade-era run
    assert run_records.write_result_record(out, run_id, dataclasses.asdict(_result(out, run_id)))
    assert (await _recover(store, tmp_path)).status == "COMPLETED"


def test_invalid_utf8_record_is_corrupt_not_an_exception(tmp_path):
    out = tmp_path / "n"
    (out / ".run").mkdir(parents=True)
    (out / ".run" / "result-r.json").write_bytes(b"\xff\xfe{")
    assert run_records.read_result_record(out, "r")[0] == "corrupt"


@pytest.mark.asyncio
async def test_registration_commits_the_token_then_opens_the_gate(store, tmp_path):
    svc = _Svc()
    mgr = JobManager(service=svc, workspace_root=tmp_path, store=store, lineage_store=LineageStore())
    out = tmp_path / "live"
    out.mkdir()
    from tests.runtime.test_closeout import _Handle
    from topdown_agent.runtime.models import InputSpec, InputType
    handle = _Handle(_result(out, "run-live"))
    handle.receipt_token, handle.receipt_gate = TOKEN, asyncio.Event()
    svc.handles["toppic"] = handle
    ref = await mgr.submit_step(
        tool="toppic", input_specs=[InputSpec(path="/x.msalign", input_type=InputType.PRIMARY, name="m")],
        output_dir=str(out), params={"k": 1}, thread_id=TH)
    row = await store.get_active_run(ref.node_id)
    assert row["receipt_token"] == TOKEN and handle.receipt_gate.is_set()
    handle.complete()


@pytest.mark.asyncio
async def test_failed_registration_never_opens_the_gate_and_the_tool_does_not_start(tmp_path):
    from topdown_agent.service.models import ToolServiceConfig
    from topdown_agent.service.runner import run_tool_process
    out = tmp_path / "node"
    marker = tmp_path / "started"
    gate, cancel = asyncio.Event(), asyncio.Event()
    spec = _spec("gatetest", f"open({str(marker)!r},'w').write('x'); open('a.out','w').write('x')")
    task = asyncio.create_task(run_tool_process(
        spec, (), out, {"binary_path": "/usr/bin/python3", "run_id": "run-g"}, ToolServiceConfig(),
        cancel_requested=cancel, receipt=(TOKEN, gate)))
    await asyncio.sleep(1.0)
    assert not task.done() and not marker.exists(), "the tool ran before the token was committed"
    cancel.set()                              # what _abort_started does after a failed registration
    res = await asyncio.wait_for(task, 20)
    assert res.status == "cancelled" and not marker.exists()


@pytest.mark.asyncio
async def test_tool_starts_once_the_gate_opens_and_the_record_checks(tmp_path):
    from topdown_agent.service.models import ToolServiceConfig
    from topdown_agent.service.runner import run_tool_process
    out = tmp_path / "node"
    gate = asyncio.Event()
    gate.set()
    res = await run_tool_process(
        _spec("gateok", "open('a.out','w').write('x')"), (), out,
        {"binary_path": "/usr/bin/python3", "run_id": "run-t"}, ToolServiceConfig(),
        receipt=(TOKEN, gate))
    assert res.status == "completed"
    assert run_records.read_result_record(out, "run-t", TOKEN)[0] == "ok"
    assert run_records.read_result_record(out, "run-t", "other")[0] == "corrupt"
    assert "receipt" in json.loads(run_records.result_record_path(out, "run-t").read_text())


def _spec(name: str, code: str):
    from topdown_agent.service.specs import OutputDecl, ToolSpec
    return ToolSpec(
        name=name, default_binary="/usr/bin/python3", version="0", supported_input_extensions=(),
        param_defs={}, expected_output_patterns=("*.out",),
        build_command=lambda p, i, o: ["python3", "-c", code],
        hooks={"parse_progress": lambda *a: None, "validate_inputs": lambda i, p: None},
        outputs=(OutputDecl("*.out", required=True),))


@pytest.mark.asyncio
async def test_live_path_ignores_files_the_tool_rewrites_under_dot_run(tmp_path):
    """A stub that overwrites .run/status.json, plants a result record and then exits 3
    is still judged from its exit code: failed. (Not red on the old code: evidence that
    the live path never depended on those files.)"""
    from topdown_agent.service.models import ToolServiceConfig
    from topdown_agent.service.runner import run_tool_process
    out = tmp_path / "node"
    script = (
        "import json,os,sys\n"
        "os.makedirs('.run',exist_ok=True)\n"
        "json.dump({'status':'COMPLETED'},open('.run/status.json','w'))\n"
        "doc={'schema':1,'run_id':'run-live','written_at':'x','result':{'status':'completed'}}\n"
        "json.dump(doc,open('.run/result-run-live.json','w'))\n"
        "open('a.out','w').write('x')\n"
        "sys.exit(3)\n")
    res = await run_tool_process(_spec("forgetest", script), (), out,
                                 {"binary_path": "/usr/bin/python3", "run_id": "run-live"},
                                 ToolServiceConfig())
    assert res.status == "failed" and res.exit_code == 3


# ── round 2: order, timeout code, the real chain ─────────────────────────────

@pytest.mark.asyncio
async def test_submit_registers_the_token_row_before_the_node_says_running(store, tmp_path):
    """A crash between the two steps must not leave a RUNNING node without its token row."""
    from tests.runtime.test_closeout import _Handle
    from topdown_agent.runtime.models import InputSpec, InputType
    calls: list[str] = []
    real_upsert, real_running = store.upsert_active_run, store.update_node_running

    async def upsert(*a, **k):
        calls.append("register")
        return await real_upsert(*a, **k)

    async def running(*a, **k):
        calls.append("running")
        return await real_running(*a, **k)

    store.upsert_active_run, store.update_node_running = upsert, running
    svc = _Svc()
    mgr = JobManager(service=svc, workspace_root=tmp_path, store=store, lineage_store=LineageStore())
    out = tmp_path / "o"
    out.mkdir()
    handle = _Handle(_result(out, "run-o"))
    handle.receipt_token, handle.receipt_gate = TOKEN, asyncio.Event()
    svc.handles["toppic"] = handle
    await mgr.submit_step(
        tool="toppic", input_specs=[InputSpec(path="/x.msalign", input_type=InputType.PRIMARY, name="m")],
        output_dir=str(out), params={"k": 1}, thread_id=TH)
    assert calls[:2] == ["register", "running"]
    handle.complete()


@pytest.mark.asyncio
async def test_crash_between_register_and_running_does_not_accept_a_forged_record(store, tmp_path):
    """Freeze a real submit after its first store step (the second one never happens: the
    backend 'dies' there), plant a record without a receipt, restart-recover on the state
    that is left. Whatever order submit uses, that record must not complete the node."""
    from tests.runtime.test_closeout import _Handle
    from topdown_agent.runtime.models import InputSpec, InputType
    steps: list[str] = []
    frozen = asyncio.Event()
    real_upsert, real_running = store.upsert_active_run, store.update_node_running

    async def upsert(*a, **k):
        if steps:
            frozen.set()
            await asyncio.Event().wait()
        steps.append("register")
        return await real_upsert(*a, **k)

    async def running(*a, **k):
        if steps:
            frozen.set()
            await asyncio.Event().wait()
        steps.append("running")
        return await real_running(*a, **k)

    store.upsert_active_run, store.update_node_running = upsert, running
    svc = _Svc()
    mgr = JobManager(service=svc, workspace_root=tmp_path, store=store, lineage_store=LineageStore())
    out = tmp_path / "o"
    out.mkdir()
    handle = _Handle(_result(out, "run-o"))
    handle.receipt_token, handle.receipt_gate = TOKEN, asyncio.Event()
    svc.handles["toppic"] = handle
    task = asyncio.ensure_future(mgr.submit_step(
        tool="toppic", input_specs=[InputSpec(path="/x.msalign", input_type=InputType.PRIMARY, name="m")],
        output_dir=str(out), params={"k": 1}, thread_id=TH))
    await asyncio.wait_for(frozen.wait(), 10)
    sql = "SELECT node_id, status, run_id FROM nodes WHERE tool = 'toppic'"
    async with store.read() as db, db.execute(sql) as cur:
        rows = await cur.fetchall()
    node_id = rows[0][0]
    _forge(out, handle.run_id)
    store.upsert_active_run, store.update_node_running = real_upsert, real_running
    await _manager(store, tmp_path).recover_jobs()
    n = await store.get_node(node_id)
    task.cancel()
    assert n.status != "COMPLETED", (n.status, n.error_code)


@pytest.mark.asyncio
async def test_gate_timeout_is_a_failure_with_its_own_code_not_a_cancel(tmp_path, monkeypatch):
    from topdown_agent.service import runner
    from topdown_agent.service.execution import launch
    from topdown_agent.service.models import ToolServiceConfig
    monkeypatch.setattr(launch, "_RECEIPT_GATE_WAIT_S", 0.3)
    marker = tmp_path / "started"
    res = await runner.run_tool_process(
        _spec("gatetimeout", f"open({str(marker)!r},'w').write('x')"), (), tmp_path / "node",
        {"binary_path": "/usr/bin/python3", "run_id": "run-to"}, ToolServiceConfig(),
        cancel_requested=asyncio.Event(), receipt=(TOKEN, asyncio.Event()))
    assert res.status == "failed" and res.error_code == "RECEIPT_GATE_TIMEOUT"
    assert "登记" in (res.error_message or "") and not marker.exists()


@pytest.mark.asyncio
async def test_job_manager_with_the_real_tool_service_commits_the_token_before_the_tool_starts(
        store, tmp_path, monkeypatch):
    """JobManager + real ToolService + real runner: the tool's first act is to read the
    registration row's token from the database file; it must already be there."""
    import sqlite3
    import sys

    from topdown_agent.runtime.models import InputSpec, InputType
    from topdown_agent.service import specs as specs_mod
    from topdown_agent.service.service import ToolService
    seen = tmp_path / "seen_token"
    db = str(state_db_file(tmp_path))
    code = (
        "import sqlite3\n"
        f"c=sqlite3.connect({db!r}, timeout=10)\n"
        "r=c.execute('select receipt_token from active_runs').fetchall()\n"
        f"open({str(seen)!r},'w').write(repr(r))\n"
        "open('a.out','w').write('x')\n")
    spec = _spec("gatechain", code)
    monkeypatch.setitem(specs_mod.TOOL_SPECS, "gatechain", spec)
    svc = ToolService()
    assert svc.supports_receipt_gate
    mgr = JobManager(service=svc, workspace_root=tmp_path, store=store, lineage_store=LineageStore())
    await store.ensure_lineage_root("r1", "/f.raw", thread_id=TH)
    out = tmp_path / "chain"
    ref = await mgr.submit_step(
        tool="gatechain", input_specs=[InputSpec(path=sys.executable, input_type=InputType.PRIMARY, name="m")],
        output_dir=str(out), params={}, thread_id=TH)
    for _ in range(200):
        n = await store.get_node(ref.node_id)
        if n.status in ("COMPLETED", "FAILED"):
            break
        await asyncio.sleep(0.2)
    assert n.status == "COMPLETED", (n.status, n.error_code, n.error_message)
    rows = eval(seen.read_text())
    assert len(rows) == 1 and rows[0][0], "the token was not in the database when the tool started"
