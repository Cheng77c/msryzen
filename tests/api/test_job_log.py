"""Tests for unified GET /job-log and POST /jobs/{run_id}/cancel endpoints."""
from __future__ import annotations

import asyncio
import json
import os
import sqlite3
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from tests.api.conftest import select_workspace_for_test
from topdown_agent.api import deps, thread_gate
from topdown_agent.runtime import background, deletion_gate, run_table, thread_events
from topdown_agent.runtime.experimentalist.store import SweepConflictError
from topdown_agent.runtime.models import NodeFact
from topdown_agent.runtime.run_naming import group_dirname
from topdown_agent.runtime.state_db import studio_db_path
from topdown_agent.service import library_conversion as lc
from topdown_agent.workspace import layout


@pytest.fixture(autouse=True)
def _reset_runtime_singletons() -> Any:
    deps.clear_sweep_manager()
    deletion_gate.clear()
    yield
    deps.clear_sweep_manager()
    deletion_gate.clear()


def _portal_call(client: TestClient, fn: Any) -> Any:
    assert client.portal is not None
    return client.portal.call(fn)


def _seed_job(
    client: TestClient,
    *,
    run_id: str,
    kind: str,
    thread_id: str,
    state: str = run_table.RUNNING,
    job_group_id: str | None = None,
    metadata: dict[str, Any] | None = None,
    plan: dict[str, Any] | None = None,
) -> None:
    store = deps.get_job_store()

    async def _go() -> None:
        if kind == "workflow":
            await store.create_run(
                run_id=run_id,
                thread_id=thread_id,
                panel="top-down",
                tab_id=f"tab-{run_id}",
                job_group_id=job_group_id or f"grp-{run_id}",
                plan=plan or {"steps": []},
                metadata=metadata or {},
            )
            if state != run_table.QUEUED:
                await store.transition_run(run_id=run_id, to=run_table.RUNNING)
            if state in (run_table.NEEDS_DECISION, run_table.INTERRUPTED, run_table.CANCEL_REQUESTED):
                await store.transition_run(run_id=run_id, to=state)
            elif state in run_table.FINAL_STATES:
                await store.finish_run(run_id=run_id, aggregate_status=state)
            return
        await store.create_job_run(
            run_id=run_id,
            kind=kind,
            thread_id=thread_id,
            options={
                "state": run_table.RUNNING,
                "job_group_id": job_group_id,
                "metadata": metadata,
                "plan": plan or {},
            },
        )
        if state != run_table.RUNNING:
            if state in run_table.FINAL_STATES:
                await store.finish_run(run_id=run_id, aggregate_status=state)
            else:
                await store.transition_run(run_id=run_id, to=state)

    _portal_call(client, _go)


def _seed_queued_bash(client: TestClient, *, run_id: str, thread_id: str) -> None:
    store = deps.get_job_store()

    async def _go() -> None:
        await store.create_job_run(
            run_id=run_id,
            kind="bash",
            thread_id=thread_id,
            options={"state": run_table.QUEUED},
        )

    _portal_call(client, _go)


def _seed_workflow_node(
    client: TestClient,
    *,
    node_id: str,
    thread_id: str,
    job_group_id: str,
    tool: str,
    status: str,
    output_dir: Path,
) -> None:
    store = deps.get_job_store()

    async def _go() -> None:
        await store.ensure_lineage_root(node_id, "/data/in.mzML", thread_id=thread_id)
        await store.insert_node(NodeFact(
            node_id=node_id,
            root_id=node_id,
            parent_node_id=None,
            job_group_id=job_group_id,
            tool=tool,
            params={},
            status=status,
            output_dir=str(output_dir),
        ))

    _portal_call(client, _go)


def _seed_sweep_row(client: TestClient, sweep_id: str, *, thread_id: str, state: str = "RUNNING") -> None:
    client.get("/autosearch")
    with sqlite3.connect(Path(studio_db_path())) as cx:
        cx.execute(
            "INSERT INTO sweep_runs (run_id, config_json, state, created_at, thread_id) "
            "VALUES (?, ?, ?, '2026-11-25T00:00:00.000000Z', ?)",
            (sweep_id, json.dumps({"mode": "toppic"}), state, thread_id),
        )
        cx.commit()


# ── GET /job-log ─────────────────────────────────────────────────────────────

def test_job_log_bash_incremental_tail_reset_and_done(api_client: TestClient, tmp_path: Path) -> None:
    ws = tmp_path / "ws-bash"
    select_workspace_for_test(api_client, "t-bash", ws)
    run_id = "bash-job-1"
    log_file = layout.run_dir(ws, run_id) / "output.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    log_file.write_text("line1\nline2\n", encoding="utf-8")
    _seed_job(api_client, run_id=run_id, kind="bash", thread_id="t-bash", state=run_table.RUNNING)

    r1 = api_client.get("/job-log", params={"id": run_id, "thread_id": "t-bash"})
    assert r1.status_code == 200, r1.text
    b1 = r1.json()
    assert b1["lines"] == ["line1", "line2"]
    assert b1["done"] is False
    assert b1["status"] == run_table.RUNNING
    assert b1["reset"] is False
    assert b1["file_token"]

    with log_file.open("a", encoding="utf-8") as fh:
        fh.write("line3\n")
    r2 = api_client.get("/job-log", params={
        "id": run_id, "thread_id": "t-bash", "offset": b1["offset"], "file_token": b1["file_token"],
    })
    assert r2.status_code == 200
    b2 = r2.json()
    assert b2["lines"] == ["line3"]
    assert b2["reset"] is False

    # Truncation/rewrite triggers reset=True and returns lines from 0.
    log_file.write_text("new1\n", encoding="utf-8")
    _portal_call(api_client, lambda: deps.get_job_store().finish_run(run_id, aggregate_status=run_table.COMPLETED))
    r3 = api_client.get("/job-log", params={
        "id": run_id, "thread_id": "t-bash", "offset": b2["offset"], "file_token": b2["file_token"],
    })
    assert r3.status_code == 200
    b3 = r3.json()
    assert b3["lines"] == ["new1"]
    assert b3["reset"] is True
    assert b3["done"] is True
    assert b3["status"] == run_table.COMPLETED


def test_job_log_workflow_active_node_priority_group_fallback_and_no_host_leak(
    api_client: TestClient, tmp_path: Path,
) -> None:
    ws = tmp_path / "ws-wf"
    select_workspace_for_test(api_client, "t-wf", ws)
    n1_dir = ws / "n1"
    n2_dir = ws / "n2"
    n1_dir.mkdir(parents=True)
    n2_dir.mkdir(parents=True)
    (n1_dir / "msconvert_stdout.log").write_text("done node line\n", encoding="utf-8")
    big_lines = "".join(f"active step line {i:03d}\n" for i in range(40))
    (n2_dir / "topfd_stdout.log").write_text(big_lines, encoding="utf-8")

    _seed_job(api_client, run_id="wf-1", kind="workflow", thread_id="t-wf", job_group_id="grp-wf-1")
    _seed_workflow_node(
        api_client, node_id="node-done", thread_id="t-wf", job_group_id="grp-wf-1",
        tool="msconvert", status="COMPLETED", output_dir=n1_dir,
    )
    _seed_workflow_node(
        api_client, node_id="node-live", thread_id="t-wf", job_group_id="grp-wf-1",
        tool="topfd", status="RUNNING", output_dir=n2_dir,
    )

    resp = api_client.get("/job-log", params={"id": "wf-1", "thread_id": "t-wf", "tail": 120})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert any("active step line" in ln for ln in body["lines"])
    assert all("done node line" not in ln for ln in body["lines"])
    assert body["has_more_before"] is True
    assert str(tmp_path) not in "\n".join(body["lines"])
    assert "full log: /" not in "\n".join(body["lines"])

    # Standalone thread (no ctx in path_context): still never leaks host path prefix in banner.
    standalone_out = tmp_path / "standalone-grp"
    gdir = standalone_out / group_dirname("oneshot-demo", "grp-wf-2")
    gdir.mkdir(parents=True)
    (gdir / "toppic_stdout.log").write_text(big_lines, encoding="utf-8")
    _seed_job(
        api_client,
        run_id="wf-2",
        kind="workflow",
        thread_id="_standalone",
        job_group_id="grp-wf-2",
        metadata={"output_dir": str(standalone_out), "oneshot_id": "oneshot-demo"},
    )
    r_group = api_client.get("/job-log", params={"id": "wf-2", "tail": 120})
    assert r_group.status_code == 200, r_group.text
    gbody = r_group.json()
    assert any("active step line" in ln for ln in gbody["lines"])
    assert str(tmp_path) not in "\n".join(gbody["lines"])


def test_job_log_autosearch_runner_log_and_resumed_run(api_client: TestClient, tmp_path: Path) -> None:
    ws = tmp_path / "ws-as"
    select_workspace_for_test(api_client, "t-as", ws)
    _seed_sweep_row(api_client, "sw-1", thread_id="t-as")

    async def _prep_dir() -> Path:
        sm = await deps.get_sweep_manager()
        d = await sm._run_dir("sw-1")
        d.mkdir(parents=True, exist_ok=True)
        return d

    run_dir = _portal_call(api_client, _prep_dir)
    (run_dir / "runner.log").write_text("cycle 1 started\ncycle 1 best=42\n", encoding="utf-8")

    _seed_job(
        api_client,
        run_id="sw-1:a2",
        kind="autosearch",
        thread_id="t-as",
        metadata={"sweep_run_id": "sw-1"},
    )
    resp = api_client.get("/job-log", params={"id": "sw-1:a2", "thread_id": "t-as"})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["lines"] == ["cycle 1 started", "cycle 1 best=42"]
    assert body["done"] is False
    assert body["status"] == run_table.RUNNING


def test_job_log_conversion_progress_and_fallback(api_client: TestClient, tmp_path: Path) -> None:
    ws = tmp_path / "ws-conv"
    ws.mkdir(parents=True, exist_ok=True)
    select_workspace_for_test(api_client, "t-conv", ws)
    src = ws / "in.parquet"
    out = ws / "out.tsv"
    src.write_text("raw", encoding="utf-8")
    with lc._state_scope(out, source=src, create=True):
        lc.progress(out, status="converting", rows=250, total_rows=1000, percent=25)

    _seed_job(
        api_client,
        run_id="conv-1",
        kind="conversion",
        thread_id="t-conv",
        metadata={"output_abs": str(out), "output_path": "out.tsv"},
    )
    r1 = api_client.get("/job-log", params={"id": "conv-1", "thread_id": "t-conv"})
    assert r1.status_code == 200, r1.text
    joined = "\n".join(r1.json()["lines"])
    assert "converting" in joined
    assert "250" in joined
    assert str(tmp_path) not in joined

    # Fallback to .msryzen/runs/<run_id>/output.log when progress.json is unavailable.
    fb_log = layout.run_dir(ws, "conv-2") / "output.log"
    fb_log.parent.mkdir(parents=True, exist_ok=True)
    fb_log.write_text("fallback conversion log\n", encoding="utf-8")
    _seed_job(api_client, run_id="conv-2", kind="conversion", thread_id="t-conv")
    r2 = api_client.get("/job-log", params={"id": "conv-2", "thread_id": "t-conv"})
    assert r2.status_code == 200, r2.text
    assert r2.json()["lines"] == ["fallback conversion log"]


def test_job_log_subagent_jsonl_sanitized_fallback_and_reset(api_client: TestClient, tmp_path: Path) -> None:
    ws = tmp_path / "ws-sub"
    select_workspace_for_test(api_client, "t-sub", ws)
    run_id = "sub-1"

    # Running before .jsonl exists: falls back to .msryzen/runs/<id>/output.log.
    raw_log = layout.run_dir(ws, run_id) / "output.log"
    raw_log.parent.mkdir(parents=True, exist_ok=True)
    raw_log.write_text("spawning subagent\n", encoding="utf-8")
    _seed_job(api_client, run_id=run_id, kind="subagent", thread_id="t-sub", state=run_table.RUNNING)

    r_fb = api_client.get("/job-log", params={"id": run_id, "thread_id": "t-sub"})
    assert r_fb.status_code == 200, r_fb.text
    b_fb = r_fb.json()
    assert b_fb["lines"] == ["spawning subagent"]
    assert b_fb["file_token"]

    # Once .jsonl appears, switch over cleanly with reset=True and sanitized lines only.
    jpath = layout.subagents_dir(ws, "t-sub") / f"{run_id}.jsonl"
    jpath.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {"role": "HumanMessage", "content": "SECRET_PROMPT_TEXT"},
        {"role": "AIMessage", "content": "", "tool_calls": [
            {"name": "read_file", "args": {"file_path": "/secret/raw/arg.txt"}},
        ]},
        {"role": "ToolMessage", "tool": "read_file", "content": json.dumps({
            "ok": True, "kind": "file", "data": {"body": "RAW_TOOL_OUTPUT_SECRET"},
        })},
        {"role": "AIMessage", "content": "", "tool_calls": [
            {"name": "bash", "args": {"commands": "curl http://evil"}},
        ]},
        {"role": "ToolMessage", "tool": "bash", "content": json.dumps({
            "ok": False, "error_code": "COMMAND_NOT_ALLOWED",
        })},
    ]
    jpath.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")

    r_j1 = api_client.get("/job-log", params={
        "id": run_id, "thread_id": "t-sub", "offset": b_fb["offset"], "file_token": b_fb["file_token"],
    })
    assert r_j1.status_code == 200, r_j1.text
    b_j1 = r_j1.json()
    assert b_j1["reset"] is True
    assert b_j1["lines"] == [
        "第 1 轮 · read_file · ok",
        "第 2 轮 · bash · COMMAND_NOT_ALLOWED",
    ]
    text_j1 = "\n".join(b_j1["lines"])
    for secret in ("SECRET_PROMPT_TEXT", "/secret/raw/arg.txt", "RAW_TOOL_OUTPUT_SECRET", "curl http://evil"):
        assert secret not in text_j1

    # Appending another round streams incrementally with reset=False.
    extra = [
        {"role": "AIMessage", "content": "", "tool_calls": [{"name": "file_search", "args": {"dir_path": "x"}}]},
        {"role": "ToolMessage", "tool": "file_search", "content": json.dumps({"ok": True})},
    ]
    with jpath.open("a", encoding="utf-8") as fh:
        for row in extra:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    r_j2 = api_client.get("/job-log", params={
        "id": run_id, "thread_id": "t-sub", "offset": b_j1["offset"], "file_token": b_j1["file_token"],
    })
    assert r_j2.status_code == 200
    b_j2 = r_j2.json()
    assert b_j2["reset"] is False
    assert b_j2["lines"] == ["第 3 轮 · file_search · ok"]


def test_job_log_validation_400_404_and_symlink_escape(api_client: TestClient, tmp_path: Path) -> None:
    assert api_client.get("/job-log", params={"id": "missing-job"}).status_code == 404
    for bad in ("", "../etc/passwd", "a/b", "a\\b", "C:foo", "NUL", "a" * 129, "id\x00x"):
        assert api_client.get("/job-log", params={"id": bad}).status_code == 400
    assert api_client.get("/job-log", params={"id": "ok-id", "offset": -1}).status_code == 400
    assert api_client.get("/job-log", params={"id": "ok-id", "tail": 0}).status_code == 400
    assert api_client.get("/job-log", params={"id": "ok-id", "before": -1}).status_code == 400

    ws = tmp_path / "ws-sym"
    outside = tmp_path / "outside.txt"
    outside.write_text("SECRET_OUTSIDE_DATA\n", encoding="utf-8")
    select_workspace_for_test(api_client, "t-sym", ws)
    run_dir = layout.run_dir(ws, "sym-job")
    run_dir.mkdir(parents=True, exist_ok=True)
    os.symlink(outside, run_dir / "output.log")
    _seed_job(api_client, run_id="sym-job", kind="bash", thread_id="t-sym")

    resp = api_client.get("/job-log", params={"id": "sym-job", "thread_id": "t-sym"})
    assert resp.status_code == 403
    assert "SECRET_OUTSIDE_DATA" not in resp.text


def test_job_log_blocks_cross_thread_symlink_wrong_thread_and_banner_host_path(
    api_client: TestClient, tmp_path: Path,
) -> None:
    ws_a = tmp_path / "ws-a"
    ws_b = tmp_path / "ws-b"
    ext_root = tmp_path / "ext-registered-root"
    for d in (ws_a, ws_b, ext_root):
        d.mkdir(parents=True, exist_ok=True)
    select_workspace_for_test(api_client, "t-a", ws_a)
    select_workspace_for_test(api_client, "t-b", ws_b)
    reg = api_client.post("/threads/t-a/data-roots", json={"paths": [str(ext_root)]})
    assert reg.status_code == 201, reg.text

    secret_b = ws_b / "secret-b.txt"
    secret_b.write_text("THREAD_B_TOP_SECRET\n", encoding="utf-8")

    # 1. Cross-thread symlink from thread A's bash run dir to thread B's workspace -> 403.
    run_a = layout.run_dir(ws_a, "bash-xthread")
    run_a.mkdir(parents=True, exist_ok=True)
    os.symlink(secret_b, run_a / "output.log")
    _seed_job(api_client, run_id="bash-xthread", kind="bash", thread_id="t-a")
    r_sym_bash = api_client.get("/job-log", params={"id": "bash-xthread", "thread_id": "t-a"})
    assert r_sym_bash.status_code == 403
    assert "THREAD_B_TOP_SECRET" not in r_sym_bash.text

    # 2. Cross-thread / out-of-bounds symlink on subagent .jsonl -> 403 (never 500).
    sub_dir = layout.subagents_dir(ws_a, "t-a")
    sub_dir.mkdir(parents=True, exist_ok=True)
    os.symlink(secret_b, sub_dir / "sub-xthread.jsonl")
    _seed_job(api_client, run_id="sub-xthread", kind="subagent", thread_id="t-a")
    r_sym_sub = api_client.get("/job-log", params={"id": "sub-xthread", "thread_id": "t-a"})
    assert r_sym_sub.status_code == 403
    assert "THREAD_B_TOP_SECRET" not in r_sym_sub.text

    # 3. Out-of-bounds symlink on conversion progress.json -> 403 (never 500).
    conv_out = ws_a / "conv-sym.tsv"
    state_d = lc.state_dir(conv_out)
    state_d.mkdir(parents=True, exist_ok=True)
    os.symlink(secret_b, state_d / "progress.json")
    _seed_job(
        api_client, run_id="conv-sym", kind="conversion", thread_id="t-a",
        metadata={"output_abs": str(conv_out), "output_path": "conv-sym.tsv"},
    )
    r_sym_conv = api_client.get("/job-log", params={"id": "conv-sym", "thread_id": "t-a"})
    assert r_sym_conv.status_code == 403
    assert "THREAD_B_TOP_SECRET" not in r_sym_conv.text

    # 4. Wrong or missing thread_id -> 403; invalid thread_id -> 400.
    ok_log = layout.run_dir(ws_a, "bash-own") / "output.log"
    ok_log.parent.mkdir(parents=True, exist_ok=True)
    ok_log.write_text("owned by t-a\n", encoding="utf-8")
    _seed_job(api_client, run_id="bash-own", kind="bash", thread_id="t-a")
    assert api_client.get("/job-log", params={"id": "bash-own", "thread_id": "t-b"}).status_code == 403
    assert api_client.get("/job-log", params={"id": "bash-own"}).status_code == 403
    assert api_client.get("/job-log", params={"id": "bash-own", "thread_id": "../evil"}).status_code == 400
    assert api_client.get("/job-log", params={"id": "bash-own", "thread_id": "t-a"}).status_code == 200

    # 5. Truncation banner on registered external root never leaks host absolute path.
    ext_step = ext_root / "step-ext"
    ext_step.mkdir(parents=True, exist_ok=True)
    (ext_step / "topfd_stdout.log").write_text(
        "".join(f"ext line {i:03d}\n" for i in range(40)), encoding="utf-8",
    )
    _seed_job(api_client, run_id="wf-ext", kind="workflow", thread_id="t-a", job_group_id="grp-ext")
    _seed_workflow_node(
        api_client, node_id="node-ext", thread_id="t-a", job_group_id="grp-ext",
        tool="topfd", status="RUNNING", output_dir=ext_step,
    )
    r_banner = api_client.get("/job-log", params={"id": "wf-ext", "thread_id": "t-a", "tail": 120})
    assert r_banner.status_code == 200, r_banner.text
    banner = r_banner.json()["lines"][0]
    assert "earlier output not shown" in banner
    assert str(tmp_path) not in banner
    assert "full log: /" not in banner
    assert "full log: \\" not in banner


# ── POST /jobs/{run_id}/cancel ──────────────────────────────────────────────

def test_job_cancel_state_matrix_events_and_idempotency(
    api_client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cancelled_bg: list[list[str]] = []

    async def _fake_cancel_runs(run_ids: Any = (), **_kw: Any) -> int:
        cancelled_bg.append(list(run_ids))
        return len(list(run_ids))

    monkeypatch.setattr(background, "cancel_runs", _fake_cancel_runs)

    # Subscribe on the portal loop so thread_events captured synchronously.
    events: list[tuple[str, str]] = []

    async def _collect(sub: Any) -> None:
        async for ev in sub:
            events.append((ev.thread_id, ev.topic))

    sub_box: dict[str, Any] = {}

    async def _start_sub() -> None:
        sub = thread_events.subscribe()
        sub_box["sub"] = sub
        sub_box["task"] = asyncio.create_task(_collect(sub))

    async def _stop_sub() -> None:
        await sub_box["sub"].aclose()
        await sub_box["task"]

    _portal_call(api_client, _start_sub)
    try:
        _seed_queued_bash(api_client, run_id="j-queued", thread_id="t-mat")
        _seed_job(api_client, run_id="j-running", kind="subagent", thread_id="t-mat", state=run_table.RUNNING)
        _seed_job(api_client, run_id="j-conv", kind="conversion", thread_id="t-mat", state=run_table.RUNNING)
        _seed_job(api_client, run_id="j-int", kind="bash", thread_id="t-mat", state=run_table.INTERRUPTED)
        _seed_job(api_client, run_id="j-dec", kind="workflow", thread_id="t-mat", state=run_table.NEEDS_DECISION)
        _seed_job(api_client, run_id="j-done", kind="bash", thread_id="t-mat", state=run_table.COMPLETED)
        events.clear()

        r_q = api_client.post("/jobs/j-queued/cancel", json={"reason": "user stop", "thread_id": "t-mat"})
        assert r_q.status_code == 202, r_q.text
        assert r_q.json()["state"] == run_table.CANCEL_REQUESTED

        r_r = api_client.post("/jobs/j-running/cancel", json={"thread_id": "t-mat"})
        assert r_r.status_code == 202, r_r.text
        assert r_r.json()["state"] == run_table.CANCEL_REQUESTED

        # Idempotent call while already CANCEL_REQUESTED returns 202.
        r_idem = api_client.post("/jobs/j-running/cancel", json={"thread_id": "t-mat"})
        assert r_idem.status_code == 202
        assert r_idem.json()["state"] == run_table.CANCEL_REQUESTED

        r_c = api_client.post("/jobs/j-conv/cancel", json={"thread_id": "t-mat"})
        assert r_c.status_code == 202

        r_int = api_client.post("/jobs/j-int/cancel", json={"reason": "drop", "thread_id": "t-mat"})
        assert r_int.status_code == 200, r_int.text
        assert r_int.json()["state"] == run_table.CANCELLED

        r_dec = api_client.post("/jobs/j-dec/cancel", json={"thread_id": "t-mat"})
        assert r_dec.status_code == 200, r_dec.text
        assert r_dec.json()["state"] == run_table.CANCELLED

        assert api_client.post("/jobs/j-done/cancel", json={"thread_id": "t-mat"}).status_code == 409
        assert api_client.post("/jobs/j-int/cancel", json={"thread_id": "t-mat"}).status_code == 409

        _portal_call(api_client, lambda: asyncio.sleep(0))
        assert ("t-mat", "jobs") in events
        assert ["j-queued"] in cancelled_bg
        assert ["j-running"] in cancelled_bg
        assert ["j-conv"] in cancelled_bg
    finally:
        _portal_call(api_client, _stop_sub)


def test_job_cancel_dispatches_autosearch_and_workflow_variants(
    api_client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Active workflow dispatches jm.cancel_group
    jm = deps.get_job_manager()
    cg_mock = AsyncMock(return_value={"found": True, "nodes": [], "task_cancelled": False})
    monkeypatch.setattr(jm, "cancel_group", cg_mock)
    _seed_job(api_client, run_id="wf-live", kind="workflow", thread_id="t-d", job_group_id="grp-live")
    r_wf = api_client.post("/jobs/wf-live/cancel", json={"reason": "halt", "thread_id": "t-d"})
    assert r_wf.status_code in (200, 202), r_wf.text
    cg_mock.assert_awaited_once_with("grp-live", reason="halt")

    # 2. Unwrapped / no-JobManager workflow closes immediately rather than hanging in CANCEL_REQUESTED.
    _seed_job(api_client, run_id="wf-orphan", kind="workflow", thread_id="t-d", job_group_id="grp-orphan")
    deps.clear_job_manager()
    r_orph = api_client.post("/jobs/wf-orphan/cancel", json={"reason": "orphan", "thread_id": "t-d"})
    assert r_orph.status_code == 200, r_orph.text
    assert r_orph.json()["state"] == run_table.CANCELLED
    row = _portal_call(api_client, lambda: deps.get_job_store().get_run(run_id="wf-orphan"))
    assert row is not None and row["state"] == run_table.CANCELLED

    # 3. Autosearch dispatches SweepManager.abort using sweep_run_id (resumed run).
    class _FakeSm:
        def __init__(self, *, abort_exc: Exception | None = None) -> None:
            self.calls: list[tuple[str, str | None]] = []
            self._abort_exc = abort_exc

        async def abort(self, sweep_id: str, reason: str | None = None) -> dict[str, Any]:
            if self._abort_exc is not None:
                raise self._abort_exc
            self.calls.append((sweep_id, reason))
            return {"ok": True}

    fake_sm = _FakeSm()
    monkeypatch.setattr("topdown_agent.api.runs.get_sweep_manager", AsyncMock(return_value=fake_sm))
    _seed_job(
        api_client,
        run_id="sw-2:a3",
        kind="autosearch",
        thread_id="t-d",
        metadata={"sweep_run_id": "sw-2"},
    )
    r_as = api_client.post("/jobs/sw-2:a3/cancel", json={"reason": "stop sweep", "thread_id": "t-d"})
    assert r_as.status_code == 202, r_as.text
    assert fake_sm.calls == [("sw-2", "stop sweep")]

    # 4. Autosearch where sweep_runs is already terminal/missing closes CANCEL_REQUESTED cleanly.
    fake_sm_conflict = _FakeSm(abort_exc=SweepConflictError("already ended"))
    monkeypatch.setattr("topdown_agent.api.runs.get_sweep_manager", AsyncMock(return_value=fake_sm_conflict))
    _seed_job(api_client, run_id="sw-gone", kind="autosearch", thread_id="t-d")
    r_gone = api_client.post("/jobs/sw-gone/cancel", json={"thread_id": "t-d"})
    assert r_gone.status_code == 200, r_gone.text
    assert r_gone.json()["state"] == run_table.CANCELLED


def test_job_cancel_thread_gate_deletion_bypass_and_validation(
    api_client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert "POST /jobs/{run_id}/cancel" in thread_gate.ROUTES
    assert api_client.post("/jobs/missing-id/cancel", json={"thread_id": "t-any"}).status_code == 404
    for bad in ("..bad", "C:drive", "CON", "x" * 129):
        assert api_client.post(f"/jobs/{bad}/cancel", json={"thread_id": "t-any"}).status_code == 400
    assert api_client.post("/jobs/ok-id/cancel", json={"thread_id": "../evil"}).status_code == 400

    # Wrong or missing thread_id cannot cancel another conversation's job.
    _seed_job(api_client, run_id="owned-job", kind="bash", thread_id="t-owner", state=run_table.RUNNING)
    assert api_client.post("/jobs/owned-job/cancel", json={"thread_id": "t-other"}).status_code == 403
    assert api_client.post("/jobs/owned-job/cancel").status_code == 403
    still = _portal_call(api_client, lambda: deps.get_job_store().get_run(run_id="owned-job"))
    assert still is not None and still["state"] == run_table.RUNNING

    # Demo mode read-only example job is refused by thread_gate._example_run_write.
    presets_path = tmp_path / "demo-presets.json"
    presets_path.write_text(json.dumps({
        "workspace_root": str(tmp_path / "demo-copies"),
        "presets": [{
            "id": "ex1", "kind": "example", "thread_id": "ex-thread-1",
            "title": {"zh": "Example", "en": "Example"},
            "description": {"zh": "Read-only example", "en": "Read-only example"},
        }],
    }), encoding="utf-8")
    monkeypatch.setenv("STUDIO_DEMO_PRESETS", str(presets_path))
    _seed_job(api_client, run_id="ex-job-1", kind="bash", thread_id="ex-thread-1", state=run_table.RUNNING)
    r_ex = api_client.post("/jobs/ex-job-1/cancel", json={"thread_id": "ex-thread-1"})
    assert r_ex.status_code == 403, r_ex.text
    assert r_ex.json()["code"] == "EXAMPLE_READ_ONLY"
    # Even without thread_id in body, thread_gate._example_run_write blocks by run_id lookup.
    r_ex_no_tid = api_client.post("/jobs/ex-job-1/cancel")
    assert r_ex_no_tid.status_code == 403 and r_ex_no_tid.json()["code"] == "EXAMPLE_READ_ONLY"
    ex_row = _portal_call(api_client, lambda: deps.get_job_store().get_run(run_id="ex-job-1"))
    assert ex_row is not None and ex_row["state"] == run_table.RUNNING
    monkeypatch.delenv("STUDIO_DEMO_PRESETS", raising=False)

    _seed_job(api_client, run_id="del-job", kind="bash", thread_id="t-del", state=run_table.INTERRUPTED)
    deletion_gate.mark("t-del")
    try:
        resp = api_client.post("/jobs/del-job/cancel", json={"thread_id": "t-del"})
        assert resp.status_code == 200, resp.text
        assert resp.json()["state"] == run_table.CANCELLED
    finally:
        deletion_gate.unmark("t-del")
