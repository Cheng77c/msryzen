"""Red-first tests for bounded timeout, cooperative cancellation, cleanup, and API contracts."""
from __future__ import annotations

import asyncio
import errno
import json
import os
import stat
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from topdown_agent.agent.tools import visualize as viz_tool
from topdown_agent.service import bounded_walk, staging
from topdown_agent.service import viewer_client as vc
from topdown_agent.service import viewer_stage as vs
from topdown_agent.workspace import layout
from topdown_agent.workspace.paths import PathContext, RootRef


def _make_trial(tmp_path: Path, *, num_files: int = 3, mzml_size: int = 4096) -> tuple[Path, Path, Path, vs.SessionScope]:
    ws = tmp_path / "ws"
    run = ws / layout.PRODUCT_RUNS_DIR / "20261115T0000-r-1"
    spectra_dir = ws / "raw"
    spectra_dir.mkdir(parents=True, exist_ok=True)
    mzml = spectra_dir / "s1.mzML"
    mzml.write_bytes(b"Z" * mzml_size)

    msalign = ws / "shared" / "s1_ms2.msalign"
    msalign.parent.mkdir(parents=True, exist_ok=True)
    msalign.write_text("BEGIN IONS\nEND IONS\n", encoding="utf-8")

    trial = run / "trials" / "t_01"
    trial.mkdir(parents=True, exist_ok=True)
    (run / "config.yaml").write_text(
        f"mzml_path: {mzml}\ndataset_path: {msalign}\n",
        encoding="utf-8",
    )
    for idx in range(num_files):
        (trial / f"p_{idx:03d}.tsv").write_text(f"row\t{idx}\n", encoding="utf-8")
    return ws, run, trial, vs.SessionScope("t1", str(ws))


def _make_toppic_node(tmp_path: Path, *, mzml_bytes: bytes = b"<mzML/>") -> tuple[Path, Path, SimpleNamespace, object, vs.SessionScope]:
    ws = tmp_path / "ws"
    run = ws / layout.PRODUCT_RUNS_DIR / "20261115T0000-r-node"
    mzml = ws / "raw" / "s1.mzML"
    mzml.parent.mkdir(parents=True, exist_ok=True)
    mzml.write_bytes(mzml_bytes)

    toppic_dir = run / "toppic"
    toppic_dir.mkdir(parents=True, exist_ok=True)
    prsm = toppic_dir / "s1_ms2_toppic_prsm.tsv"
    prsm.write_text("Prsm\t1\n", encoding="utf-8")

    node = SimpleNamespace(
        node_id="n-toppic",
        root_id="root-1",
        tool="toppic",
        status="COMPLETED",
        output_dir=str(toppic_dir),
        output_files=[str(prsm)],
        job_group_id=None,
        inputs=[SimpleNamespace(path=str(mzml), source_node_id=None)],
    )
    store = MagicMock()
    store.get_root_thread = AsyncMock(return_value="t1")
    store.list_nodes_by_job_group = AsyncMock(return_value=[])
    store.get_node = AsyncMock(return_value=None)
    return ws, run, node, store, vs.SessionScope("t1", str(ws))


def test_timeout_constant_reuses_sync_tool_precedent_and_drops_size_count_limits():
    assert getattr(vs, "STAGE_TIMEOUT_S", None) == 120.0
    assert not hasattr(vs, "STAGE_MAX_BYTES")
    assert not hasattr(vs, "STAGE_MAX_FILES")
    assert not hasattr(vs, "STAGE_WALK_MAX_ENTRIES")


def test_slow_chunked_copy_times_out_stops_worker_and_cleans_partial(monkeypatch, tmp_path):
    chunk_size = 1024
    _, run, trial, scope = _make_trial(tmp_path, num_files=2, mzml_size=chunk_size * 10)
    monkeypatch.setattr(staging, "try_clone", lambda src, dst: False)
    monkeypatch.setattr(vs, "STAGE_TIMEOUT_S", 10.0)
    monkeypatch.setattr(vs, "STAGE_COPY_CHUNK_BYTES", chunk_size)

    clock = {"now": 1000.0}
    chunks_written = {"count": 0}
    orig_write = os.write

    def slow_write(fd, data):
        out = orig_write(fd, data)
        chunks_written["count"] += 1
        if len(data) == chunk_size:
            clock["now"] += 4.0  # 3 chunks -> 1012.0 >= 1010.0 deadline
        return out

    monkeypatch.setattr(vs.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(vs.os, "write", slow_write)

    base = [(str(trial), "TD_TOPPIC_NATIVE")]
    cands, reason = asyncio.run(vs.plan_path_import(str(trial), "TD_TOPPIC_NATIVE", base, scope))
    assert cands == []
    assert reason == vs.STAGE_TIMEOUT_REASON
    assert vs.is_timeout_reason(reason) is True

    stopped_at = chunks_written["count"]
    assert stopped_at < 10
    time.sleep(0.05)
    assert chunks_written["count"] == stopped_at

    stage = run / ".viewer-stage" / trial.name
    assert list(stage.rglob(".copy-*")) == []
    assert not (stage / "msconvert" / "s1.mzML").exists()

    # Subsequent retry with normal speed succeeds cleanly.
    monkeypatch.undo()
    monkeypatch.setattr(staging, "try_clone", lambda src, dst: False)
    cands2, reason2 = asyncio.run(vs.plan_path_import(str(trial), "TD_TOPPIC_NATIVE", base, scope))
    assert reason2 is None
    assert (stage / "msconvert" / "s1.mzML").read_bytes() == b"Z" * (chunk_size * 10)


def test_timeout_mid_copy_keeps_prior_intact_dst_and_registers_completed_files(monkeypatch, tmp_path):
    chunk_size = 1024
    ws, run, trial, scope = _make_trial(tmp_path, num_files=2, mzml_size=chunk_size * 6)
    monkeypatch.setattr(staging, "try_clone", lambda src, dst: False)
    base = [(str(trial), "TD_TOPPIC_NATIVE")]

    # First run completes cleanly.
    cands, reason = asyncio.run(vs.plan_path_import(str(trial), "TD_TOPPIC_NATIVE", base, scope))
    assert reason is None
    stage = run / ".viewer-stage" / trial.name
    staged_mzml = stage / "msconvert" / "s1.mzML"
    old_bytes = staged_mzml.read_bytes()

    # Now update mzml + add one new file; make mzml time out on chunk 3.
    new_file = trial / "z_extra.tsv"
    new_file.write_text("fresh\n", encoding="utf-8")
    raw_mzml = ws / "raw" / "s1.mzML"
    raw_mzml.write_bytes(b"N" * (chunk_size * 6))
    os.utime(raw_mzml, ns=(raw_mzml.stat().st_atime_ns, raw_mzml.stat().st_mtime_ns + 5_000_000_000))

    monkeypatch.setattr(vs, "STAGE_TIMEOUT_S", 10.0)
    monkeypatch.setattr(vs, "STAGE_COPY_CHUNK_BYTES", chunk_size)
    clock = {"now": 500.0}
    orig_write = os.write

    def fail_on_mzml_chunks(fd, data):
        res = orig_write(fd, data)
        if data[:1] == b"N":
            clock["now"] += 4.0
        return res

    monkeypatch.setattr(vs.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(vs.os, "write", fail_on_mzml_chunks)

    cands2, reason2 = asyncio.run(vs.plan_path_import(str(trial), "TD_TOPPIC_NATIVE", base, scope))
    assert cands2 == []
    assert vs.is_timeout_reason(reason2)
    # Prior intact staged mzML was not destroyed before hold copy succeeded.
    assert staged_mzml.read_bytes() == old_bytes
    assert list(stage.rglob(".copy-*")) == []


def test_task_cancel_stops_worker_joins_and_masks_cancel_during_registration(monkeypatch, tmp_path):
    chunk_size = 1024
    _, run, trial, scope = _make_trial(tmp_path, num_files=3, mzml_size=chunk_size * 8)
    monkeypatch.setattr(staging, "try_clone", lambda src, dst: False)
    monkeypatch.setattr(vs, "STAGE_COPY_CHUNK_BYTES", chunk_size)

    in_chunk = threading.Event()
    release_chunk = threading.Event()
    worker_done = threading.Event()
    orig_place_batch = vs._place_batch
    orig_write = os.write

    def tracked_write(fd, data):
        out = orig_write(fd, data)
        if len(data) == chunk_size and not in_chunk.is_set():
            in_chunk.set()
            assert release_chunk.wait(timeout=5.0)
        return out

    def wrapped_place_batch(*args, **kwargs):
        try:
            return orig_place_batch(*args, **kwargs)
        finally:
            worker_done.set()

    monkeypatch.setattr(vs.os, "write", tracked_write)
    monkeypatch.setattr(vs, "_place_batch", wrapped_place_batch)

    spawned_walks = {"count": 0}
    orig_walk = bounded_walk.walk

    def spy_walk(*args, **kwargs):
        if bounded_walk._CANCEL.get() is not None and bounded_walk._ISOLATE.get():
            spawned_walks["count"] += 1
        return orig_walk(*args, **kwargs)

    monkeypatch.setattr(bounded_walk, "walk", spy_walk)

    async def scenario():
        base = [(str(trial), "TD_TOPPIC_NATIVE")]
        task = asyncio.create_task(vs.plan_path_import(str(trial), "TD_TOPPIC_NATIVE", base, scope))
        while not in_chunk.is_set():
            await asyncio.sleep(0.005)
        task.cancel()
        # Allow worker thread to observe cancel_event and unwind once we unblock chunk I/O.
        release_chunk.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        # Worker must already have exited cleanly before CancelledError propagates!
        assert worker_done.is_set() is True

    asyncio.run(scenario())
    stage = run / ".viewer-stage" / trial.name
    assert list(stage.rglob(".copy-*")) == []
    assert spawned_walks["count"] == 0
    # Ledger must remain intact and record every file finished before cancellation.
    manifest = staging.created_manifest(stage)
    assert isinstance(manifest, dict)
    assert len(manifest) >= 1


def test_cancel_after_rename_before_registration_still_records_ledger_and_cleans(monkeypatch, tmp_path):
    _, run, trial, scope = _make_trial(tmp_path, num_files=2, mzml_size=256)
    monkeypatch.setattr(staging, "try_clone", lambda src, dst: False)

    renamed = threading.Event()
    proceed = threading.Event()
    orig_rename = vs.fs.rename_noreplace

    def hook_rename(*args, **kwargs):
        res = orig_rename(*args, **kwargs)
        if not renamed.is_set():
            renamed.set()
            assert proceed.wait(timeout=5.0)
        return res

    monkeypatch.setattr(vs.fs, "rename_noreplace", hook_rename)

    async def scenario():
        base = [(str(trial), "TD_TOPPIC_NATIVE")]
        task = asyncio.create_task(vs.plan_path_import(str(trial), "TD_TOPPIC_NATIVE", base, scope))
        while not renamed.is_set():
            await asyncio.sleep(0.005)
        task.cancel()
        proceed.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    stage = run / ".viewer-stage" / trial.name
    manifest = staging.created_manifest(stage)
    assert len(manifest) >= 1
    assert list(stage.rglob(".copy-*")) == []


def test_no_file_count_or_mzml_byte_size_limit(monkeypatch, tmp_path):
    # 600+ regular files + >256 MiB sparse mzML must both stage cleanly without limit rejection.
    ws, run, trial, scope = _make_trial(tmp_path, num_files=605, mzml_size=64)
    raw_mzml = ws / "raw" / "s1.mzML"
    with open(raw_mzml, "wb") as handle:
        handle.truncate(260 * 1024 * 1024)

    monkeypatch.setattr(staging, "check_space", lambda *a, **kw: None)
    orig_try_clone = staging.try_clone

    def fast_clone(src, dst):
        if Path(src) == raw_mzml:
            with open(dst, "wb") as out:
                out.truncate(260 * 1024 * 1024)
            os.utime(dst, ns=(raw_mzml.stat().st_atime_ns, raw_mzml.stat().st_mtime_ns))
            return True
        return orig_try_clone(src, dst)

    monkeypatch.setattr(staging, "try_clone", fast_clone)

    base = [(str(trial), "TD_TOPPIC_HTML")]
    cands, reason = asyncio.run(vs.plan_path_import(str(trial), "TD_TOPPIC_HTML", base, scope))
    assert reason is None
    stage = run / ".viewer-stage" / trial.name
    assert (stage / "msconvert" / "s1.mzML").stat().st_size == 260 * 1024 * 1024
    assert len(list((stage / "toppic").glob("p_*.tsv"))) == 605


def test_readonly_source_is_owner_writable_and_enospc_maps_to_staging_no_space(monkeypatch, tmp_path):
    _, run, trial, scope = _make_trial(tmp_path, num_files=2, mzml_size=512)
    monkeypatch.setattr(staging, "try_clone", lambda src, dst: False)
    ro = trial / "p_000.tsv"
    ro.chmod(0o444)

    # POSIX dir-fd path:
    base = [(str(trial), "TD_TOPPIC_NATIVE")]
    cands, reason = asyncio.run(vs.plan_path_import(str(trial), "TD_TOPPIC_NATIVE", base, scope))
    assert reason is None
    stage = run / ".viewer-stage" / trial.name
    assert (stage / "toppic" / "p_000.tsv").stat().st_mode & stat.S_IWUSR

    # Fallback non-fd path (parent_fd=None):
    ro2 = trial / "p_002_ro.tsv"
    ro2.write_text("row\tro\n", encoding="utf-8")
    ro2.chmod(0o444)
    monkeypatch.setattr(vs, "_open_stage_dir_fd", lambda *a, **kw: None)
    cands2, reason2 = asyncio.run(vs.plan_path_import(str(trial), "TD_TOPPIC_NATIVE", base, scope))
    assert reason2 is None
    assert (stage / "toppic" / "p_002_ro.tsv").stat().st_mode & stat.S_IWUSR

    # ENOSPC during write -> StagingNoSpace -> written STAGE_FAILED reason (not timeout)
    def enospc_write(fd, data):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(vs.os, "write", enospc_write)
    (trial / "new_big.tsv").write_text("abc\n", encoding="utf-8")
    cands3, reason3 = asyncio.run(vs.plan_path_import(str(trial), "TD_TOPPIC_NATIVE", base, scope))
    assert cands3 == []
    assert reason3 and not vs.is_timeout_reason(reason3)


def test_visualize_tool_timeout_envelope_and_walk_dedup(monkeypatch, tmp_path):
    ws, run, trial, _ = _make_trial(tmp_path, num_files=4, mzml_size=2048)

    adapter = MagicMock()
    adapter.workspace_root = str(ws)
    adapter.path_context = AsyncMock(return_value=PathContext("t1", RootRef("ws", ws), {"ws": ws}, MagicMock()))
    adapter._jm._store.get_root_thread = AsyncMock(return_value="t1")
    adapter._jm._store.list_nodes_by_job_group = AsyncMock(return_value=[])
    adapter.query_job = AsyncMock(return_value=None)
    (tool,) = viz_tool.build_visualize_tools(adapter)

    # Walk deduplication check: validate_source_directory + plan_path_import in one prepare call should walk once.
    walk_calls = {"count": 0}
    orig_walk = vs.os.walk

    def counting_walk(top, *args, **kwargs):
        if Path(top).resolve() == trial.resolve():
            walk_calls["count"] += 1
        return orig_walk(top, *args, **kwargs)

    monkeypatch.setattr(vs.os, "walk", counting_walk)
    monkeypatch.setattr(
        vc,
        "prepare",
        lambda *, candidates, slug, name, **kw: {
            "slug": slug,
            "url": f"https://viewer.example.org/datasets/{slug}",
            "views": [],
            "counts": {},
        },
    )
    out_ok = json.loads(
        asyncio.run(
            tool.ainvoke(
                {"action": "prepare", "path": str(trial), "import_type": "TD_TOPPIC_NATIVE"},
                config={"configurable": {"thread_id": "t1"}},
            )
        )
    )
    assert out_ok["ok"] is True
    assert walk_calls["count"] <= 1

    # Timeout via plan_path_import -> STAGE_TIMEOUT + retryable=True + English actionable msg.
    async def fake_timeout(*args, **kwargs):
        return [], vs.STAGE_TIMEOUT_REASON

    monkeypatch.setattr(vs, "plan_path_import", fake_timeout)
    out_to = json.loads(
        asyncio.run(
            tool.ainvoke(
                {"action": "prepare", "path": str(trial), "import_type": "TD_TOPPIC_NATIVE"},
                config={"configurable": {"thread_id": "t1"}},
            )
        )
    )
    assert out_to["ok"] is False
    assert out_to["error_code"] == "STAGE_TIMEOUT"
    assert out_to["retryable"] is True
    assert "retry" in out_to["message"].lower()

    # Timeout during adapt path validate_source_directory -> STAGE_TIMEOUT + retryable=True.
    def raise_timeout(*args, **kwargs):
        raise vs.StageTimeoutError(vs.STAGE_TIMEOUT_REASON)

    monkeypatch.setattr(vs, "validate_source_directory", raise_timeout)
    out_adapt = json.loads(
        asyncio.run(
            tool.ainvoke(
                {"action": "adapt", "path": str(trial)},
                config={"configurable": {"thread_id": "t1"}},
            )
        )
    )
    assert out_adapt["ok"] is False
    assert out_adapt["error_code"] == "STAGE_TIMEOUT"
    assert out_adapt["retryable"] is True

    # Timeout via plan_import (node_id) -> STAGE_TIMEOUT + retryable=True.
    ws_n, _run_n, node, store, _ = _make_toppic_node(tmp_path / "node_to")
    adapter.workspace_root = str(ws_n)
    adapter._jm._store = store
    adapter.query_job = AsyncMock(return_value=node)

    async def fake_plan_import_timeout(*args, **kwargs):
        return [], vs.STAGE_TIMEOUT_REASON

    monkeypatch.setattr(vs, "plan_import", fake_plan_import_timeout)
    out_node = json.loads(
        asyncio.run(
            tool.ainvoke(
                {"action": "prepare", "node_id": node.node_id},
                config={"configurable": {"thread_id": "t1"}},
            )
        )
    )
    assert out_node["ok"] is False
    assert out_node["error_code"] == "STAGE_TIMEOUT"
    assert out_node["retryable"] is True


def test_wait_for_timeout_and_adaptation_timeout_stop_cleanly(monkeypatch, tmp_path):
    _, run, node, store, scope = _make_toppic_node(tmp_path)
    worker_exited = threading.Event()
    monkeypatch.setattr(vs, "STAGE_TIMEOUT_S", 0.05)

    def blocked_build(*args, **kwargs):
        ev = bounded_walk._CANCEL.get()
        assert ev is not None
        try:
            # Wait cooperatively until wait_for timeout sets cancel_event (no blind sleep race).
            assert ev.wait(timeout=5.0)
            vs._check_budget()
        finally:
            worker_exited.set()

    monkeypatch.setattr(vs, "_build_adaptation_stage", blocked_build)
    staged, reason = asyncio.run(vs.stage_for_adaptation(store, node, scope))
    assert staged is None
    assert reason == vs.STAGE_TIMEOUT_REASON
    assert worker_exited.is_set() is True

    # Direct validate_source_directory respects walk budget on fake clock too.
    ws2, _, trial2, scope2 = _make_trial(tmp_path / "walk_to", num_files=5)
    clock = {"now": 10.0}
    monkeypatch.setattr(vs.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(vs, "STAGE_TIMEOUT_S", 5.0)
    orig_sensitive = vs._entry_is_sensitive

    def tick_sensitive(*args, **kwargs):
        clock["now"] += 3.0
        return orig_sensitive(*args, **kwargs)

    monkeypatch.setattr(vs, "_entry_is_sensitive", tick_sensitive)
    with pytest.raises(vs.StageTimeoutError):
        vs.validate_source_directory(str(trial2), scope2)

