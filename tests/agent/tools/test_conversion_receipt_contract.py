"""Registered conversion receipts follow the integration ok convention."""
import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tests.service.test_transition_streaming import source_table
from topdown_agent.agent.tools import library
from topdown_agent.platform_layer import proc


@pytest.mark.parametrize("kind", ["success", "missing_source", "invalid_input", "status", "verify"])
async def test_review_receipts_have_explicit_ok(tmp_path, kind, file_workspace):
    source = source_table(tmp_path)
    adapter = SimpleNamespace(_workspace_root=tmp_path)
    config = await file_workspace(adapter)
    tool = library.build_library_tools(adapter)[0].with_config(config)
    args = {"source_path": str(source), "output_path": "converted.tsv", "wait": True}
    if kind == "missing_source":
        args.pop("source_path")
    elif kind == "invalid_input":
        source.write_bytes(b"ordinary non-parquet text")
    elif kind == "status":
        args = {"action": "status", "output_path": "converted.tsv"}
    elif kind == "verify":
        library.conversion.convert_library(source, tmp_path / "converted.tsv")
        args["action"] = "verify"
    result = json.loads(await tool.ainvoke(args))
    # A wait=True conversion that ends unconverted is the call's own failure.
    assert result.get("ok") is (kind not in ("missing_source", "invalid_input")), result
    if kind == "missing_source":
        assert result["error_code"] == "CONVERSION_REFUSED" and "source_path" in result["message"], result
    elif kind == "invalid_input":
        assert result["data"]["status"] == "failed" and result["data"]["error"] and result["next_step"], result
        assert result["error_code"] == "CONVERSION_READER_UNBOUNDED", result
    elif kind != "status":
        assert result["status"] == "converted" and result["rows"] == 2
        assert result["engine_read_verified"] is False and "run_workflow" in result["next_action"]
        assert adapter._library_conversion_jobs[str(tmp_path / "converted.tsv")].result()["ok"] is True
    else:
        assert result["status"] == "not_started" and result["active"] is False


@pytest.mark.parametrize("action", ["status", "cancel"])
@pytest.mark.parametrize("status", ["failed", "cancelled", "interrupted", "converting", "converted", "not_started"])
async def test_old_progress_reports_are_normalized(tmp_path, monkeypatch, action, status, file_workspace):
    saved = {"status": status, "rows": 3, "error": "original detail", "resumable": True}
    monkeypatch.setattr(library, "_status", lambda _: dict(saved))
    tool_adapter = SimpleNamespace(_workspace_root=tmp_path)
    config = await file_workspace(tool_adapter)
    tool = library.build_library_tools(tool_adapter)[0].with_config(config)
    result = json.loads(await tool.ainvoke({"action": action, "output_path": "converted.tsv"}))
    expected_status = "interrupted" if action == "status" and status == "converting" else status
    assert result.get("ok") is True, result
    assert ("error_code" in result) is (expected_status == "failed"), result
    assert result["status"] == expected_status and result["rows"] == 3
    assert result["error"] == saved["error"] and result["resumable"] is True


@pytest.mark.parametrize("cause,code,expected", [
    ("limit:CPU", -24, "cpu_limit"), ("limit:WALL", -15, "wall_clock_limit"),
    ("limit:MEM", -15, "memory_insufficient"), ("limit:DISK", -15, "disk_insufficient"),
    ("limit:FSIZE", -25, "disk_insufficient"), ("cancelled", -15, "cancelled"),
    ("exited", -9, "failed"), ("exited", 70, "memory_insufficient"),
    ("exited", 71, "disk_insufficient"), ("exited", 72, "reader_unbounded"),
    ("exited", 73, "cancelled"),
])
async def test_worker_stops_are_named_by_their_code(tmp_path, monkeypatch, cause, code, expected, file_workspace):
    source = source_table(tmp_path)
    stderr = asyncio.StreamReader()
    stderr.feed_data(b"original worker detail")
    stderr.feed_eof()
    handle = SimpleNamespace(stderr=stderr, wait=AsyncMock(return_value=proc.Outcome(cause, code, .1)),
                             stop=AsyncMock())
    monkeypatch.setattr(library.proc, "spawn", AsyncMock(return_value=handle))
    adapter = SimpleNamespace(_workspace_root=tmp_path)
    config = await file_workspace(adapter)
    tool = library.build_library_tools(adapter)[0].with_config(config)
    result = json.loads(await tool.ainvoke({"source_path": str(source), "output_path": "converted.tsv", "wait": True}))
    # Every worker stop, cancelled included, ends the wait=True call as a failure named by its code.
    assert result.get("ok") is False and result["next_step"], result
    data = result["data"]
    assert data["stop_reason"] == expected and data["error"] == "original worker detail"
    assert data["status"] == ("cancelled" if expected == "cancelled" else "failed"), result
    assert result["error_code"] == f"CONVERSION_{expected.upper()}", result
    # The internal task is also a receipt consumer; an outer JSON wrapper alone
    # must not leave F's direct worker-return paths without the execution flag.
    assert adapter._library_conversion_jobs[str(tmp_path / "converted.tsv")].result()["ok"] is True


async def test_a_worker_error_reaches_the_model_without_server_directories(tmp_path, monkeypatch, file_workspace):
    source = source_table(tmp_path)
    stderr = asyncio.StreamReader()
    stderr.feed_data(f"Traceback (most recent call last):\nValueError: bad state {tmp_path}/x/ledger.sqlite3".encode())
    stderr.feed_eof()
    handle = SimpleNamespace(stderr=stderr, wait=AsyncMock(return_value=proc.Outcome("exited", 1, .1)),
                             stop=AsyncMock())
    monkeypatch.setattr(library.proc, "spawn", AsyncMock(return_value=handle))
    tool_adapter = SimpleNamespace(_workspace_root=tmp_path)
    config = await file_workspace(tool_adapter)
    tool = library.build_library_tools(tool_adapter)[0].with_config(config)
    result = json.loads(await tool.ainvoke({"source_path": str(source), "output_path": "converted.tsv", "wait": True}))
    assert result.get("ok") is False and result["error_code"] == "CONVERSION_FAILED", result
    assert result["data"]["error"] == "ValueError: bad state ledger.sqlite3", result
    assert "ValueError: bad state ledger.sqlite3" in result["message"], result
    for text in (result["message"], json.dumps(result["data"]["error"])):
        assert str(tmp_path) not in text and "Traceback" not in text, result


async def test_background_running_cancel_and_finished_status(tmp_path, monkeypatch, file_workspace):
    source = source_table(tmp_path)
    entered, waiting = asyncio.Event(), asyncio.Event()
    stderr = asyncio.StreamReader()
    stderr.feed_eof()

    async def wait():
        entered.set()
        await waiting.wait()

    handle = SimpleNamespace(stderr=stderr, wait=wait, stop=AsyncMock())
    monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "0.02")
    monkeypatch.setattr(library.proc, "spawn", AsyncMock(return_value=handle))
    adapter = SimpleNamespace(_workspace_root=tmp_path)
    config = await file_workspace(adapter)
    tool = library.build_library_tools(adapter)[0].with_config(config)
    args = {"source_path": str(source), "output_path": "converted.tsv"}
    try:
        started = json.loads(await tool.ainvoke(args))
        await asyncio.wait_for(entered.wait(), 3)
        running = json.loads(await tool.ainvoke(args))
        assert started.get("ok") is True and started["status"] == "background", started
        assert running.get("ok") is True and running["status"] == "running", running
        active = json.loads(await tool.ainvoke({"action": "status", "output_path": "converted.tsv"}))
        assert active["ok"] is True and active["active"] is True
        cancelled = json.loads(await tool.ainvoke({"action": "cancel", "output_path": "converted.tsv"}))
        assert cancelled.get("ok") is True and cancelled["status"] == "cancelled", cancelled
        task = adapter._library_conversion_jobs[str(tmp_path / "converted.tsv")]
        assert task.result()["ok"] is True
        status = json.loads(await tool.ainvoke({"action": "status", "output_path": "converted.tsv"}))
        assert status["ok"] is True and status["status"] == "cancelled" and status["active"] is False
        handle.stop.assert_awaited()
    finally:
        task = adapter._library_conversion_jobs.get(str(tmp_path / "converted.tsv"))
        if task and not task.done():
            task.cancel()
            await task


async def test_verification_exception_is_named_by_its_code(tmp_path, monkeypatch, file_workspace):
    source = source_table(tmp_path)
    output = tmp_path / "converted.tsv"
    library.conversion.convert_library(source, output)
    monkeypatch.setattr(library, "_verify_conversion", AsyncMock(side_effect=MemoryError("original verification detail")))
    adapter = SimpleNamespace(_workspace_root=tmp_path)
    config = await file_workspace(adapter)
    tool = library.build_library_tools(adapter)[0].with_config(config)
    result = json.loads(await tool.ainvoke({"action": "verify", "source_path": str(source),
        "output_path": str(output), "wait": True}))
    assert result.get("ok") is False and result["data"]["stop_reason"] == "memory_insufficient", result
    assert result["error_code"] == "CONVERSION_MEMORY_INSUFFICIENT" and result["next_step"]
    assert result["data"]["error"] == "original verification detail"
    assert adapter._library_conversion_jobs[str(output)].result()["ok"] is True
