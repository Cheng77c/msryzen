"""Conversion results share the explicit success flag used by other tools."""
import asyncio
import json
from types import SimpleNamespace

import pytest

from tests.service.test_transition_streaming import source_table
from topdown_agent.agent.tools import library


def assert_failed_call(result, code):
    from langchain_core.messages import ToolMessage

    from topdown_agent.agent.tool_result import Outcome, outcome

    assert result.get("ok") is False and result["error_code"] == code and result["next_step"], result
    assert result["data"]["status"] == "failed" and result["data"]["error"], result
    msg = ToolMessage(content=json.dumps(result), tool_call_id="c1", name="convert_library")
    assert outcome(msg) is Outcome.FAILED


async def conversion_tool(root, file_workspace):
    adapter = SimpleNamespace(_workspace_root=root)
    config = await file_workspace(adapter)
    return adapter, library.build_library_tools(adapter)[0].with_config(config)


@pytest.mark.parametrize("action,resume", [("start", False), ("start", True), ("verify", False)])
async def test_preparation_failures_have_ok_false(tmp_path, action, resume, file_workspace):
    _, tool = await conversion_tool(tmp_path, file_workspace)
    result = json.loads(await tool.ainvoke({"action": action, "resume": resume,
        "source_path": "absent.parquet", "output_path": "result.tsv", "wait": True}))
    assert result["error_code"] == "FILE_NOT_FOUND" and "absent.parquet" in result["message"], result
    assert result.get("ok") is False and result["next_step"], result


@pytest.mark.parametrize("resume", [False, True])
async def test_worker_failures_report_a_failed_conversion(tmp_path, resume, file_workspace):
    source = source_table(tmp_path, metadata=False)
    _, tool = await conversion_tool(tmp_path, file_workspace)
    result = json.loads(await tool.ainvoke({"source_path": str(source),
        "output_path": "result.tsv", "resume": resume, "wait": True}))
    assert not (tmp_path / "result.tsv").exists()
    # wait=True ran the conversion as the call: its failure is the call's failure.
    assert_failed_call(result, "CONVERSION_FAILED")


async def test_background_failure_is_preserved_by_status(tmp_path, monkeypatch, file_workspace):
    monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "0.0")
    source = source_table(tmp_path, metadata=False)
    adapter, tool = await conversion_tool(tmp_path, file_workspace)
    started = json.loads(await tool.ainvoke({"source_path": str(source), "output_path": "result.tsv"}))
    await adapter._library_conversion_jobs[str(tmp_path / "result.tsv")]
    result = json.loads(await tool.ainvoke({"action": "status", "output_path": "result.tsv"}))
    assert result["status"] == "failed" and result["error"] and not result["active"], result
    assert result.get("ok") is True and result["error_code"] == "CONVERSION_FAILED", result
    assert started.get("ok") is True and started["status"] == "background", started


async def test_verification_failure_reports_a_failed_conversion(tmp_path, file_workspace):
    source = source_table(tmp_path)
    _, tool = await conversion_tool(tmp_path, file_workspace)
    result = json.loads(await tool.ainvoke({"action": "verify", "source_path": str(source),
                                          "output_path": "absent.tsv", "wait": True}))
    assert_failed_call(result, "CONVERSION_FAILED")


async def test_cancel_and_persisted_cancel_report_the_cancelled_status(tmp_path, monkeypatch, file_workspace):
    source = source_table(tmp_path)
    output = tmp_path / "result.tsv"
    library.conversion.convert_library(source, output)
    started = asyncio.Event()

    async def pending(*args):
        started.set()
        await asyncio.Event().wait()

    monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "0.02")
    monkeypatch.setattr(library, "_verify_conversion", pending)
    adapter, tool = await conversion_tool(tmp_path, file_workspace)
    await tool.ainvoke({"action": "verify", "source_path": str(source), "output_path": "result.tsv"})
    await started.wait()
    running = json.loads(await tool.ainvoke({"source_path": str(source), "output_path": "result.tsv"}))
    active = json.loads(await tool.ainvoke({"action": "status", "output_path": "result.tsv"}))
    cancelled = json.loads(await tool.ainvoke({"action": "cancel", "output_path": "result.tsv"}))
    # A new adapter reads the persisted terminal state, rather than the completed task.
    _, fresh = await conversion_tool(tmp_path, file_workspace)
    persisted = json.loads(await fresh.ainvoke({"action": "cancel", "output_path": "result.tsv"}))
    status = json.loads(await fresh.ainvoke({"action": "status", "output_path": "result.tsv"}))
    assert adapter._library_conversion_jobs[str(output)].done()
    for result in (cancelled, persisted, status):
        assert result["status"] == "cancelled" and result["resumable"], result
        assert result.get("ok") is True and "error_code" not in result, result
    assert running["status"] == "running" and running.get("ok") is True, running
    assert active["active"] and active.get("ok") is True, active


async def test_interrupted_state_is_reported_as_such(tmp_path, file_workspace):
    source = source_table(tmp_path)
    output = tmp_path / "result.tsv"
    library.conversion.convert_library(source, output)
    library.conversion.progress(output, status="verifying")
    _, tool = await conversion_tool(tmp_path, file_workspace)
    result = json.loads(await tool.ainvoke({"action": "status", "output_path": "result.tsv"}))
    assert result["status"] == "interrupted" and result["resumable"] and not result["active"], result
    assert result.get("ok") is True and "error_code" not in result, result


async def test_conversion_and_verification_success_have_ok_true(tmp_path, file_workspace):
    source = source_table(tmp_path)
    _, tool = await conversion_tool(tmp_path, file_workspace)
    for action, resume in (("start", False), ("verify", False), ("start", True)):
        result = json.loads(await tool.ainvoke({"action": action, "resume": resume,
            "source_path": str(source), "output_path": "result.tsv", "wait": True}))
        assert result["status"] == "converted" and result["rows"] == 2, result
        assert result["engine_read_verified"] is False
        assert result.get("ok") is True, result


async def test_not_started_status_has_ok_true(tmp_path, file_workspace):
    _, tool = await conversion_tool(tmp_path, file_workspace)
    result = json.loads(await tool.ainvoke({"action": "status", "output_path": "result.tsv"}))
    assert result["status"] == "not_started" and not result["active"]
    assert result.get("ok") is True, result
