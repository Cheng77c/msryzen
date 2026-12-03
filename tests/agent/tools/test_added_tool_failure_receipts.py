"""New tool paths expose failures without dropping their existing diagnostics."""
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tests.ptm_fixtures import DICTIONARY
from topdown_agent.agent.tools import bash_ops, file_ops, knowledge, toolpack
from topdown_agent.agent.tools._shared import tool_error
from topdown_agent.runtime import ptm_loader


def failed_receipt(text):
    try:
        value = json.loads(text)
    except ValueError:
        pytest.fail(f"Failure receipt lacks explicit ok=false: {text}")
    assert value.get("ok") is False, value
    return value


@pytest.mark.parametrize("pattern", ["../*.txt", "/absolute/*.txt"])
async def test_search_invalid_pattern_has_ok_false(tmp_path, pattern, file_workspace):
    tool_adapter = SimpleNamespace(_workspace_root=tmp_path)
    config = await file_workspace(tool_adapter)
    tool = next(t for t in file_ops.build_file_tools(tool_adapter)
                if t.name == "file_search").with_config(config)
    result = failed_receipt(await tool.ainvoke({"pattern": pattern}))
    assert result["error_code"] == "INVALID_ARGUMENT" and result["field"] == "pattern", result
    assert "relative glob" in result["message"] and result["next_step"], result


@pytest.mark.parametrize("reason", ["timeout", "unreadable", "cancelled"])
async def test_search_failure_preserves_partial_results(tmp_path, monkeypatch, reason, file_workspace):
    monkeypatch.setattr(file_ops.bounded_walk, "search", AsyncMock(return_value={
        "matches": [str(tmp_path / "found.txt")], "stop_reason": reason,
        "visited": 1, "worker_exited": True,
    }))
    tool_adapter = SimpleNamespace(_workspace_root=tmp_path)
    config = await file_workspace(tool_adapter)
    tool = next(t for t in file_ops.build_file_tools(tool_adapter)
                if t.name == "file_search").with_config(config)
    result = failed_receipt(await tool.ainvoke({"pattern": "*.txt"}))
    assert result["error_code"] == "SEARCH_INCOMPLETE" and f"stop_reason={reason}" in result["message"], result
    assert result["data"]["matches"] == ["found.txt"] and result["data"]["stop_reason"] == reason, result


async def test_search_worker_error_has_ok_false(tmp_path, monkeypatch, file_workspace):
    monkeypatch.setattr(file_ops.bounded_walk, "search", AsyncMock(side_effect=OSError("scan unavailable")))
    tool_adapter = SimpleNamespace(_workspace_root=tmp_path)
    config = await file_workspace(tool_adapter)
    tool = next(t for t in file_ops.build_file_tools(tool_adapter)
                if t.name == "file_search").with_config(config)
    result = failed_receipt(await tool.ainvoke({"pattern": "*.txt"}))
    # A worker's raw exception text stays in the log; the receipt names the tool and what to do.
    assert result["error_code"] == "INTERNAL_ERROR" and "file_search" in result["message"], result
    assert "scan unavailable" not in result["message"] + result["next_step"], result


@pytest.mark.parametrize("output", [
    "missing neutral-component\n[Command failed with exit code 1]\nDependency preparation: missing components: neutral-component",
    "[Command failed with exit code 2]",
])
async def test_local_package_failure_has_ok_false(tmp_path, monkeypatch, output):
    monkeypatch.setattr(bash_ops, "run_sandboxed", AsyncMock(return_value=output))
    tool = bash_ops.build_bash_tools(SimpleNamespace(_workspace_root=tmp_path))[0]
    result = failed_receipt(await tool.ainvoke({
        "commands": "pip install --no-index ./neutral.whl --target ./installed"}))
    assert result["error_code"] == "LOCAL_PACKAGE_FAILED" and result["next_step"], result
    assert output in result["data"]["output"]


@pytest.mark.parametrize("receipt", [
    tool_error("SANDBOX_REQUIRED", "Offline local package operations need network isolation.", "Use the sandbox."),
    tool_error("TIMEOUT", "The command timed out after 120s and was stopped.", "Retry.", retryable=True),
])
async def test_an_executor_failure_of_a_local_package_command_passes_through(tmp_path, monkeypatch, receipt):
    monkeypatch.setattr(bash_ops, "run_sandboxed", AsyncMock(return_value=receipt))
    tool = bash_ops.build_bash_tools(SimpleNamespace(_workspace_root=tmp_path))[0]
    result = failed_receipt(await tool.ainvoke({
        "commands": "pip install --no-index ./neutral.whl --target ./installed"}))
    assert result == json.loads(receipt)


async def test_ptm_materialization_failure_already_has_ok_false(tmp_path, monkeypatch, file_workspace):
    monkeypatch.setattr(ptm_loader, "load_dictionary", lambda: DICTIONARY)
    target = tmp_path / "mods.txt"
    target.write_text("existing different content")
    tool_adapter = SimpleNamespace(_workspace_root=tmp_path)
    config = await file_workspace(tool_adapter)
    tool = next(t for t in knowledge.build_knowledge_tools(tool_adapter)
                if t.name == "ptm_lookup").with_config(config)
    result = failed_receipt(await tool.ainvoke({"op": "protocol", "scenario": "neutral", "output_path": "mods.txt"}))
    assert result["error_code"] == "PTM_MATERIALIZATION_FAILED"
    assert target.read_text() == "existing different content"


async def test_toolpack_registration_failure_already_has_ok_false(tmp_path):
    tool = toolpack.build_toolpack_tools(SimpleNamespace(_workspace_root=tmp_path))[0]
    result = failed_receipt(await tool.ainvoke({"path": "absent-draft"}))
    assert result["error_code"]
