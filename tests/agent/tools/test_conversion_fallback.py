"""DEC-337 conversion reports and workflow guidance."""
import json
from types import SimpleNamespace

from tests.service.test_transition_streaming import source_table
from topdown_agent.agent.tools import bash_ops, library
from topdown_agent.service.input_formats import input_compatibility
from topdown_agent.service.specs import TOOL_SPECS


async def test_registered_conversion_never_launches_an_engine(tmp_path, monkeypatch, file_workspace):
    source = source_table(tmp_path)
    calls = []
    async def unexpected(*args, **kwargs):
        calls.append((args, kwargs))
        return "[Command succeeded with exit code 0]"
    monkeypatch.setattr(bash_ops, "run_sandboxed", unexpected)
    tool_adapter = SimpleNamespace(_workspace_root=tmp_path)
    config = await file_workspace(tool_adapter)
    tool = library.build_library_tools(tool_adapter)[0].with_config(config)
    result = json.loads(await tool.ainvoke({"source_path": str(source), "output_path": "converted.tsv", "wait": True}))
    assert result["status"] == "converted", result
    assert result["engine_read_verified"] is False
    assert not calls
    assert "run_workflow" in result["next_action"] and "library_path" in result["next_action"]
    assert "engine_read_verified" in result["reason"] or "workflow" in result["reason"]
    receipt = json.loads((tmp_path / "converted.tsv.source.json").read_text())
    assert receipt["engine_read_verified"] is False
    assert result["next_action"] == receipt["engine_read_next_action"].replace(
        repr(str(tmp_path / "converted.tsv")), repr("converted.tsv"))
    assert repr("converted.tsv") in result["next_action"]
    assert result["output_path"] == "converted.tsv"
    status = json.loads(await tool.ainvoke({"action": "status", "output_path": "converted.tsv"}))
    assert status["next_action"] == result["next_action"]
    verified = json.loads(await tool.ainvoke({"action": "verify", "source_path": str(source), "output_path": "converted.tsv", "wait": True}))
    assert verified["status"] == "converted" and verified["engine_read_verified"] is False
    assert not calls


def test_conversion_description_and_discovery_require_workflow(tmp_path):
    tool = library.build_library_tools(SimpleNamespace(_workspace_root=tmp_path))[0]
    assert "minimal" not in tool.description.lower()
    assert "run_workflow" in tool.description
    guidance = input_compatibility(TOOL_SPECS["diann"])["library"]["conversion_validation"]
    assert "minimal" not in guidance.lower()
    assert "engine_read_verified=false" in guidance and "run_workflow" in guidance
