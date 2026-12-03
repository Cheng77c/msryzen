"""The protein-annotation finding of a conversion reaches the model through the registered tool."""
import json
from types import SimpleNamespace

from tests.service.test_transition_streaming import source_table
from topdown_agent.agent.tools import build_agent_tools
from topdown_agent.service.models import ToolBinaryConfig, ToolServiceConfig
from topdown_agent.service.service import ToolService

NOTE = "库中无蛋白注释，蛋白层结果将为空"


async def tool_for(tmp_path, monkeypatch, file_workspace):
    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "sandbox")
    service = ToolService(ToolServiceConfig(binaries={"diann": ToolBinaryConfig(
        binary="/opt/fragpipe-tools/diann/diann-1.8.1.8")}), verify_binaries=False)
    instance = SimpleNamespace(_workspace_root=tmp_path, _svc=service)
    config = await file_workspace(instance)
    return next(t for t in build_agent_tools(instance) if t.name == "convert_library").with_config(config)


async def test_gene_only_library_reports_missing_protein_annotation(tmp_path, monkeypatch, file_workspace):
    source = source_table(tmp_path, changes={"Genes": ["G1", "G2"]})
    tool = await tool_for(tmp_path, monkeypatch, file_workspace)
    args = {"source_path": str(source), "output_path": "converted.tsv"}
    result = json.loads(await tool.ainvoke({**args, "wait": True}))
    assert result["status"] == "converted" and result["protein_annotation"]["present"] is False
    assert NOTE in result["reason"]
    status = json.loads(await tool.ainvoke({"action": "status", "output_path": "converted.tsv"}))
    assert status["status"] == "converted" and NOTE in status["reason"], status


async def test_library_with_protein_ids_reports_present(tmp_path, monkeypatch, file_workspace):
    source = source_table(tmp_path, changes={"Protein.Ids": ["P1", "P2"]})
    tool = await tool_for(tmp_path, monkeypatch, file_workspace)
    result = json.loads(await tool.ainvoke({"source_path": str(source), "output_path": "converted.tsv", "wait": True}))
    assert result["protein_annotation"]["present"] is True and NOTE not in result["reason"]
