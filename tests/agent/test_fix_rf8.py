"""FIX-RF8: read_file never turns into a new handle; handle wording; wake counts."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from topdown_agent.agent import run_wake
from topdown_agent.agent import tool_result_storage as trs
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.compaction_config import TOOL_RESULT_SPILL_CHARS
from topdown_agent.agent.tools import build_agent_tools


async def _read_tool(ws: Path, file_workspace):
    ws.mkdir(parents=True, exist_ok=True)
    adapter = AgentAdapter(job_manager=Mock(), tool_service=Mock(), workspace_root=ws, resolver=None)
    config = await file_workspace(adapter)
    return next(t for t in build_agent_tools(adapter) if t.name == "read_file").with_config(config)


async def test_a_41kb_dump_read_back_is_content_not_a_new_handle(tmp_path: Path, file_workspace) -> None:
    ws = tmp_path / "ws"
    read = await _read_tool(ws, file_workspace)
    (ws / "dump.tsv").write_text(
        "\n".join(f"run{i}\tsample_{i}\t{i * 37}\t" + "x" * 80 for i in range(400)), encoding="utf-8")
    assert (ws / "dump.tsv").stat().st_size > 40_000
    out = await read.ainvoke({"file_path": "dump.tsv"})
    kept = trs.spill_tool_result(out, tool_name="read_file", tool_call_id="c1",
                                 workspace_root=tmp_path / "res", thread_id="t")
    assert not trs.is_handle(kept), "read_file result became a new handle"
    assert "已截断" in kept and "offset" in kept
    assert len(kept) <= TOOL_RESULT_SPILL_CHARS


async def test_small_read_has_no_truncation_note(tmp_path: Path, file_workspace) -> None:
    ws = tmp_path / "ws"
    read = await _read_tool(ws, file_workspace)
    (ws / "a.txt").write_text("a\nb\n", encoding="utf-8")
    assert "已截断" not in await read.ainvoke({"file_path": "a.txt"})


def test_handle_and_stub_wording_steer_to_summary_and_queries(tmp_path: Path) -> None:
    h = trs._build_handle("bash", "c1", 50_000, "preview", path=".msryzen/state/threads/t/tool-results/c1.txt")
    assert "可分页" not in h
    assert "摘要" in h and "按条件查询" in h
    from topdown_agent.agent import compaction
    src = Path(compaction.__file__).read_text(encoding="utf-8")
    assert "可分页" not in src


def _node(tool: str, facts: dict | None) -> SimpleNamespace:
    md = {"execution": {"facts": facts}} if facts is not None else {}
    return SimpleNamespace(node_id=f"n-{tool}", tool=tool, status="COMPLETED", error_message=None,
                           output_files=[], log_tail=None, metadata=md, output_dir=None)


class _Store:
    def __init__(self, nodes) -> None:
        self.nodes = nodes

    async def list_nodes_by_job_group(self, job_group_id):
        return self.nodes


async def _env(nodes) -> dict:
    ob = {"job_id": "g", "data": {"output_dir": "/nonexistent"}, "submitted": "S"}
    return await run_wake._envelope_from_store(lambda: _Store(nodes), ob)


async def test_wake_receipt_carries_step_counts() -> None:
    env = await _env([_node("toppic", {"psm": {"count": 1234, "additive": ["count"]}}),
                      _node("topfd", {"spectra": {"rows": 5678}, "facts_status": "ok"})])
    blob = json.dumps(env, ensure_ascii=False)
    assert env["data"]["counts"] == {"toppic": {"psm": 1234}, "topfd": {"spectra": 5678}}
    assert "psm=1234" in env["message"] and "spectra=5678" in env["message"]
    assert "facts_status" not in blob.split('"counts"')[1][:200]


async def test_wake_receipt_has_no_counts_without_facts() -> None:
    env = await _env([_node("toppic", None)])
    assert "counts" not in env["data"] and "psm" not in env["message"]
