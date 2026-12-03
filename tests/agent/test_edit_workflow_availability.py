"""P0-7 A8 and A13: edit_workflow and tools that cannot run here; what preflight says about injection."""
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
from topdown_agent.service import tool_settings

TID = "t-avail"
CFG = {"configurable": {"thread_id": TID}}


class _Service:
    """Every program is there unless a test says `gone`."""

    def __init__(self) -> None:
        self.gone: set[str] = set()

    async def submit(self, *a: Any, **k: Any):  # pragma: no cover
        raise NotImplementedError

    def list_tools(self) -> list[str]:
        return []

    def locate(self, spec: Any) -> tuple[str, str | None]:
        return (f"/nonexistent/{spec.name}" if spec.name in self.gone else "/bin/true"), None


@pytest_asyncio.fixture
async def adapter(tmp_path: Path, monkeypatch) -> AgentAdapter:  # type: ignore[misc]
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    store = await make_job_store(tmp_path)
    await seed_thread(store, TID, tmp_path)
    svc = _Service()
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store, lineage_store=LineageStore())
    yield AgentAdapter(jm, svc, tmp_path)
    await store.close()


async def _edit(adapter: AgentAdapter, ops: list[dict]) -> dict:
    tool = next(t for t in build_agent_tools(adapter) if t.name == "edit_workflow")
    return json.loads(await tool.ainvoke({"ops": ops}, CFG))


async def test_adding_a_switched_off_tool_is_allowed_and_says_why_it_cannot_run(
        adapter: AgentAdapter) -> None:
    """A8: used to be 'unknown tool'."""
    tool_settings.set_enabled("msbooster", False)
    env = await _edit(adapter, [{"op": "add_step", "step_id": "b", "tool": "msbooster"}])
    assert env["ok"] is True, env
    applied = env["data"]["applied"][0]
    assert applied["unavailable"]["state"] == "disabled"
    assert "已在设置中停用" in applied["unavailable"]["reason"]
    pre = env["data"]["preflight"]
    warn = [w for w in pre["warnings"] if w["code"] == "TOOL_UNAVAILABLE"]
    assert warn and warn[0]["field"] == "steps.b.tool", pre
    assert not [e for e in pre["errors"] if e["code"] == "TOOL_UNAVAILABLE"]   # a draft, not a run


async def test_adding_a_missing_tool_is_allowed_with_a_warning(adapter: AgentAdapter) -> None:
    adapter._svc.gone.add("sage")
    env = await _edit(adapter, [{"op": "add_step", "step_id": "s", "tool": "sage"}])
    assert env["ok"] is True, env
    assert env["data"]["applied"][0]["unavailable"]["state"] == "missing"
    assert "/nonexistent/sage" in env["data"]["applied"][0]["unavailable"]["reason"]
    assert any(w["code"] == "TOOL_UNAVAILABLE" for w in env["data"]["preflight"]["warnings"])


async def test_a_tool_that_can_run_carries_no_flag(adapter: AgentAdapter) -> None:
    env = await _edit(adapter, [{"op": "add_step", "step_id": "c", "tool": "msconvert"}])
    assert "unavailable" not in env["data"]["applied"][0]
    assert not [w for w in env["data"]["preflight"]["warnings"] if w["code"] == "TOOL_UNAVAILABLE"]


async def test_a_tool_nobody_knows_is_still_unknown(adapter: AgentAdapter) -> None:
    env = await _edit(adapter, [{"op": "add_step", "step_id": "x", "tool": "no-such-tool"}])
    assert env["ok"] is False
    assert "unknown tool" in json.dumps(env)


async def test_submitting_a_graph_with_such_a_step_is_refused(adapter: AgentAdapter, tmp_path: Path) -> None:
    """The same rule is an error when the run is real."""
    adapter._svc.gone.add("sage")
    raw, fasta = tmp_path / "a.mzML", tmp_path / "db.fasta"
    raw.write_text("<mzML></mzML>")
    fasta.write_text(">p\nMSEQ\n")
    report = await adapter.preview_dag_execution(
        [{"step_id": "s", "tool": "sage", "params": {}}], [], thread_id=TID, submitting=True,
        raw_paths=[str(raw)], fasta_path=str(fasta))
    assert report["valid"] is False
    assert report["errors"][0]["code"] == "TOOL_UNAVAILABLE"


# ── A13: "injected at run time", not "overrides" ─────────────────────────────

async def test_the_preflight_calls_a_placeholder_injection_not_a_replacement(
        adapter: AgentAdapter) -> None:
    env = await _edit(adapter, [
        {"op": "add_step", "step_id": "convert", "tool": "msconvert"},
        {"op": "add_step", "step_id": "search", "tool": "msfragger-closed",
         "params": {"database_path": "/data/user-chosen.fasta"}},
        {"op": "bind_input", "step_id": "search", "role": "database", "source": "workflow.fasta"},
        {"op": "connect", "from": "convert", "to": "search"},
    ])
    assert env["ok"] is True, env
    pre = env["data"]["preflight"]
    over = next(o for o in pre["overrides"] if o["param"] == "database_path")
    # A simulated name read as a real library made a model refuse a correct run (Z9).
    assert "/workflow/" not in json.dumps(over)
    assert over["effective"] == "<injected at run time>"
    assert "injected" in over["reason"] and "run time" in over["reason"]
    assert "overrid" not in over["reason"].lower()
    assert "overrid" not in env["message"].lower()
    assert "runtime-injected param" in env["message"]
