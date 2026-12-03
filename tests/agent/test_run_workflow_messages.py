"""run_workflow's user-visible messages are English (B23 / P7).

The submission message and the job_ref display name are shown in the chat, and
JOB_NOT_CANCELLABLE surfaced verbatim in an English session.
"""
from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import build_agent_tools
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore

CFG = {"configurable": {"thread_id": "t-msg"}}
CJK = re.compile(r"[　-〿一-鿿＀-￯]")


class _FakeService:
    def list_tools(self) -> list[str]:
        return []

    def locate(self, spec: Any) -> tuple[str, str | None]:
        # Where the program is: always there. The product asks ToolService.locate for
        # availability (service/tool_status.py); a double without it cannot answer.
        return "/bin/true", None


@pytest_asyncio.fixture
async def adapter(tmp_path: Path) -> AgentAdapter:  # type: ignore[misc]
    store = await make_job_store(tmp_path)
    jm = JobManager(service=_FakeService(), workspace_root=tmp_path,
                    store=store, lineage_store=LineageStore())
    yield AgentAdapter(jm, _FakeService(), tmp_path)
    await store.close()


def _tool(adapter: AgentAdapter, name: str):
    return next(t for t in build_agent_tools(adapter) if t.name == name)


async def _call(adapter: AgentAdapter, name: str, **args: Any) -> dict:
    return json.loads(await _tool(adapter, name).ainvoke(args, CFG))


@pytest.mark.asyncio
async def test_submission_message_and_display_name_are_english(
    adapter: AgentAdapter, monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = await _call(adapter, "edit_workflow", ops=[
        {"op": "add_step", "step_id": "convert", "tool": "msconvert"},
        {"op": "add_step", "step_id": "deconv", "tool": "topfd"},
        {"op": "connect", "from": "convert", "to": "deconv"},
    ])
    assert env["ok"] is True, env

    async def _submit(**kwargs: Any):
        return ({"job_group_id": "grp-1", "node_id": "nd-1", "root_id": "rt-1"},
                asyncio.create_task(asyncio.sleep(0)))

    monkeypatch.setattr(adapter, "submit_dag_oneshot", _submit)
    datasets = [f"/data/run{i}.raw" for i in range(5)] + ["/data/db.fasta"]
    env = await _call(adapter, "run_workflow", action="start", tab_id=env["data"]["tab_id"],
                      datasets=datasets)

    assert env["ok"] is True, env
    display = env["job_ref"]["input_display_name"]
    assert display == "run0.raw, run1.raw, run2.raw (+2 more)"
    assert env["message"].startswith("Submitted (scope all, 2 steps): convert, deconv;")
    assert not CJK.search(env["message"] + display), env["message"]


@pytest.mark.asyncio
async def test_cancel_messages_are_english(
    adapter: AgentAdapter, monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _refuse(_id: str) -> bool:
        return False

    monkeypatch.setattr(adapter, "cancel", _refuse)
    env = await _call(adapter, "run_workflow", action="cancel", target="job_group", id="grp-9")
    assert env["ok"] is False
    text = json.dumps(env, ensure_ascii=False)
    assert "JOB_NOT_CANCELLABLE" in text
    assert "grp-9 cannot be cancelled" in text
    assert not CJK.search(text), text

    async def _accept(_id: str) -> bool:
        return True

    monkeypatch.setattr(adapter, "cancel", _accept)
    env = await _call(adapter, "run_workflow", action="cancel", target="node", id="nd-9")
    assert env["ok"] is True
    assert env["message"].startswith("Cancel requested for nd-9")
    assert not CJK.search(env["message"])
