"""审批 ID 要认流程图，审批卡要会校验工作区工具的参数（B6 / B9）。

B6：`compute_approval_id` 只对 thread + 工具名 + 参数取哈希，而 `run_workflow`
的参数是页签 ID 与运行范围——流程图改了，ID 不变。BU 案例里第 4 次审批被拒后
agent 按拒绝理由重排了流程图（MaxQuant 换成 MSFragger→Philosopher→IonQuant），
第 5 次提交的 approval_id 与被拒的那次完全相同（…:dc5ea3e4）；本轮的拒绝记录
一命中就直接回 APPROVAL_REJECTED，用户再也看不到新的审批卡。

B9：审批卡逐步校验参数时走 `draft_manager._get_validator`，它只从
`schemas/tool-params/<tool>.json` 读预生成的 schema。工作区 / 用户工具包是运行
时装载的，没有这个文件，于是审批卡把它标成 `valid=false, schema missing`——
批准后其实跑得好好的。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio
import yaml

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import build_agent_tools
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from tests.service._toolyaml import write_tool_yaml

TID = "t-approval"
CFG = {"configurable": {"thread_id": TID}}

USER_PACK = {
    "schema_version": 1,
    "name": "msgfplus",
    "version": "2024.03.26",
    "default_binary": "java",
    "supported_input_extensions": [".mzML", ".fasta"],
    "expected_output_patterns": ["*.mzid"],
    "params": [
        {"name": "threads", "type": "int", "default": 2, "primary": True,
         "description": "threads"},
        {"name": "instrument", "type": "int", "default": 1,
         "description": "instrument id"},
    ],
    "adapter": {
        "kind": "steps",
        "inputs": {"spectra": {"suffixes": [".mzml"]},
                   "database": {"suffixes": [".fasta"]}},
        "steps": [{"args": ["binary", "const:-s", "input:spectra",
                            "const:-d", "input:database",
                            "flag:-thread=int:threads"]}],
    },
}


class _FakeService:
    async def submit(self, *args: Any, **kwargs: Any):  # pragma: no cover
        raise NotImplementedError

    def list_tools(self) -> list[str]:
        return []

    def locate(self, spec: Any) -> tuple[str, str | None]:
        # Where the program is: always there. The product asks ToolService.locate for
        # availability (service/tool_status.py); a double without it cannot answer.
        return "/bin/true", None


@pytest_asyncio.fixture
async def adapter(tmp_path: Path) -> AgentAdapter:  # type: ignore[misc]
    store = await make_job_store(tmp_path)
    jm = JobManager(
        service=_FakeService(), workspace_root=tmp_path,
        store=store, lineage_store=LineageStore(),
    )
    yield AgentAdapter(jm, _FakeService(), tmp_path)
    await store.close()


async def _edit(adapter: AgentAdapter, ops: list[dict],
                tab_id: str | None = None) -> dict:
    tool = next(t for t in build_agent_tools(adapter) if t.name == "edit_workflow")
    args: dict[str, Any] = {"ops": ops}
    if tab_id is not None:
        args["tab_id"] = tab_id
    return json.loads(await tool.ainvoke(args, CFG))


async def _tab(adapter: AgentAdapter) -> str:
    env = await _edit(adapter, [
        {"op": "add_step", "step_id": "convert", "tool": "msconvert"},
        {"op": "add_step", "step_id": "search", "tool": "msfragger-closed",
         "params": {"database_path": "/plain/target.fasta"}},
        {"op": "connect", "from": "convert", "to": "search"},
    ])
    assert env["ok"] is True, env
    return env["data"]["tab_id"]


async def _completed(adapter: AgentAdapter, tab_id: str, step_id: str,
                     tool: str, outputs: list[str]) -> None:
    """Record a finished run of one step on this tab.

    A scoped run reuses its upstream's products, so a step whose upstream has
    never run cannot resume at all: ``dag_plan.plan_scope`` refuses it, and the
    card is refused with it — before the user is asked about a run that could
    not start. A fixture that asks to run one step of a chain therefore has to
    say the chain got that far.
    """
    from topdown_agent.runtime.models import NodeFact

    store = adapter._jm._store
    root_id = f"root-{step_id}"
    await seed_thread(store, TID)
    await store.ensure_lineage_root(root_id, f"/raw/{step_id}.raw", thread_id=TID)
    await store.insert_node(NodeFact(
        node_id=f"node-{step_id}", root_id=root_id, parent_node_id=None,
        job_group_id=None, tool=tool, status="COMPLETED",
        output_files=list(outputs),
        metadata={"workflow_step_id": step_id, "tab_id": tab_id},
    ))


def _install_user_pack(tmp_path: Path, monkeypatch, data: dict = USER_PACK) -> None:
    """Register a user pack at `$STUDIO_WORKSPACE/.msryzen/state/registry/toolpacks/<name>/`."""
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    d = tmp_path / ".msryzen/state/registry" / "toolpacks" / data["name"]
    d.mkdir(parents=True, exist_ok=True)
    write_tool_yaml(d, yaml.safe_dump(data, sort_keys=False))


# ── B6 ───────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_the_same_graph_keeps_the_same_run_approval_id(adapter) -> None:
    """本轮重复提交同一次运行仍然要被认出来——拒绝记录靠的就是它。"""
    from topdown_agent.agent.approval import build_run_workflow_approval

    tab_id = await _tab(adapter)
    await _completed(adapter, tab_id, "convert", "msconvert", ["/out/x.mzML"])
    args = {"action": "start", "tab_id": tab_id, "scope": "single", "step_id": "search"}
    first, err = await build_run_workflow_approval(adapter, args, TID, "tc-1")
    assert err is None, err
    second, err = await build_run_workflow_approval(adapter, args, TID, "tc-2")
    assert err is None, err
    assert first["approval_id"] == second["approval_id"]


@pytest.mark.asyncio
async def test_editing_the_graph_makes_a_new_run_approval(adapter) -> None:
    from topdown_agent.agent.approval import build_run_workflow_approval

    tab_id = await _tab(adapter)
    await _completed(adapter, tab_id, "convert", "msconvert", ["/out/x.mzML"])
    args = {"action": "start", "tab_id": tab_id, "scope": "single", "step_id": "search"}
    before, _ = await build_run_workflow_approval(adapter, args, TID, "tc-1")

    env = await _edit(adapter, [{"op": "set_params", "step_id": "search",
                                 "params": {"threads": 4}}], tab_id)
    assert env["ok"] is True, env
    after, err = await build_run_workflow_approval(adapter, args, TID, "tc-2")

    assert err is None, err
    assert after["approval_id"] != before["approval_id"], (
        "改完流程图再提交，本轮的拒绝记录会把它当成同一次运行自动拒掉")


@pytest.mark.asyncio
async def test_adding_a_step_makes_a_new_edit_approval(adapter) -> None:
    from topdown_agent.agent.approval import build_edit_workflow_approval

    tab_id = await _tab(adapter)
    args = {"tab_id": tab_id, "ops": [{"op": "remove_step", "step_id": "convert"}]}
    before, err = await build_edit_workflow_approval(adapter, args, TID, "tc-1")
    assert err is None, err
    same, _ = await build_edit_workflow_approval(adapter, args, TID, "tc-2")
    assert same["approval_id"] == before["approval_id"]

    await _edit(adapter, [{"op": "add_step", "step_id": "extra", "tool": "msconvert"}],
                tab_id)
    after, err = await build_edit_workflow_approval(adapter, args, TID, "tc-3")

    assert err is None, err
    assert after["approval_id"] != before["approval_id"]


@pytest.mark.asyncio
async def test_a_cancel_card_keeps_its_plain_id(adapter) -> None:
    """取消不看流程图内容——它停的是一次已经在跑的运行。"""
    from topdown_agent.agent.approval import (
        build_run_workflow_approval,
        compute_approval_id,
    )

    args = {"action": "cancel", "target": "node", "id": "n-1"}
    pending, err = await build_run_workflow_approval(adapter, args, TID, "tc-1")

    assert err is None
    assert pending["approval_id"] == compute_approval_id(TID, "run_workflow", args)


# ── B9 ───────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_user_pack_step_validates_without_a_shipped_schema(
    adapter, tmp_path, monkeypatch,
) -> None:
    from topdown_agent.agent.approval import build_run_workflow_approval

    _install_user_pack(tmp_path, monkeypatch)
    env = await _edit(adapter, [
        {"op": "add_step", "step_id": "search", "tool": "msgfplus",
         "params": {"threads": 2}},
    ])
    assert env["ok"] is True, env
    tab_id = env["data"]["tab_id"]

    pending, err = await build_run_workflow_approval(
        adapter, {"action": "start", "tab_id": tab_id, "scope": "single",
                  "step_id": "search"}, TID, "tc-1")

    assert err is None, err
    step = pending["runner"]["steps"][0]
    assert step["valid"] is True, step["errors"]


@pytest.mark.asyncio
async def test_a_wrong_param_type_is_still_reported(adapter, tmp_path, monkeypatch) -> None:
    """现场生成的 schema 要真的校验，不是一律放行。"""
    from topdown_agent.runtime.draft_manager import (
        ParamValidationError,
        _validate_params,
    )
    from topdown_agent.service import registry

    _install_user_pack(tmp_path, monkeypatch)
    spec = registry.view(None).tools["msgfplus"]

    _validate_params("msgfplus", {"threads": 2}, spec=spec)
    with pytest.raises(ParamValidationError) as caught:
        _validate_params("msgfplus", {"threads": "many"}, spec=spec)
    assert caught.value.field_errors[0]["field"] == "threads"


@pytest.mark.asyncio
async def test_an_unknown_tool_still_says_so(adapter) -> None:
    from topdown_agent.runtime.draft_manager import (
        ParamValidationError,
        _validate_params,
    )

    with pytest.raises(ParamValidationError, match="no schema"):
        _validate_params("not-a-tool", {})


# ── P6：换了输入或参数要重新审批 ─────────────────────────────────────────────
# 同一张图第二次、第三次提交（换成 19 个输入、改完参数）都没再弹卡：批准一次
# 记下的是 `op:run_workflow.start`，本线程之后的每一次运行都被它放行。


def _decide_run(args: dict, approved: list[str], fp: str):
    from topdown_agent.agent.permissions import PermissionFacts, decide
    state = {"approval_mode": "interactive",
             "approved_categories": approved, "elevated_paths": []}
    return decide("run_workflow", args, state, workspace_root=None,
                  facts=PermissionFacts(operation_key=fp))


@pytest.mark.asyncio
async def test_swapping_the_tabs_input_file_needs_a_new_approval(adapter) -> None:
    """工作台上换了输入文件、agent 不带 datasets 再跑：跑的是新文件，要重新问。"""
    from topdown_agent.agent.approval import (
        approval_graph_key,
        build_run_workflow_approval,
    )

    tab_id = await _tab(adapter)
    await adapter.set_tab_raw_paths(thread_id=TID, panel="bottom-up", tab_id=tab_id,
                                    raw_paths=["/data/a.mzML"])
    args = {"action": "start", "tab_id": tab_id}
    fp1 = await approval_graph_key(adapter, TID, "run_workflow", args)
    card1, err = await build_run_workflow_approval(adapter, args, TID, "tc-1")
    assert err is None, err

    granted = _decide_run(args, [], fp1)
    assert granted.behavior == "ask"
    approved = [granted.category]
    assert _decide_run(args, approved, fp1).behavior == "allow", "同一次运行不该再问"

    await adapter.set_tab_raw_paths(thread_id=TID, panel="bottom-up", tab_id=tab_id,
                                    raw_paths=["/data/b.mzML"])
    fp2 = await approval_graph_key(adapter, TID, "run_workflow", args)
    card2, err = await build_run_workflow_approval(adapter, args, TID, "tc-2")
    assert err is None, err

    assert fp2 != fp1
    assert card2["approval_id"] != card1["approval_id"]
    assert _decide_run(args, approved, fp2).behavior == "ask"


@pytest.mark.asyncio
async def test_swapping_the_tabs_database_needs_a_new_approval(adapter) -> None:
    """库也是这次运行的输入。它不在 raw_paths 里，指纹于是认不出换库——
    上一个库拿到的批准会把新库的那次运行直接放行。"""
    from topdown_agent.agent.approval import run_fingerprint

    tab_id = await _tab(adapter)
    await adapter.set_tab_raw_paths(thread_id=TID, panel="bottom-up", tab_id=tab_id,
                                    raw_paths=["/data/a.mzML"],
                                    fasta_path="/db/one.fasta")
    args = {"action": "start", "tab_id": tab_id}
    before = await run_fingerprint(adapter, TID, args)

    # 只换库，谱图不动（raw_paths 不传＝保持原样）
    await adapter.set_tab_raw_paths(thread_id=TID, panel="bottom-up", tab_id=tab_id,
                                    fasta_path="/db/two.fasta")

    assert await run_fingerprint(adapter, TID, args) != before


@pytest.mark.asyncio
async def test_same_graph_other_inputs_needs_reapproval(adapter) -> None:
    """P6: the same graph on other inputs or with other settings is another operation.

    The identity is built from the run's inputs and plan only; nothing about which files
    the thread has been granted is part of it any more (reading needs no grant, L9 §3.2).
    """
    from topdown_agent.agent.approval import run_fingerprint

    tab_id = await _tab(adapter)
    base = {"action": "start", "tab_id": tab_id,
            "datasets": [f"/data/r{i}.mzML" for i in range(22)] + ["/db/h.fasta"]}
    fp = await run_fingerprint(adapter, TID, base)
    assert fp == await run_fingerprint(adapter, TID, dict(base)), "同样的运行指纹要稳定"

    fewer = {**base, "datasets": base["datasets"][:19] + ["/db/h.fasta"]}
    assert await run_fingerprint(adapter, TID, fewer) != fp
    other_fasta = {**base, "datasets": base["datasets"][:-1] + ["/db/other.fasta"]}
    assert await run_fingerprint(adapter, TID, other_fasta) != fp

    env = await _edit(adapter, [{"op": "set_params", "step_id": "search",
                                 "params": {"threads": 32}}], tab_id)
    assert env["ok"] is True, env
    assert await run_fingerprint(adapter, TID, base) != fp
