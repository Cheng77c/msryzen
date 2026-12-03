"""Waiting replies report receipt facts without endorsing the model's answer."""

import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from tests.agent.test_continuation_review_a2 import setup_graph  # noqa: F401
from tests.helpers.state import make_job_store
from topdown_agent.agent import continuation


def _receipt(name, call_id, **envelope):
    return ToolMessage(name=name, tool_call_id=call_id, content=json.dumps(envelope, ensure_ascii=False))


def _three_samples():
    raw = [f"/workspace/samples/{name}.raw" for name in ("alpha", "beta", "gamma")]
    calls = [
        {"name": "update_plan", "id": "plan", "args": {"items": []}},
        {"name": "edit_workflow", "id": "edit", "args": {"ops": []}},
        {"name": "run_workflow", "id": "convert", "args": {"action": "start", "datasets": raw}},
        *[{"name": "start_autosearch", "id": f"search-{i}",
           "args": {"mzml_path": f"/workspace/converted/{name}.mzML", "fasta_path": "/db/ref.fasta"}}
          for i, name in enumerate(("alpha", "beta", "gamma"))],
    ]
    receipts = [
        _receipt("update_plan", "plan", ok=True, kind="plan", message="已记下：复用 msconvert", data={"plan": []}),
        _receipt("edit_workflow", "edit", ok=True, kind="workflow_edit",
                 message="1 step / 0 edges; preflight passed. Ready to run: if the user asked for results",
                 data={"step_count": 1, "edge_count": 0}),
        _receipt("run_workflow", "convert", ok=True, kind="submission", status="PENDING",
                 message="Submitted (scope all, 1 step): convert_raws; inputs: alpha.raw, beta.raw, gamma.raw. "
                         "Several sample files but no sample l",
                 data={"steps": ["convert_raws"]}),
        *[_receipt("start_autosearch", f"search-{i}", ok=True, kind="autosearch_started",
                   message="AutoSearch 已启动（run_id=internal, pid=1234）。使用 inspect_autosearch(view='status') "
                           "查询进度；agent 会话结束后 AutoSearch 仍会继续。结束后会回到本对话报告结果。",
                   data={"run_id": f"search-run-{i}", "pid": 1234 + i, "end_notice_registered": True})
          for i in range(3)],
    ]
    return [HumanMessage(id="request", content="转换 alpha.raw、beta.raw、gamma.raw 并对三个样本运行 AutoSearch。"),
            AIMessage(content="", tool_calls=calls), *receipts]


@pytest.mark.parametrize("lang", ["zh", "en"])
def test_p1_2_toolpack_and_autosearch_run_id_sample_resolution(lang):
    missing_label = "target not provided" if lang == "en" else "未提供对象"
    pending_tp = {"tc_id": "missing", "approval_id": "ap1", "action": "register_toolpack",
                  "tool_names": ["register_toolpack"],
                  "toolpack": {"name": "my_ms_tool", "path": "tools/my_ms_tool"}}
    detail_tp = continuation.waiting_approval_detail(pending_tp, [HumanMessage(id="req", content="Register.")], lang)
    assert missing_label not in detail_tp.lower() and "my_ms_tool" in detail_tp
    if lang == "zh":
        assert "register toolpack" not in detail_tp.lower()

    hist = [
        HumanMessage(id="req", content="Search and resume."),
        AIMessage(content="", tool_calls=[
            {"name": "start_autosearch", "id": "s1", "args": {"mzml_path": "/data/sampleA.mzML"}},
            {"name": "control_autosearch", "id": "c1", "args": {"run_id": "run-xyz-1", "action": "resume"}},
        ]),
        _receipt("start_autosearch", "s1", ok=True, kind="autosearch_started", data={"run_id": "run-xyz-1"}),
    ]
    pending_ctrl = {"tc_id": "c1", "approval_id": "ap2", "action": "permission",
                    "tool_names": ["control_autosearch"], "permission": {"tool": "control_autosearch"},
                    "params": {"run_id": "run-xyz-1", "action": "resume"}}
    detail_ctrl = continuation.waiting_approval_detail(pending_ctrl, hist, lang)
    assert "sampleA.mzML" in detail_ctrl and "run-xyz-1" not in detail_ctrl


def _rw_p14_submit(store, tmp_path, gate):
    import asyncio

    async def _fake_submit(**kwargs):
        from tests.helpers.state import seed_thread
        await seed_thread(store, kwargs["thread_id"], tmp_path)
        await store.create_run(
            run_id="r-p14", thread_id=kwargs["thread_id"],
            panel=kwargs.get("panel") or "bottom-up",
            tab_id=kwargs.get("tab_id"), job_group_id="grp-p14", plan={},
        )
        await store.transition_run(run_id="r-p14", to="RUNNING")
        async def _slow():
            await gate.wait()
            return None
        return ({"job_group_id": "grp-p14", "node_id": "nd-p14", "root_id": "rt-p14",
                 "output_dir": str(tmp_path / "runs")}, asyncio.create_task(_slow()))
    return _fake_submit


async def test_p1_4_convert_library_and_run_workflow_emit_end_notice_registered(tmp_path, monkeypatch, file_workspace):
    import asyncio
    import sys
    from types import SimpleNamespace
    from tests.service.test_transition_streaming import source_table
    from topdown_agent.agent import run_wake
    from topdown_agent.agent.adapter import AgentAdapter
    from topdown_agent.agent.tools import build_agent_tools, library
    from topdown_agent.agent.tools import run_workflow as run_workflow_tool
    from topdown_agent.runtime.job_manager import JobManager
    from topdown_agent.runtime.lineage import LineageStore

    src = source_table(tmp_path)
    gate = tmp_path / "conv.gate"
    real_spawn = library.proc.spawn
    spawned = []

    async def fake_spawn(kind, argv, **kw):
        proc = await real_spawn(
            kind,
            [sys.executable, "-c", f"import os, time\nwhile not os.path.exists({str(gate)!r}): time.sleep(0.02)\n"],
            **kw,
        )
        spawned.append(proc)
        return proc

    monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "0.02")
    monkeypatch.setattr(library.proc, "spawn", fake_spawn)
    monkeypatch.setattr(run_wake, "available", lambda: False)
    adapter_conv = SimpleNamespace(_workspace_root=tmp_path)
    await file_workspace(adapter_conv, "t-p14")
    conv_tool = next(t for t in build_agent_tools(adapter_conv) if t.name == "convert_library")
    try:
        conv_out = json.loads(await conv_tool.ainvoke(
            {"source_path": str(src), "output_path": "out/lib.tsv"},
            {"configurable": {"thread_id": "t-p14", "ui_lang": "en"}},
        ))
        assert conv_out["status"] == "background", conv_out
        assert conv_out["wake"] is False
    finally:
        gate.write_text("stop")
        for proc in spawned:
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except Exception:
                proc.kill()
        await conv_tool.ainvoke(
            {"action": "cancel", "output_path": "out/lib.tsv"},
            {"configurable": {"thread_id": "t-p14", "ui_lang": "en"}},
        )

    class _FakeSvc:
        def list_tools(self):
            return []

        def locate(self, spec):
            return "/bin/true", None

    store = await make_job_store(tmp_path)
    try:
        jm = JobManager(service=_FakeSvc(), workspace_root=tmp_path, store=store, lineage_store=LineageStore())
        adapter = AgentAdapter(jm, _FakeSvc(), tmp_path)
        tools = {t.name: t for t in build_agent_tools(adapter)}
        from tests.helpers.state import seed_thread

        await seed_thread(store, "t-rw-p14", tmp_path)
        cfg = {"configurable": {"thread_id": "t-rw-p14"}}
        edit_env = json.loads(await tools["edit_workflow"].ainvoke(
            {"ops": [{"op": "add_step", "step_id": "convert", "tool": "msconvert"}]}, cfg))
        tab_id = edit_env["data"]["tab_id"]
        gate = asyncio.Event()
        monkeypatch.setattr(adapter, "submit_dag_oneshot", _rw_p14_submit(store, tmp_path, gate))
        monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "0.05")
        monkeypatch.setattr(run_workflow_tool.run_wake, "available", lambda: False)
        rw_env = json.loads(await tools["run_workflow"].ainvoke(
            {"action": "start", "tab_id": tab_id, "scope": "all"}, cfg))
        gate.set()
        await asyncio.sleep(0)
        assert rw_env["status"] == "background"
        assert rw_env["wake"] is False
    finally:
        await store.close()


