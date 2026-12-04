"""Red-green tests for agent context optimization (Active Workflow, noise removal, prompt cleanup)."""
from __future__ import annotations

import re
from collections.abc import AsyncIterator
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import pytest_asyncio
from langchain_core.messages import HumanMessage

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.agent import capabilities, prompts, reason_steps, turn_block
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.canvas_summary import render_canvas_summary
from topdown_agent.runtime.models import NodeFact
from topdown_agent.runtime.store import JobStore
from topdown_agent.runtime.user_ops_log import UserOpsLog

_SHA256_RE = re.compile(r"\b[0-9a-f]{64}\b")


@pytest_asyncio.fixture
async def store(tmp_path: Path) -> AsyncIterator[JobStore]:
    s = await make_job_store(tmp_path)
    yield s
    await s.close()


@pytest.fixture
def adapter(tmp_path: Path, store: JobStore) -> AgentAdapter:
    jm = MagicMock()
    jm._store = store
    return AgentAdapter(jm, MagicMock(), tmp_path / "ws")


def _make_seg_ctx(thread_id: str, messages: list[HumanMessage]) -> reason_steps.SegCtx:
    return reason_steps.SegCtx(
        thread_id=thread_id,
        approval_mode="auto",
        messages=messages,
        window_hint=None,
        is_new_user_turn=True,
        clear_denied={},
        goal=None,
        ordinary=False,
        lang="en",
        context_all={},
        session_id="sess-1",
        pending_approval=None,
        plan=None,
    )


async def _seed_tab_with_runs(
    store: JobStore,
    *,
    thread_id: str,
    panel: str,
    tab_id: str,
    steps: list[dict],
    edges: list[dict],
    nodes: list[NodeFact],
) -> None:
    await seed_thread(store, thread_id)
    await store.save_graph_doc(
        thread_id,
        {
            "schema_version": 3,
            "active_tab_id": tab_id,
            "panel_active": {panel: tab_id},
            "tabs": [
                {
                    "tab_id": tab_id,
                    "panel": panel,
                    "title": f"{panel} analysis",
                    "origin": "user",
                    "steps": steps,
                    "edges": edges,
                    "positions": {},
                    "runs": [],
                    "selection": [],
                }
            ],
            "updated_at": "2026-12-03T00:00:00Z",
        },
    )
    await store.ensure_lineage_root("root-1", "/data/sample.raw", thread_id=thread_id)
    await store.create_run(
        run_id=f"run-{tab_id}",
        thread_id=thread_id,
        panel=panel,
        tab_id=tab_id,
        job_group_id=f"jg-{tab_id}",
        plan={"steps": steps, "edges": edges},
    )
    for node in nodes:
        await store.insert_node(node)


@pytest.mark.asyncio
async def test_dag_session_context_uses_active_workflow_without_tree_or_session_state(
    adapter: AgentAdapter, store: JobStore,
) -> None:
    tid = "t-ctx-mixed"
    steps = [
        {"step_id": "deconv1", "tool": "topfd", "params": {"max_charge": 30}},
        {"step_id": "search1", "tool": "toppic", "params": {}},
        {"step_id": "search2", "tool": "toppic", "params": {"ptm_num": 1}},
    ]
    edges = [
        {"from": "deconv1", "to": "search1"},
        {"from": "deconv1", "to": "search2"},
    ]
    out_msalign = "/ws/.msryzen/runs/r1/sample_ms2.msalign"
    out_feature = "/ws/.msryzen/runs/r1/sample_ms2.feature"
    nodes = [
        NodeFact(
            node_id="n-deconv",
            root_id="root-1",
            parent_node_id=None,
            job_group_id="jg-td-1",
            tool="topfd",
            status="COMPLETED",
            output_files=[out_msalign, out_feature],
            submitted_at="2026-12-03T10:00:00Z",
            metadata={"workflow_step_id": "deconv1", "tab_id": "td-1", "panel": "top-down"},
        ),
        NodeFact(
            node_id="n-search1",
            root_id="root-1",
            parent_node_id="n-deconv",
            job_group_id="jg-td-1",
            tool="toppic",
            status="FAILED",
            error_code="RUNTIME_ERROR",
            error_message="FASTA missing",
            submitted_at="2026-12-03T10:01:00Z",
            metadata={"workflow_step_id": "search1", "tab_id": "td-1", "panel": "top-down"},
        ),
        NodeFact(
            node_id="n-search2",
            root_id="root-1",
            parent_node_id="n-deconv",
            job_group_id="jg-td-1",
            tool="toppic",
            status="RUNNING",
            submitted_at="2026-12-03T10:02:00Z",
            metadata={"workflow_step_id": "search2", "tab_id": "td-1", "panel": "top-down"},
        ),
    ]
    await _seed_tab_with_runs(
        store, thread_id=tid, panel="top-down", tab_id="td-1",
        steps=steps, edges=edges, nodes=nodes,
    )

    msg = HumanMessage(content="What is the status of my top-down workflow?", id="u1")
    blocks = await reason_steps.gather_context_blocks(adapter, _make_seg_ctx(tid, [msg]))
    assert not hasattr(blocks, "tree_yaml")
    view = prompts.build_prompt_messages(
        {}, [msg], canvas_summary=blocks.canvas_summary, workspace_root=blocks.workspace_root,
    )
    tail = view[-1]
    assert turn_block.is_platform_context(tail)
    text = turn_block.platform_context_text(tail)

    assert "Current Pipeline Trees" not in text
    assert "## Session state" not in text
    assert "## Bottom-up canvas" not in text
    assert "## Active Workflow" in text
    assert "status=COMPLETED" in text
    assert "status=FAILED" in text
    assert "status=RUNNING" in text
    assert out_msalign in text
    assert out_feature in text

    kinds = {item["kind"] for item in turn_block.platform_context_meta(tail)["items"]}
    assert "tree_yaml" not in kinds
    assert "session_state" not in kinds
    assert "canvas_summary" in kinds


@pytest.mark.asyncio
async def test_completed_bu_workflow_omits_valid_next_and_truncates_many_outputs(
    adapter: AgentAdapter, store: JobStore,
) -> None:
    tid = "t-ctx-done"
    steps = [
        {"step_id": "convert1", "tool": "msconvert", "params": {}},
        {"step_id": "search1", "tool": "msfragger-closed", "params": {}},
    ]
    edges = [{"from": "convert1", "to": "search1"}]
    many_files = [f"/ws/.msryzen/runs/r2/shard_{i:02d}_peptide_matches_result.pepXML" for i in range(12)]
    nodes = [
        NodeFact(
            node_id="n-c1",
            root_id="root-1",
            parent_node_id=None,
            job_group_id="jg-bu-1",
            tool="msconvert",
            status="COMPLETED",
            output_files=["/ws/.msryzen/runs/r1/sample.mzML"],
            submitted_at="2026-12-03T10:00:00Z",
            metadata={"workflow_step_id": "convert1", "tab_id": "bu-1", "panel": "bottom-up"},
        ),
        NodeFact(
            node_id="n-s1",
            root_id="root-1",
            parent_node_id="n-c1",
            job_group_id="jg-bu-1",
            tool="msfragger-closed",
            status="COMPLETED",
            output_files=many_files,
            submitted_at="2026-12-03T10:01:00Z",
            metadata={"workflow_step_id": "search1", "tab_id": "bu-1", "panel": "bottom-up"},
        ),
    ]
    await _seed_tab_with_runs(
        store, thread_id=tid, panel="bottom-up", tab_id="bu-1",
        steps=steps, edges=edges, nodes=nodes,
    )

    summary = await adapter.build_canvas_summary(tid)
    assert "status=COMPLETED" in summary
    assert "/ws/.msryzen/runs/r1/sample.mzML" in summary
    assert many_files[0] in summary
    assert many_files[-1] not in summary
    assert "run_history" in summary or ".run/" in summary
    assert "### Valid next" not in summary


def test_unrun_bu_sink_still_emits_valid_next() -> None:
    tab = {
        "tab_id": "t-draft",
        "title": "draft",
        "origin": "user",
        "steps": [{"step_id": "rescore1", "tool": "percolator", "params": {}}],
        "edges": [],
        "selection": [],
    }
    rendered = render_canvas_summary(tab, panel="bottom-up")
    assert "### Valid next" in rendered
    assert "percolator-to-pepxml" in rendered
    assert "status=" not in rendered


@pytest.mark.asyncio
async def test_recent_user_ops_filters_agent_writes_and_formats_compact_lines(
    adapter: AgentAdapter, store: JobStore,
) -> None:
    log = UserOpsLog(store)
    tid = "t-ops-filter"
    await log.record(tid, "draft_edit", "step-param", {"params_fingerprint": "abc123", "actor": "user"})
    await log.record(tid, "node_delete", "step-old", {"cascade": False, "deleted_count": 1})
    for i in range(15):
        await log.record(
            tid,
            "run_decision",
            None,
            {"job_group_id": f"jg-{i}", "action": "retry_failed", "actor": "agent", "entry": "agent_tool"},
        )
    await log.record(tid, "sample_manifest_create", None, {"actor": "agent", "name": "auto"})
    await log.record(tid, "run_decision", None, {"action": "resume", "actor": "system", "entry": "auto_resume"})

    block = await adapter.build_recent_user_ops_block(tid)
    assert block.startswith("<recent_user_ops>")
    assert block.endswith("</recent_user_ops>")
    assert "run_decision" not in block
    assert "sample_manifest_create" not in block
    assert "node_delete" in block and "step-old" in block
    assert "draft_edit" in block and "step-param" in block
    assert block.index("node_delete") < block.index("draft_edit")
    # Compact single-line format instead of raw json.dumps lines.
    body_lines = [ln.strip() for ln in block.splitlines()[1:-1] if ln.strip()]
    assert len(body_lines) == 2
    assert all(not ln.startswith("{") for ln in body_lines)

    # Prompt wrapper removes outdated "on the pipeline tree" wording.
    msgs = prompts.build_prompt_messages({}, [HumanMessage(content="hi")], recent_user_ops=block)
    tail_text = turn_block.platform_context_text(msgs[-1])
    assert "on the pipeline tree" not in tail_text
    assert "manual/agent" not in tail_text


@pytest.mark.asyncio
async def test_recent_user_ops_empty_when_only_agent_writes_exist(
    adapter: AgentAdapter, store: JobStore,
) -> None:
    log = UserOpsLog(store)
    tid = "t-ops-agent-only"
    await log.record(tid, "run_decision", None, {"actor": "agent", "entry": "agent_tool", "action": "retry_failed"})
    assert await adapter.build_recent_user_ops_block(tid) == ""


def test_loaded_capabilities_omits_sha256_and_deduplicates_read_ledger() -> None:
    fake_sha = "a" * 64
    loaded = {
        "plotting": {
            "loaded": True,
            "source": "/skills/plotting/SKILL.md",
            "sha256": fake_sha,
            "scripts": ["/skills/plotting/scripts/draw.py"],
        },
        "ptm": {
            "loaded": True,
            "source": "/skills/ptm/SKILL.md",
            "sha256": "b" * 64,
            "scripts": [],
        },
    }
    cap_block = capabilities.prompt_block(loaded)
    assert "plotting" in cap_block
    assert "/skills/plotting/scripts/draw.py" in cap_block
    assert "ptm" in cap_block
    assert "sha256" not in cap_block
    assert not _SHA256_RE.search(cap_block)

    state = {
        "loaded_capabilities": loaded,
        "context": {
            "read_ledger": {
                "dirs": ["analysis"],
                "files": [["report.tsv", ["第 1 行起"]]],
                "skills": ["plotting", "ptm", "extra-skill"],
            }
        },
    }
    msgs = prompts.build_prompt_messages(state, [HumanMessage(content="hi")])
    tail_text = turn_block.platform_context_text(msgs[-1])
    read_section = tail_text.split("## 已压缩部分读过的内容", 1)[1]
    assert "extra-skill" in read_section
    assert "plotting" not in read_section
    assert "ptm" not in read_section

    # When every read_ledger skill is already in loaded_capabilities and no dirs/files exist, omit read_ledger.
    state_only_dup = {
        "loaded_capabilities": loaded,
        "context": {"read_ledger": {"dirs": [], "files": [], "skills": ["plotting"]}},
    }
    msgs_dup = prompts.build_prompt_messages(state_only_dup, [HumanMessage(content="hi")])
    assert "已压缩部分读过的内容" not in turn_block.platform_context_text(msgs_dup[-1])


def test_data_roots_cap_is_20_with_overflow_count() -> None:
    assert prompts._DATA_ROOTS_SHOWN == 20
    dirs = [f"/data/ds_{i:02d}" for i in range(25)]
    msgs = prompts.build_prompt_messages({}, [HumanMessage(content="hi")], data_roots=dirs)
    tail_text = turn_block.platform_context_text(msgs[-1])
    assert "/data/ds_19`" in tail_text
    assert "/data/ds_20`" not in tail_text
    assert "… and 5 more" in tail_text


def test_system_prompt_updates_context_references_and_trims_duplicates() -> None:
    sp = prompts.SYSTEM_PROMPT
    assert "Current Pipeline Trees" not in sp
    assert "Pipeline Trees" not in sp
    assert "collapsed" not in sp
    assert "[context: user selected node" not in sp
    assert "Active Workflow" in sp
    assert "run_history" in sp
    # LOST is documented consistently alongside FAILED instead of contradicting the status list.
    assert "状态仅用 PENDING/RUNNING/CANCEL_REQUESTED/COMPLETED/FAILED/CANCELLED；" not in sp
    assert "LOST" in sp and "FAILED" in sp
    # Core behavioral rules survive prompt slimming.
    assert "跨管线禁止混接" in sp
    assert 'load_skill("deliverables")' in sp and "analysis_report.html" in sp
    assert 'load_skill("sample-manifest")' in sp
    # Redundant skill index duplicates removed from the scenario-routing section.
    scene = sp.partition("## 场景入口\n")[2].partition("\n## ")[0]
    for redundant in ('load_skill("visualization")', 'load_skill("tool-integration")',
                      'load_skill("interactive-exploration")', 'load_skill("web-research")'):
        assert redundant not in scene


@pytest.mark.asyncio
async def test_sharded_run_supersedes_older_non_sharded_failure(
    adapter: AgentAdapter, store: JobStore,
) -> None:
    tid = "t-p1-1-nonsharded-to-sharded"
    steps = [{"step_id": "s1", "tool": "topfd", "params": {}}]
    await seed_thread(store, tid)
    await store.save_graph_doc(
        tid,
        {
            "schema_version": 3,
            "active_tab_id": "td-1",
            "panel_active": {"top-down": "td-1"},
            "tabs": [{
                "tab_id": "td-1", "panel": "top-down", "title": "td", "origin": "user",
                "steps": steps, "edges": [], "positions": {}, "runs": [], "selection": [],
            }],
            "updated_at": "2026-12-03T00:00:00Z",
        },
    )
    await store.ensure_lineage_root("root-1", "/data/a.raw", thread_id=tid)
    await store.create_run(
        run_id="run-1", thread_id=tid, panel="top-down", tab_id="td-1",
        job_group_id="jg-1", plan={"steps": steps, "edges": []},
    )
    await store.insert_node(NodeFact(
        node_id="n-old-exact", root_id="root-1", parent_node_id=None, job_group_id="jg-1",
        tool="topfd", status="FAILED", error_code="RUNTIME_ERROR",
        output_files=["/ws/stale_failed.msalign"], submitted_at="2026-12-03T10:00:00Z",
        metadata={"workflow_step_id": "s1", "tab_id": "td-1", "panel": "top-down"},
    ))
    await store.finish_run("run-1", aggregate_status="FAILED")
    await store.create_run(
        run_id="run-2", thread_id=tid, panel="top-down", tab_id="td-1",
        job_group_id="jg-2", plan={"steps": steps, "edges": []},
    )
    for shard, out_file in (("a", "/ws/new_a.msalign"), ("b", "/ws/new_b.msalign")):
        await store.insert_node(NodeFact(
            node_id=f"n-new-{shard}", root_id="root-1", parent_node_id=None, job_group_id="jg-2",
            tool="topfd", status="COMPLETED", output_files=[out_file],
            submitted_at="2026-12-03T10:05:00Z",
            metadata={"workflow_step_id": f"s1[{shard}]", "tab_id": "td-1", "panel": "top-down"},
        ))

    summary = await adapter.build_canvas_summary(tid)
    assert "status=COMPLETED" in summary
    assert "status=FAILED" not in summary
    assert "/ws/new_a.msalign" in summary and "/ws/new_b.msalign" in summary
    assert "/ws/stale_failed.msalign" not in summary


@pytest.mark.asyncio
async def test_sharded_run_does_not_mix_stale_failed_shard_from_prior_run(
    adapter: AgentAdapter, store: JobStore,
) -> None:
    tid = "t-p1-1-cross-run-shards"
    steps = [{"step_id": "s1", "tool": "topfd", "params": {}}]
    await seed_thread(store, tid)
    await store.save_graph_doc(
        tid,
        {
            "schema_version": 3,
            "active_tab_id": "td-1",
            "panel_active": {"top-down": "td-1"},
            "tabs": [{
                "tab_id": "td-1", "panel": "top-down", "title": "td", "origin": "user",
                "steps": steps, "edges": [], "positions": {}, "runs": [], "selection": [],
            }],
            "updated_at": "2026-12-03T00:00:00Z",
        },
    )
    await store.ensure_lineage_root("root-1", "/data/a.raw", thread_id=tid)
    await store.create_run(
        run_id="run-1", thread_id=tid, panel="top-down", tab_id="td-1",
        job_group_id="jg-1", plan={"steps": steps, "edges": []},
    )
    await store.insert_node(NodeFact(
        node_id="n-r1-a", root_id="root-1", parent_node_id=None, job_group_id="jg-1",
        tool="topfd", status="COMPLETED", output_files=["/ws/r1_a.msalign"],
        submitted_at="2026-12-03T10:00:00Z",
        metadata={"workflow_step_id": "s1[a]", "tab_id": "td-1", "panel": "top-down"},
    ))
    await store.insert_node(NodeFact(
        node_id="n-r1-b", root_id="root-1", parent_node_id=None, job_group_id="jg-1",
        tool="topfd", status="FAILED", error_code="RUNTIME_ERROR",
        output_files=["/ws/r1_b_bad.msalign"], submitted_at="2026-12-03T10:00:05Z",
        metadata={"workflow_step_id": "s1[b]", "tab_id": "td-1", "panel": "top-down"},
    ))
    await store.finish_run("run-1", aggregate_status="FAILED")
    await store.create_run(
        run_id="run-2", thread_id=tid, panel="top-down", tab_id="td-1",
        job_group_id="jg-2", plan={"steps": steps, "edges": []},
    )
    await store.insert_node(NodeFact(
        node_id="n-r2-a", root_id="root-1", parent_node_id=None, job_group_id="jg-2",
        tool="topfd", status="COMPLETED", output_files=["/ws/r2_a.msalign"],
        submitted_at="2026-12-03T10:10:00Z",
        metadata={"workflow_step_id": "s1[a]", "tab_id": "td-1", "panel": "top-down"},
    ))

    summary = await adapter.build_canvas_summary(tid)
    assert "status=COMPLETED" in summary
    assert "status=FAILED" not in summary
    assert "/ws/r2_a.msalign" in summary
    assert "/ws/r1_b_bad.msalign" not in summary


@pytest.mark.asyncio
async def test_recent_user_ops_keeps_ui_and_rest_actors(
    adapter: AgentAdapter, store: JobStore,
) -> None:
    log = UserOpsLog(store)
    tid = "t-p1-2-ui-actors"
    await log.record(tid, "sample_manifest_confirmed", None, {"actor": "ui", "manifest_id": "m1"})
    await log.record(tid, "sample_manifest_discarded", None, {"actor": "ui:li", "manifest_id": "m2"})
    await log.record(tid, "sample_manifest_import", None, {"actor": "rest", "manifest_id": "m3"})
    await log.record(tid, "run_decision", None, {"actor": "agent", "entry": "agent_tool", "action": "retry_failed"})

    block = await adapter.build_recent_user_ops_block(tid)
    assert "sample_manifest_confirmed" in block
    assert "sample_manifest_discarded" in block
    assert "sample_manifest_import" in block
    assert "run_decision" not in block


@pytest.mark.asyncio
async def test_canvas_summary_falls_back_to_agent_tab_when_focus_empty_or_unset(
    adapter: AgentAdapter, store: JobStore,
) -> None:
    tid = "t-p1-3-agent-tab"
    await seed_thread(store, tid)
    await store.save_graph_doc(
        tid,
        {
            "schema_version": 3,
            "active_tab_id": "blank-user",
            "agent_tab_id": "agent-wf",
            "panel_active": {"top-down": "blank-user", "bottom-up": None},
            "tabs": [
                {
                    "tab_id": "blank-user", "panel": "top-down", "title": "empty", "origin": "user",
                    "steps": [], "edges": [], "positions": {}, "runs": [], "selection": [],
                },
                {
                    "tab_id": "agent-wf", "panel": "top-down", "title": "assistant run", "origin": "agent",
                    "steps": [{"step_id": "d1", "tool": "topfd", "params": {}}],
                    "edges": [], "positions": {}, "runs": [], "selection": [],
                },
            ],
            "updated_at": "2026-12-03T00:00:00Z",
        },
    )
    out_empty_focus = await adapter.build_canvas_summary(
        tid, hint={"panel": "top-down", "tab_id": "blank-user", "selection": []},
    )
    assert "[tab_id=agent-wf]" in out_empty_focus and "tool=topfd" in out_empty_focus

    tid_none = "t-p1-3-none-active"
    await seed_thread(store, tid_none)
    await store.save_graph_doc(
        tid_none,
        {
            "schema_version": 3,
            "active_tab_id": None,
            "agent_tab_id": "agent-bu",
            "panel_active": {"top-down": None, "bottom-up": None},
            "tabs": [
                {
                    "tab_id": "blank-first", "panel": "top-down", "title": "empty", "origin": "user",
                    "steps": [], "edges": [], "positions": {}, "runs": [], "selection": [],
                },
                {
                    "tab_id": "agent-bu", "panel": "bottom-up", "title": "bu wf", "origin": "agent",
                    "steps": [{"step_id": "s1", "tool": "msfragger-closed", "params": {}}],
                    "edges": [], "positions": {}, "runs": [], "selection": [],
                },
            ],
            "updated_at": "2026-12-03T00:00:00Z",
        },
    )
    out_none = await adapter.build_canvas_summary(tid_none)
    assert "[tab_id=agent-bu]" in out_none and "tool=msfragger-closed" in out_none


@pytest.mark.asyncio
async def test_canvas_summary_disambiguates_shared_tab_id_by_panel(
    adapter: AgentAdapter, store: JobStore,
) -> None:
    tid_dup = "t-p1-3-dual-panel-id"
    await seed_thread(store, tid_dup)
    await store.save_graph_doc(
        tid_dup,
        {
            "schema_version": 3,
            "active_tab_id": "shared-1",
            "panel_active": {"top-down": "shared-1", "bottom-up": "shared-1"},
            "tabs": [
                {
                    "tab_id": "shared-1", "panel": "bottom-up", "title": "BU tab", "origin": "user",
                    "steps": [{"step_id": "bu1", "tool": "msfragger-closed", "params": {}}],
                    "edges": [], "positions": {}, "runs": [], "selection": [],
                },
                {
                    "tab_id": "shared-1", "panel": "top-down", "title": "TD tab", "origin": "user",
                    "steps": [{"step_id": "td1", "tool": "topfd", "params": {}}],
                    "edges": [], "positions": {}, "runs": [], "selection": [],
                },
            ],
            "updated_at": "2026-12-03T00:00:00Z",
        },
    )
    out_td = await adapter.build_canvas_summary(
        tid_dup, hint={"panel": "top-down", "tab_id": "shared-1", "selection": []},
    )
    assert "## Canvas: top-down" in out_td and "tool=topfd" in out_td and "msfragger-closed" not in out_td


def test_topdown_msconvert_does_not_emit_bottomup_valid_next() -> None:
    tab = {
        "tab_id": "td-conv",
        "title": "TD convert",
        "origin": "user",
        "steps": [{"step_id": "conv1", "tool": "msconvert", "params": {}}],
        "edges": [],
        "selection": [],
    }
    rendered = render_canvas_summary(tab, panel="top-down")
    assert "### Valid next" not in rendered
    assert "msfragger-closed" not in rendered


@pytest.mark.asyncio
async def test_compact_canvas_summary_logs_exception_on_failure(caplog: pytest.LogCaptureFixture) -> None:
    import logging

    from topdown_agent.agent import graph

    class _BoomAdapter:
        async def build_canvas_summary(self, _tid: str, *, hint=None) -> str:
            raise RuntimeError("canvas read boom")

    with caplog.at_level(logging.ERROR, logger=graph._log.name):
        res = await graph._compact_canvas_summary(_BoomAdapter(), "t-boom", [])
    assert res is None
    assert any("canvas read boom" in rec.getMessage() or rec.exc_info for rec in caplog.records)


@pytest.mark.asyncio
async def test_exclude_and_continue_hides_excluded_failed_shard_in_active_workflow(
    adapter: AgentAdapter, store: JobStore,
) -> None:
    tid = "t-r2-p1-exclude"
    steps = [{"step_id": "s1", "tool": "topfd", "params": {}}]
    await seed_thread(store, tid)
    await store.save_graph_doc(
        tid,
        {
            "schema_version": 3,
            "active_tab_id": "td-ex",
            "panel_active": {"top-down": "td-ex"},
            "tabs": [{
                "tab_id": "td-ex", "panel": "top-down", "title": "exclude run", "origin": "user",
                "steps": steps, "edges": [], "positions": {}, "runs": [], "selection": [],
            }],
            "updated_at": "2026-12-03T00:00:00Z",
        },
    )
    await store.ensure_lineage_root("root-ex", "/data/a.raw", thread_id=tid)
    await store.create_run(
        run_id="run-ex", thread_id=tid, panel="top-down", tab_id="td-ex",
        job_group_id="jg-ex", plan={"steps": steps, "edges": [], "samples": {"enabled": ["A", "B"]}},
    )
    await store.transition_run(run_id="run-ex", to="RUNNING")
    await store.insert_node(NodeFact(
        node_id="n-ex-a", root_id="root-ex", parent_node_id=None, job_group_id="jg-ex",
        tool="topfd", status="COMPLETED", output_files=["/ws/a_ok.msalign"],
        submitted_at="2026-12-03T10:00:00Z",
        metadata={"workflow_step_id": "s1[A]", "sample_key": "A", "tab_id": "td-ex", "panel": "top-down"},
    ))
    await store.insert_node(NodeFact(
        node_id="n-ex-b", root_id="root-ex", parent_node_id=None, job_group_id="jg-ex",
        tool="topfd", status="FAILED", error_code="RUNTIME_ERROR", output_files=["/ws/b_bad.msalign"],
        submitted_at="2026-12-03T10:00:05Z",
        metadata={"workflow_step_id": "s1[B]", "sample_key": "B", "tab_id": "td-ex", "panel": "top-down"},
    ))
    await store.enter_decision("run-ex", {
        "failed": [{"step_id": "s1", "sample_key": "B", "label": "s1[B]"}],
        "skipped_steps": [],
        "options": ["retry_failed", "exclude_and_continue"],
    })
    await store.decide_run(
        "run-ex", "exclude_and_continue", exclude=["B"], expect_pass=1,
        valid_keys={"A", "B"}, actor="user", entry="rest",
    )

    summary = await adapter.build_canvas_summary(tid)
    assert "status=COMPLETED" in summary
    assert "status=FAILED" not in summary
    assert "/ws/a_ok.msalign" in summary
    assert "/ws/b_bad.msalign" not in summary


def test_latest_step_batch_keeps_ungrouped_siblings_and_breaks_equal_timestamp_ties() -> None:
    from topdown_agent.agent.adapter import _aggregate_step_runs

    ungrouped = [
        NodeFact(
            node_id="n-ug-a", root_id="r", parent_node_id=None, job_group_id=None,
            tool="topfd", status="FAILED", output_files=["/ws/ug_a.msalign"],
            submitted_at="2026-12-03T10:00:00Z", metadata={"workflow_step_id": "s1[A]"},
        ),
        NodeFact(
            node_id="n-ug-b", root_id="r", parent_node_id=None, job_group_id=None,
            tool="topfd", status="COMPLETED", output_files=["/ws/ug_b.msalign"],
            submitted_at="2026-12-03T10:00:01Z", metadata={"workflow_step_id": "s1[B]"},
        ),
    ]
    res_ug = _aggregate_step_runs(ungrouped)
    assert res_ug["s1"].status == "FAILED"
    assert "/ws/ug_a.msalign" in res_ug["s1"].output_files
    assert "/ws/ug_b.msalign" in res_ug["s1"].output_files

    tied = [
        NodeFact(
            node_id="n-t1", root_id="r", parent_node_id=None, job_group_id="jg-1",
            tool="topfd", status="FAILED", output_files=["/ws/t1.msalign"],
            submitted_at="2026-12-03T10:00:00Z", metadata={"workflow_step_id": "s2[A]"},
        ),
        NodeFact(
            node_id="n-t2", root_id="r", parent_node_id=None, job_group_id="jg-2",
            tool="topfd", status="COMPLETED", output_files=["/ws/t2.msalign"],
            submitted_at="2026-12-03T10:00:00Z", metadata={"workflow_step_id": "s2[B]"},
        ),
    ]
    res_tied = _aggregate_step_runs(tied)
    assert res_tied["s2"].status == "COMPLETED"
    assert res_tied["s2"].output_files == ("/ws/t2.msalign",)
