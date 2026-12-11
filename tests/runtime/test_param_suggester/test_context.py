"""Unit tests for the run-tree pruning logic in build_prompt_context.

We exercise it against a synthetic in-memory store rather than the full
SQLite-backed JobStore so the tests stay fast and don't need fixtures.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest

from topdown_agent.runtime.param_suggester import context as ctx_mod
from topdown_agent.runtime.param_suggester.context import (
    ANCESTOR_CAP,
    SIBLING_PLUS_PRIOR_CAP,
    build_prompt_context,
)


@dataclass
class FakeNode:
    node_id: str
    root_id: str = "r1"
    parent_node_id: str | None = None
    tool: str | None = None
    status: str = "DRAFT"
    params: dict = field(default_factory=dict)
    output_files: list = field(default_factory=list)
    finished_at: str | None = None
    # Diagnostic fields surfaced as `previous_run` for finished targets.
    error_code: str | None = None
    error_message: str | None = None
    cancel_reason: str | None = None
    exit_code: int | None = None
    warnings: list = field(default_factory=list)
    log_tail: str | None = None


class FakeStore:
    def __init__(self, nodes: list[FakeNode], thread_roots: dict[str, list[tuple[str, str]]] | None = None) -> None:
        self._by_id = {n.node_id: n for n in nodes}
        self._roots = {}
        for n in nodes:
            self._roots.setdefault(n.root_id, []).append(n)
        self._thread_roots = thread_roots or {}

    async def get_node(self, node_id: str):
        return self._by_id.get(node_id)

    async def list_nodes_by_root(self, root_id: str):
        return list(self._roots.get(root_id, []))

    async def list_roots_by_thread(self, thread_id: str):
        return self._thread_roots.get(thread_id, [])


@pytest.fixture(autouse=True)
def _stub_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    """Avoid touching the real JSON schema files in these unit tests —
    we don't care about schema content, only the pruning."""
    monkeypatch.setattr(
        ctx_mod, "load_tool_schema",
        lambda tool: {"$id": tool, "type": "object", "properties": {}},
    )


async def test_ancestors_walk_nearest_first() -> None:
    g = FakeNode(node_id="grand", tool="msconvert", status="COMPLETED")
    p = FakeNode(node_id="parent", parent_node_id="grand", tool="topfd",
                 status="COMPLETED", output_files=["/o/x.msalign"])
    t = FakeNode(node_id="target", parent_node_id="parent", tool="toppic", status="DRAFT")
    store = FakeStore([g, p, t])

    pc = await build_prompt_context(
        store, t, thread_id=None, current_params=None, target_field=None,
    )

    assert [a.node_id_short for a in pc.ancestors] == ["parent", "grand"]
    assert pc.parent_outputs == ["/o/x.msalign"]


async def test_ancestors_capped_and_cycle_safe() -> None:
    # Build a chain longer than ANCESTOR_CAP, plus a cycle at the top.
    chain = []
    for i in range(ANCESTOR_CAP + 5):
        chain.append(FakeNode(
            node_id=f"a{i}",
            parent_node_id=f"a{i+1}" if i < ANCESTOR_CAP + 4 else "a0",  # cycle!
            tool="topfd", status="COMPLETED",
        ))
    target = FakeNode(node_id="tgt", parent_node_id="a0", tool="toppic", status="DRAFT")
    store = FakeStore(chain + [target])

    pc = await build_prompt_context(
        store, target, thread_id=None, current_params=None, target_field=None,
    )
    assert len(pc.ancestors) == ANCESTOR_CAP


async def test_siblings_exclude_target_and_prefer_same_tool() -> None:
    parent = FakeNode(node_id="parent", tool="msconvert", status="COMPLETED",
                      root_id="r1")
    target = FakeNode(node_id="tgt", parent_node_id="parent", tool="topfd",
                      status="DRAFT", root_id="r1")
    sib_same = FakeNode(node_id="s1", parent_node_id="parent", tool="topfd",
                        status="COMPLETED", root_id="r1",
                        finished_at="2026-01-01")
    sib_other = FakeNode(node_id="s2", parent_node_id="parent",
                         tool="flashdeconv", status="COMPLETED", root_id="r1",
                         finished_at="2026-02-01")
    store = FakeStore([parent, target, sib_same, sib_other])

    pc = await build_prompt_context(
        store, target, thread_id=None, current_params=None, target_field=None,
    )
    sib_ids = [s.node_id_short for s in pc.siblings]
    assert "tgt" not in sib_ids
    # Same-tool sibling appears before cross-tool one even though it's older.
    assert sib_ids.index("s1") < sib_ids.index("s2")


async def test_prior_runs_filter_to_completed_same_tool() -> None:
    target = FakeNode(node_id="tgt", tool="topfd", status="DRAFT", root_id="rA")
    pr_completed = FakeNode(node_id="p1", tool="topfd", status="COMPLETED",
                            root_id="rB", finished_at="2026-03-01")
    pr_failed = FakeNode(node_id="p2", tool="topfd", status="FAILED",
                         root_id="rB", finished_at="2026-03-02")
    pr_other_tool = FakeNode(node_id="p3", tool="toppic", status="COMPLETED",
                             root_id="rB", finished_at="2026-03-03")
    store = FakeStore(
        [target, pr_completed, pr_failed, pr_other_tool],
        thread_roots={"thread-1": [("rA", "/x"), ("rB", "/y")]},
    )

    pc = await build_prompt_context(
        store, target, thread_id="thread-1",
        current_params=None, target_field=None,
    )
    ids = [n.node_id_short for n in pc.prior_runs_same_tool]
    assert ids == ["p1"]


async def test_combined_sibling_prior_capped() -> None:
    parent = FakeNode(node_id="parent", tool="msconvert", status="COMPLETED",
                      root_id="rA")
    target = FakeNode(node_id="tgt", parent_node_id="parent", tool="topfd",
                      status="DRAFT", root_id="rA")
    sibs = [
        FakeNode(node_id=f"s{i}", parent_node_id="parent", tool="topfd",
                 status="COMPLETED", root_id="rA",
                 finished_at=f"2026-01-{i+1:02d}")
        for i in range(SIBLING_PLUS_PRIOR_CAP + 5)
    ]
    priors = [
        FakeNode(node_id=f"p{i}", tool="topfd", status="COMPLETED",
                 root_id="rB", finished_at=f"2026-02-{i+1:02d}")
        for i in range(5)
    ]
    store = FakeStore(
        [parent, target, *sibs, *priors],
        thread_roots={"thread-1": [("rA", "/x"), ("rB", "/y")]},
    )

    pc = await build_prompt_context(
        store, target, thread_id="thread-1",
        current_params=None, target_field=None,
    )
    total = len(pc.siblings) + len(pc.prior_runs_same_tool)
    assert total == SIBLING_PLUS_PRIOR_CAP
    # Siblings fill the budget first when they're plentiful and same-tool.
    assert len(pc.siblings) == SIBLING_PLUS_PRIOR_CAP
    assert pc.prior_runs_same_tool == []


async def test_current_params_and_target_field_passthrough() -> None:
    target = FakeNode(node_id="tgt", tool="topfd", status="DRAFT")
    store = FakeStore([target])
    pc = await build_prompt_context(
        store, target,
        thread_id=None,
        current_params={"max_charge": 10},
        target_field="activation",
    )
    assert pc.current_params == {"max_charge": 10}
    assert pc.target_field == "activation"


async def test_tool_less_node_raises() -> None:
    target = FakeNode(node_id="tgt", tool=None, status="DRAFT")
    store = FakeStore([target])
    with pytest.raises(ValueError):
        await build_prompt_context(
            store, target,
            thread_id=None, current_params=None, target_field=None,
        )


async def test_draft_target_has_no_previous_run() -> None:
    """previous_run is reserved for nodes that have actually run once."""
    target = FakeNode(node_id="tgt", tool="topfd", status="DRAFT")
    store = FakeStore([target])
    pc = await build_prompt_context(
        store, target,
        thread_id=None, current_params=None, target_field=None,
    )
    assert pc.previous_run is None


async def test_completed_target_surfaces_previous_run() -> None:
    """A COMPLETED target carries its outputs as previous_run so the
    rerun suggester can react to the last attempt, not just siblings."""
    parent = FakeNode(node_id="parent", tool="msconvert", status="COMPLETED")
    target = FakeNode(
        node_id="tgt", parent_node_id="parent", tool="topfd",
        status="COMPLETED",
        params={"max_charge": 30},
        output_files=["/o/tgt/x_ms2.msalign", "/o/tgt/x_ms2.feature"],
        finished_at="2026-04-20",
    )
    store = FakeStore([parent, target])
    pc = await build_prompt_context(
        store, target,
        thread_id=None, current_params={"max_charge": 30}, target_field=None,
    )
    assert pc.previous_run is not None
    assert pc.previous_run.status == "COMPLETED"
    assert pc.previous_run.params_used == {"max_charge": 30}
    assert pc.previous_run.output_files == ["/o/tgt/x_ms2.msalign", "/o/tgt/x_ms2.feature"]


async def test_failed_target_surfaces_diagnostics_in_previous_run() -> None:
    """FAILED targets carry the error context the LLM needs to suggest a fix."""
    target = FakeNode(
        node_id="tgt", tool="topfd", status="FAILED",
        params={"max_charge": 9999},
        error_code="TOOL_ERROR",
        error_message="segfault",
        exit_code=139,
        warnings=["deprecated --foo"],
        log_tail="boom\nlast line\n",
    )
    store = FakeStore([target])
    pc = await build_prompt_context(
        store, target,
        thread_id=None, current_params=None, target_field=None,
    )
    assert pc.previous_run is not None
    pr = pc.previous_run
    assert pr.error_code == "TOOL_ERROR"
    assert pr.error_message == "segfault"
    assert pr.exit_code == 139
    assert pr.warnings == ["deprecated --foo"]
    assert pr.log_tail == "boom\nlast line\n"


async def test_tool_knowledge_loaded_when_card_exists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """build_prompt_context should pre-load the tool card via the loader
    so the subagent prompt can render the <tool_knowledge> block."""
    monkeypatch.setattr(
        ctx_mod, "load_card",
        lambda tool: f"# fake card for {tool}",
    )
    target = FakeNode(node_id="tgt", tool="topfd", status="DRAFT")
    store = FakeStore([target])
    pc = await build_prompt_context(
        store, target,
        thread_id=None, current_params=None, target_field=None,
    )
    assert pc.tool_knowledge == "# fake card for topfd"


async def test_tool_knowledge_none_when_no_card(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing card → tool_knowledge is None (loader returns None);
    rendering omits the <tool_knowledge> block."""
    monkeypatch.setattr(ctx_mod, "load_card", lambda tool: None)
    target = FakeNode(node_id="tgt", tool="topfd", status="DRAFT")
    store = FakeStore([target])
    pc = await build_prompt_context(
        store, target,
        thread_id=None, current_params=None, target_field=None,
    )
    assert pc.tool_knowledge is None


async def test_prior_runs_same_tool_kept_without_top_experience() -> None:
    """The suggester's history is this thread's own same-tool runs, which carry their
    params; the hash-only cross-thread experience feed is gone."""
    target = FakeNode(node_id="tgt", tool="topfd", status="DRAFT", root_id="rA")
    prior = FakeNode(node_id="p1", tool="topfd", status="COMPLETED", root_id="rB",
                     params={"max_charge": 30}, finished_at="2026-03-01")
    store = FakeStore([target, prior], thread_roots={"thread-1": [("rA", "/x"), ("rB", "/y")]})

    pc = await build_prompt_context(
        store, target, thread_id="thread-1",
        current_params=None, target_field=None,
    )
    assert [(n.node_id_short, n.params) for n in pc.prior_runs_same_tool] == [
        ("p1", {"max_charge": 30})]
    assert "top_experience" not in type(pc).model_fields


async def test_verified_presets_loaded_for_thread_workspace_excluding_stale_and_disabled(
    tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """X18: build_prompt_context loads <=3 active param_presets for thread workspace, skipping stale/disabled."""
    import yaml

    from tests.helpers.state import make_job_store, seed_thread
    from topdown_agent.runtime.presets import evidence as pe
    from topdown_agent.runtime.presets import store as ps

    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setenv("STUDIO_PRESETS_DIR", str(tmp_path / "global-presets"))
    store = await make_job_store(tmp_path)
    try:
        await seed_thread(store, "th-ps", ws)
        ev = pe.PresetEvidence(
            source="autosearch", run_id="as-1", thread_id="th-ps",
            verified_at="2026-11-26T00:00:00Z", validation="holdout",
            metrics=(pe.PresetMetric("proteoform_pass_count", 900, {"fdr": 0.01, "level": "proteoform"}),),
            heldout_paired={"gained": 20, "lost": 2, "p_gain": 0.005},
        )
        ps.issue_preset(ps.PresetIssueInput(
            kind="param_preset", preset_id="ws-p1", scope="workspace", label="WS P1",
            description="Workspace preset", evidence=ev, tool_configs={"topfd": {"max_charge": 45}},
        ), workspace_root=ws)
        ps.issue_preset(ps.PresetIssueInput(
            kind="param_preset", preset_id="gl-p1", scope="global", label="Global P1",
            description="Global preset", evidence=ev, tool_configs={"topfd": {"max_charge": 38}},
        ), workspace_root=ws)
        ps.issue_preset(ps.PresetIssueInput(
            kind="param_preset", preset_id="ws-off", scope="workspace", label="Off",
            description="Disabled preset", evidence=ev, tool_configs={"topfd": {"max_charge": 22}},
        ), workspace_root=ws)
        ps.set_enabled("workspace", "ws-off", False, workspace_root=ws)
        ps.issue_preset(ps.PresetIssueInput(
            kind="param_preset", preset_id="ws-stale", scope="workspace", label="Stale",
            description="Stale preset", evidence=ev, tool_configs={"topfd": {"max_charge": 24}},
        ), workspace_root=ws)
        stale_file = ws / ".msryzen" / "presets" / "ws-stale.yaml"
        doc = yaml.safe_load(stale_file.read_text(encoding="utf-8"))
        doc["tool_schema_fingerprints"]["topfd"] = "deadbeef00000000"
        stale_file.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")

        target = FakeNode(node_id="tgt", tool="topfd", status="DRAFT", root_id="r1")
        pc = await build_prompt_context(
            store, target, thread_id="th-ps", current_params=None, target_field=None,
        )
        assert [p.id for p in pc.verified_presets] == ["ws-p1", "gl-p1"]
        assert pc.verified_presets[0].scope == "workspace"
        assert pc.verified_presets[0].params == {"max_charge": 45}
    finally:
        await store.close()


@pytest.mark.parametrize("tool_name", ["msconvert", "topfd"])
def test_load_tool_schema_matches_legacy_golden(
    tool_name: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """D8: live registry schema preserves the exact JSON shape seen by param_suggester."""
    import json
    from pathlib import Path

    monkeypatch.undo()
    fixture = Path(__file__).parent / "fixtures" / f"{tool_name}.json"
    expected = json.loads(fixture.read_text(encoding="utf-8"))
    actual = ctx_mod.load_tool_schema(tool_name)
    assert actual == expected
