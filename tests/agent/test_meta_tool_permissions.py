"""Permissions and approval cards for the two orchestration meta tools (§13.3, D1 Task 3).

Risk is a property of the *operation*, not of the tool: one edit_workflow call
may only set a parameter, and the next may delete a step. So approving one of
its ops must never approve another, and the card the user sees has to show what
this particular call changes — plus the preflight, which is where a binding
override or a missing input becomes visible before anything runs.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.permissions import MAX_ACTIVE_JOBS, PermissionFacts, decide
from topdown_agent.agent.tool_registry import OP_POLICY, ToolPolicy, policy_for
from topdown_agent.agent.tools import build_agent_tools
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore

TID = "t-perm"
CFG = {"configurable": {"thread_id": TID}}


def _state(mode: str = "interactive", approved: tuple[str, ...] = ()) -> dict:
    return {"approval_mode": mode,
            "approved_categories": list(approved), "elevated_paths": []}


# ── the policy table ─────────────────────────────────────────────────────────


def test_the_op_policies_match_the_design_table() -> None:
    assert OP_POLICY["edit_workflow.remove_step"] == ToolPolicy(risk="medium")
    assert OP_POLICY["run_workflow.start"] == ToolPolicy(
        risk="medium", quota_check=True, boundary_check=True, background="auto",
    )
    assert OP_POLICY["run_workflow.cancel"] == ToolPolicy(risk="medium")
    # Tool level: everything edit_workflow does apart from registered ops is low.
    assert policy_for("edit_workflow").risk == "low"


# ── (tool, op): approving one op is not approving another ────────────────────


def test_editing_params_is_low_but_deleting_a_step_is_not() -> None:
    params = {"ops": [{"op": "set_params", "step_id": "a", "params": {}}]}
    remove = {"ops": [{"op": "remove_step", "step_id": "a"}]}

    assert decide("edit_workflow", params, _state("interactive"), workspace_root=None).behavior == "allow"
    d = decide("edit_workflow", remove, _state("interactive"), workspace_root=None)
    assert d.behavior == "ask"
    assert d.category == "op:edit_workflow.remove_step"
    assert decide("edit_workflow", remove, _state("auto"), workspace_root=None).behavior == "allow"


def test_approving_set_params_does_not_approve_remove_step() -> None:
    """The point of keying approval on the op: a standing yes to editing
    parameters must not silently authorise deleting a step in interactive mode."""
    after_params = _state("interactive", approved=("tool:edit_workflow",))
    d = decide("edit_workflow", {"ops": [{"op": "remove_step", "step_id": "a"}]},
               after_params, workspace_root=None)
    assert d.behavior == "ask"

    approved = _state("interactive", approved=("op:edit_workflow.remove_step",))
    d = decide("edit_workflow", {"ops": [{"op": "remove_step", "step_id": "a"}]},
               approved, workspace_root=None)
    assert d.behavior == "allow"


def test_a_batch_is_judged_by_its_riskiest_op() -> None:
    """Ops apply as one batch, so a riskier op hidden among edits still decides the category."""
    mixed = {"ops": [
        {"op": "add_step", "tool": "msconvert"},
        {"op": "remove_step", "step_id": "a"},
        {"op": "set_params", "step_id": "b", "params": {}},
    ]}
    d = decide("edit_workflow", mixed, _state("interactive"), workspace_root=None)
    assert d.behavior == "ask"
    assert d.category == "op:edit_workflow.remove_step"


def test_running_checks_the_quota_but_cancelling_does_not() -> None:
    facts = PermissionFacts(active_job_count=MAX_ACTIVE_JOBS)
    d = decide("run_workflow", {"action": "start"}, _state("auto"), workspace_root=None, facts=facts)
    assert d.behavior == "ask"
    assert d.category == "quota:active_jobs"
    # Stopping work never needs quota — refusing it when busy is backwards.
    d = decide("run_workflow", {"action": "cancel"}, _state("auto"), workspace_root=None, facts=facts)
    assert d.behavior == "allow"


def test_starting_asks_everywhere_but_cancelling_does_not() -> None:
    """In interactive mode both start and cancel ask; in auto mode both medium ops allow below quota."""
    for action, category in (("start", "op:run_workflow.start"),
                             ("cancel", "op:run_workflow.cancel")):
        d = decide("run_workflow", {"action": action}, _state("interactive"),
                   workspace_root=None)
        assert d.behavior == "ask", action
        assert d.category == category
    assert decide("run_workflow", {"action": "start"}, _state("auto"),
                  workspace_root=None).behavior == "allow"
    assert decide("run_workflow", {"action": "cancel"}, _state("auto"),
                  workspace_root=None).behavior == "allow"


# ── the approval cards ───────────────────────────────────────────────────────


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


async def _library_tab(adapter: AgentAdapter) -> str:
    """A search whose database the whole-graph library scan will override."""
    env = await _edit(adapter, [
        {"op": "add_step", "step_id": "db", "tool": "philosopher-database"},
        {"op": "add_step", "step_id": "convert", "tool": "msconvert"},
        {"op": "add_step", "step_id": "search", "tool": "msfragger-closed",
         "params": {"database_path": "/plain/target.fasta"}},
        {"op": "connect", "from": "convert", "to": "search"},
    ])
    assert env["ok"] is True, env
    return env["data"]["tab_id"]


async def _completed(adapter: AgentAdapter, tab_id: str, step_id: str,
                     tool: str, outputs: list[str]) -> None:
    """Record a finished run of one step on this tab — what a scoped run
    reuses instead of re-running (dag_plan.plan_scope)."""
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


@pytest.mark.asyncio
async def test_the_edit_card_shows_the_change_and_the_preflight(
    adapter: AgentAdapter,
) -> None:
    from topdown_agent.agent.approval import build_edit_workflow_approval

    tab_id = await _library_tab(adapter)
    args = {"tab_id": tab_id, "ops": [{"op": "remove_step", "step_id": "convert"}]}
    pending, err = await build_edit_workflow_approval(adapter, args, TID, "tc-1")

    assert err is None
    assert pending["action"] == "edit_workflow"
    assert pending["tool_names"] == ["edit_workflow"]
    edit = pending["workflow_edit"]
    # what this call changes
    assert [o["op"] for o in edit["ops"]] == ["remove_step"]
    assert "convert" in edit["before"]["steps"]
    assert "convert" not in edit["after"]["steps"]
    # …and what the graph would then do: the three preflight facts
    pre = edit["preflight"]
    for key in ("bindings", "overrides", "execution_plan"):
        assert key in pre, key
    assert any(o["param"] == "database_path" for o in pre["overrides"]), pre["overrides"]
    assert any(d["from"] == "db" and d["to"] == "search"
               for d in pre["execution_plan"]["implicit_dependencies"])


@pytest.mark.asyncio
async def test_the_edit_card_preview_writes_nothing(adapter: AgentAdapter) -> None:
    """Building the card must not apply the ops — the user has not said yes."""
    from topdown_agent.agent.approval import build_edit_workflow_approval

    tab_id = await _library_tab(adapter)
    before = await adapter._jm._store.get_graph_doc(TID)
    await build_edit_workflow_approval(
        adapter, {"tab_id": tab_id, "ops": [{"op": "remove_step", "step_id": "convert"}]},
        TID, "tc-1",
    )
    after = await adapter._jm._store.get_graph_doc(TID)
    assert after["tabs"] == before["tabs"]


@pytest.mark.asyncio
async def test_a_bad_op_answers_the_call_instead_of_opening_a_card(
    adapter: AgentAdapter,
) -> None:
    from topdown_agent.agent.approval import build_edit_workflow_approval

    tab_id = await _library_tab(adapter)
    pending, err = await build_edit_workflow_approval(
        adapter, {"tab_id": tab_id, "ops": [{"op": "remove_step", "step_id": "ghost"}]},
        TID, "tc-1",
    )
    assert pending is None
    # 自 M2 §3.2 起预检失败回的是信封 dict，由 tools 节点统一变成 ToolMessage
    assert err is not None
    assert err["error_code"] == "VALIDATION_FAILED"
    assert "ghost" in str(err["data"]["errors"])


@pytest.mark.asyncio
async def test_the_run_card_lists_the_steps_that_would_run(
    adapter: AgentAdapter,
) -> None:
    from topdown_agent.agent.approval import build_run_workflow_approval

    tab_id = await _library_tab(adapter)
    # Running one step of a chain resumes it: its upstreams — the drawn edge
    # from convert, and the library scan's implicit db → search — have to have
    # products to reuse, or the run cannot start and no card is drawn.
    await _completed(adapter, tab_id, "convert", "msconvert", ["/out/x.mzML"])
    await _completed(adapter, tab_id, "db", "philosopher-database",
                     ["/out/decoys.fasta"])
    pending, err = await build_run_workflow_approval(
        adapter, {"action": "start", "tab_id": tab_id, "scope": "single",
                  "step_id": "search"}, TID, "tc-2",
    )
    assert err is None, err
    assert pending["action"] == "run_workflow"
    runner = pending["runner"]
    assert [s["id"] for s in runner["steps"]] == ["search"]
    assert runner["scope"] == "single"
    assert runner["target_step_id"] == "search"
    assert "execution_plan" in runner


@pytest.mark.asyncio
async def test_the_cancel_card_says_what_is_being_stopped(
    adapter: AgentAdapter,
) -> None:
    from topdown_agent.agent.approval import build_run_workflow_approval

    pending, err = await build_run_workflow_approval(
        adapter, {"action": "cancel", "target": "job_group", "id": "grp-9"},
        TID, "tc-3",
    )
    assert err is None, err
    # Its own action: under "run_workflow" the frontend drew it as a run card (P12).
    assert pending["action"] == "cancel_workflow"
    assert pending["tool_names"] == ["run_workflow"]
    assert pending["cancel_target"] == {"target": "job_group", "id": "grp-9"}
    assert "runner" not in pending


@pytest.mark.asyncio
async def test_a_new_tab_card_does_not_name_an_id_the_edit_will_not_write(
    adapter: AgentAdapter,
) -> None:
    """D6: without tab_id the edit opens a new tab whose id is minted when the
    approved call runs. The card used to show the id its preview drew
    (tab_62d28760) while the edit landed on another (tab_4e8e3338)."""
    from topdown_agent.agent.approval import build_edit_workflow_approval

    args = {"ops": [{"op": "add_step", "step_id": "convert", "tool": "msconvert"},
                    {"op": "remove_step", "step_id": "convert"},
                    {"op": "add_step", "step_id": "convert", "tool": "msconvert"}]}
    pending, err = await build_edit_workflow_approval(adapter, args, TID, "tc-1")
    assert err is None, err
    card = pending["workflow_edit"]
    assert card["new_tab"] is True
    assert card["tab_id"] is None

    env = await _edit(adapter, args["ops"])
    assert env["ok"] is True, env
    written = env["data"]["tab_id"]
    doc = await adapter._jm._store.get_graph_doc(TID)
    assert written in [t["tab_id"] for t in doc["tabs"]]
    assert card["tab_id"] in (None, written)


@pytest.mark.asyncio
async def test_an_existing_tab_card_names_the_tab_the_edit_writes(
    adapter: AgentAdapter,
) -> None:
    from topdown_agent.agent.approval import build_edit_workflow_approval

    tab_id = await _library_tab(adapter)
    ops = [{"op": "remove_step", "step_id": "convert"}]
    pending, err = await build_edit_workflow_approval(
        adapter, {"tab_id": tab_id, "ops": ops}, TID, "tc-1")
    assert err is None, err
    assert pending["workflow_edit"]["new_tab"] is False
    env = await _edit(adapter, ops, tab_id)
    assert env["ok"] is True, env
    assert pending["workflow_edit"]["tab_id"] == env["data"]["tab_id"] == tab_id
