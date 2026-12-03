"""Permissions decide on (tool, op), not only on the tool (design §13.3)."""
from __future__ import annotations

import pytest

from topdown_agent.agent import tool_registry
from topdown_agent.agent.permissions import MAX_ACTIVE_JOBS, PermissionFacts, decide
from topdown_agent.agent.tool_registry import ToolPolicy


def _state(mode: str = "interactive", approved: tuple[str, ...] = ()) -> dict:
    return {"approval_mode": mode,
            "approved_categories": list(approved), "elevated_paths": []}


@pytest.fixture
def demo_ctl(monkeypatch: pytest.MonkeyPatch) -> None:
    """A tool whose ops differ in risk; the tool-level entry is the most lenient."""
    monkeypatch.setitem(tool_registry.TOOL_POLICY, "demo_ctl", ToolPolicy(risk="low"))
    monkeypatch.setitem(tool_registry.OP_POLICY, "demo_ctl.pause", ToolPolicy(risk="medium"))
    monkeypatch.setitem(tool_registry.OP_POLICY, "demo_ctl.abort", ToolPolicy(risk="high"))
    monkeypatch.setitem(tool_registry.OP_POLICY, "demo_ctl.resume",
                        ToolPolicy(risk="low", quota_check=True))


def test_an_op_level_policy_sets_the_risk(demo_ctl: None) -> None:
    d = decide("demo_ctl", {"action": "abort"}, _state("auto"), workspace_root=None)
    assert d.behavior == "ask" and d.category == "op:demo_ctl.abort"
    d = decide("demo_ctl", {"op": "abort"}, _state("auto"), workspace_root=None)
    assert d.behavior == "ask" and d.category == "op:demo_ctl.abort"


def test_an_unregistered_op_falls_back_to_the_tool(demo_ctl: None) -> None:
    for args in ({"action": "bogus"}, {}):
        d = decide("demo_ctl", args, _state("interactive"), workspace_root=None)
        assert d.behavior == "allow" and d.category == "tool:demo_ctl"


def test_approving_one_op_does_not_approve_another(demo_ctl: None) -> None:
    approved = ("op:demo_ctl.pause",)
    d = decide("demo_ctl", {"action": "pause"}, _state(approved=approved), workspace_root=None)
    assert d.behavior == "allow"
    d = decide("demo_ctl", {"action": "abort"}, _state(approved=approved), workspace_root=None)
    assert d.behavior == "ask" and d.category == "op:demo_ctl.abort"
    # Approving the tool as a whole is not approving its risky op either.
    d = decide("demo_ctl", {"action": "abort"}, _state(approved=("tool:demo_ctl",)),
               workspace_root=None)
    assert d.behavior == "ask"


def test_the_sweep_ops_are_gated_like_the_tools_they_replace() -> None:
    """control_autosearch(abort) waits for approval in interactive mode as abort_sweep_run
    did, and approving control_autosearch.pause is not approving control_autosearch.abort."""
    abort = {"run_id": "r", "action": "abort"}
    d = decide("control_autosearch", abort, _state(), workspace_root=None)
    assert d.behavior == "ask" and d.category == "op:control_autosearch.abort"
    approved = ("op:control_autosearch.pause",)
    d = decide("control_autosearch", {"run_id": "r", "action": "pause"}, _state(approved=approved),
               workspace_root=None)
    assert d.behavior == "allow"
    d = decide("control_autosearch", abort, _state(approved=approved), workspace_root=None)
    assert d.behavior == "ask" and d.category == "op:control_autosearch.abort"
    # medium, like abort_sweep_run: auto mode lets it through
    assert decide("control_autosearch", abort, _state("auto"), workspace_root=None).behavior == "allow"
    d = decide("manage_autosearch", {"run_id": "r", "action": "delete"}, _state("auto"),
               workspace_root=None)
    assert d.behavior == "ask" and d.category == "op:manage_autosearch.delete"


def test_hardline_checks_read_the_op_policy(demo_ctl: None) -> None:
    facts = PermissionFacts(active_job_count=MAX_ACTIVE_JOBS)
    d = decide("demo_ctl", {"action": "resume"}, _state("auto"), workspace_root=None, facts=facts)
    assert d.behavior == "ask" and d.category == "quota:active_jobs"
    d = decide("demo_ctl", {"action": "pause"}, _state("auto"), workspace_root=None, facts=facts)
    assert d.behavior == "allow"


def test_is_read_only_reads_the_registry(demo_ctl: None) -> None:
    """断路器与并行门问的是同一个函数，不是各自的一份名单。"""
    from topdown_agent.agent.permissions import is_read_only
    assert is_read_only("list_directory", {}) is True
    assert is_read_only("read_file", {"file_path": "a.txt"}) is True
    assert is_read_only("write_file", {"file_path": "a.txt"}) is False
    # 未登记的工具不是只读的
    assert is_read_only("nope", {}) is False
    # op 级：整条策略取 OP_POLICY，read_only 也一样
    assert is_read_only("control_autosearch", {}) is False
    assert is_read_only("control_autosearch", {"action": "abort"}) is False


def test_an_op_level_policy_replaces_the_whole_tool_policy(demo_ctl: None) -> None:
    """登记 op 时整条策略（含 read_only）都取 OP_POLICY，不是只取 risk。"""
    from topdown_agent.agent.permissions import _effective_policy
    from topdown_agent.agent import tool_registry
    tool_registry.TOOL_POLICY["demo_ro"] = ToolPolicy(risk="low", read_only=True)
    tool_registry.OP_POLICY["demo_ro.write"] = ToolPolicy(risk="medium")
    try:
        key, pol = _effective_policy("demo_ro", {"action": "write"})
        assert key == "demo_ro.write"
        assert pol == ToolPolicy(risk="medium")      # read_only 跟着整条被替换成 False
        key, pol = _effective_policy("demo_ro", {})
        assert key == "demo_ro" and pol.read_only is True
    finally:
        del tool_registry.TOOL_POLICY["demo_ro"]
        del tool_registry.OP_POLICY["demo_ro.write"]
