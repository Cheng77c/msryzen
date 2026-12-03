"""edit_workflow's preflight names steps that would do the same work."""
from topdown_agent.agent.tools.edit_workflow import _identical_steps


def test_identical_steps_are_named_and_different_ones_are_not():
    tab = {"steps": [
        {"step_id": "fd1", "tool": "flashdeconv", "params": {"threads": 32}},
        {"step_id": "fd2", "tool": "flashdeconv", "params": {"threads": 32}},
        {"step_id": "fd3", "tool": "flashdeconv", "params": {"threads": 8}},
        {"step_id": "tp1", "tool": "toppic", "params": {}},
        {"step_id": "tp2", "tool": "toppic", "params": {}},
    ], "edges": [{"from": "fd1", "to": "tp1"}, {"from": "fd3", "to": "tp2"}]}
    warnings = _identical_steps(tab)
    assert len(warnings) == 1 and warnings[0]["code"] == "IDENTICAL_STEPS"
    assert "fd1, fd2" in warnings[0]["message"]


def test_steps_mapped_over_different_producers_are_not_identical():
    tab = {"steps": [
        {"step_id": "a", "tool": "x", "params": {}, "map_over": "p1"},
        {"step_id": "b", "tool": "x", "params": {}, "map_over": "p2"},
    ], "edges": []}
    assert _identical_steps(tab) == []
