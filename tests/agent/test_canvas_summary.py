"""C1' canvas 摘要渲染（注入给 agent 的 tab 现状块）。"""
from __future__ import annotations


from topdown_agent.agent.canvas_summary import pick_active_tab, render_canvas_summary

TAB = {
    "tab_id": "t1",
    "title": "closed-search #1",
    "origin": "user",
    "steps": [
        {"step_id": "convert1", "tool": "msconvert", "params": {"a": 1, "b": 2}},
        {"step_id": "search1", "tool": "msfragger-closed", "params": {}},
        {"step_id": "booster1", "tool": "msbooster", "params": {"ram_gb": 16, "threads": 8, "use_rt": True}},
        {"step_id": "rescore1", "tool": "percolator", "params": {}},
    ],
    "edges": [
        {"from": "convert1", "to": "search1"},
        {"from": "search1", "to": "booster1"},
        {"from": "booster1", "to": "rescore1"},
    ],
    "selection": ["booster1"],
}


def test_empty_tab_renders_nothing() -> None:
    assert render_canvas_summary({"steps": [], "edges": []}) == ""


def test_header_counts_selection() -> None:
    out = render_canvas_summary(TAB)
    assert '## Canvas: bottom-up · tab "closed-search #1" [tab_id=t1] (origin=user, active)' in out
    assert "4 steps · 3 edges · selected: booster1" in out


def test_node_lines_with_flags() -> None:
    out = render_canvas_summary(TAB)
    assert "- convert1: tool=msconvert, params=2" in out
    assert "- booster1: tool=msbooster, params=3, selected" in out
    # the count stays; the values that are not the tool's default are listed with their source
    assert "- booster1: ram_gb=16 (user)" in out
    assert "- convert1: a=1 (user), b=2 (user)" in out    # keys the tool does not know are shown as given


def test_explicit_edge_list() -> None:
    out = render_canvas_summary(TAB)
    assert "- convert1 → search1" in out
    assert "- search1 → booster1" in out
    assert "- booster1 → rescore1" in out


def test_valid_next_only_for_sink_nodes() -> None:
    out = render_canvas_summary(TAB)
    # rescore1 has no out-edge → suggests its allowed downstream tools
    assert "rescore1 (percolator): → percolator-to-pepxml" in out
    # convert1 has an out-edge → not listed in Valid next
    assert "convert1 (msconvert):" not in out


def test_valid_next_philosopher_report_matches_exact_line() -> None:
    tab = {
        "tab_id": "t-rep",
        "title": "report-only",
        "origin": "user",
        "steps": [{"step_id": "report1", "tool": "philosopher-report", "params": {}}],
        "edges": [],
        "selection": [],
    }
    out = render_canvas_summary(tab, panel="bottom-up")
    assert "### Valid next (per connection rules)" in out
    assert (
        "- report1 (philosopher-report): → abacus, easypqp, freequant, ionquant, "
        "labelquant, opair, ptmshepherd"
    ) in out.splitlines()


def test_pick_active_tab() -> None:
    snap = {"tabs": [{"tab_id": "a"}, {"tab_id": "b"}], "active_tab_id": "b"}
    assert pick_active_tab(snap)["tab_id"] == "b"
    assert pick_active_tab({"tabs": [{"tab_id": "a"}]})["tab_id"] == "a"  # fallback first
    assert pick_active_tab(None) is None
    assert pick_active_tab({"tabs": []}) is None
