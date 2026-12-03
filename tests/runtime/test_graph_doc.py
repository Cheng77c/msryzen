"""graph_doc v3 pure functions (track A5, Task 1)."""
from __future__ import annotations

import copy

import pytest

from topdown_agent.runtime.dag_normaliser import normalise_draft_dag
from topdown_agent.runtime.graph_doc import (
    GraphDocError,
    empty_doc,
    from_draft_nodes,
    from_panel_snapshots,
    legacy_panel_view,
    panel_view,
    replace_panel,
    validate,
)

_TS = ("created_at", "updated_at")

V1 = {
    "panel": "top-down",
    "steps": [{"step_id": "a", "tool": "msconvert"}],
    "edges": [],
    "selection": ["a"],
    "source": "agent",
}


def _v2(tab_ids: list[str], *, active: str | None = None, source: str = "user") -> dict:
    return {
        "schema_version": 2,
        "active_tab_id": active or tab_ids[0],
        "tabs": [
            {
                "tab_id": t, "title": t, "origin": "user",
                "created_at": "2026-09-01T00:00:00Z",
                "updated_at": "2026-09-01T00:00:00Z",
                # pinned_run / raw_paths ride along untouched (no new semantics)
                "steps": [{"step_id": f"{t}-s", "tool": "msconvert", "pinned_run": "r1"}],
                "edges": [], "positions": {f"{t}-s": {"x": 1, "y": 2}},
                "runs": [], "selection": [], "raw_paths": ["/d/x.raw"],
            }
            for t in tab_ids
        ],
        "source": source,
        "updated_at": "2026-09-01T00:00:00Z",
    }


def _strip(tabs: list[dict], *keys: str) -> list[dict]:
    return [{k: v for k, v in t.items() if k not in keys} for t in tabs]


def test_v2_round_trip_matches_normaliser() -> None:
    raw = _v2(["tab-1", "tab-2"], active="tab-2", source="agent")
    view = panel_view(replace_panel(empty_doc(), "bottom-up", raw), "bottom-up")
    want = normalise_draft_dag(copy.deepcopy(raw))
    assert view["schema_version"] == 2
    assert _strip(view["tabs"], *_TS) == _strip(want["tabs"], *_TS)
    assert view["active_tab_id"] == want["active_tab_id"] == "tab-2"
    assert view["source"] == want["source"] == "agent"


def test_v1_round_trip_matches_normaliser() -> None:
    view = panel_view(replace_panel(empty_doc(), "top-down", V1), "top-down")
    want = normalise_draft_dag(copy.deepcopy(V1))
    # v1 has no tab id — the normaliser mints a random one on every call.
    assert _strip(view["tabs"], "tab_id", *_TS) == _strip(want["tabs"], "tab_id", *_TS)
    assert view["active_tab_id"] == view["tabs"][0]["tab_id"]
    assert view["source"] == want["source"] == "agent"


def test_same_tab_id_in_both_panels_does_not_collide() -> None:
    doc = replace_panel(empty_doc(), "top-down", _v2(["tab-1"], source="user"))
    doc = replace_panel(doc, "bottom-up", _v2(["tab-1"], source="agent"))
    validate(doc)
    assert sorted((t["panel"], t["tab_id"]) for t in doc["tabs"]) == [
        ("bottom-up", "tab-1"), ("top-down", "tab-1"),
    ]
    assert panel_view(doc, "top-down")["source"] == "user"
    assert panel_view(doc, "bottom-up")["source"] == "agent"


def test_replacing_one_panel_leaves_the_other_alone() -> None:
    doc = replace_panel(empty_doc(), "top-down", V1)
    doc = replace_panel(doc, "bottom-up", _v2(["tab-a"]))
    td_before = panel_view(doc, "top-down")

    doc = replace_panel(doc, "bottom-up", _v2(["tab-b", "tab-c"]))
    assert [t["tab_id"] for t in panel_view(doc, "bottom-up")["tabs"]] == ["tab-b", "tab-c"]
    assert panel_view(doc, "top-down") == td_before

    doc = replace_panel(doc, "bottom-up", None)
    assert panel_view(doc, "bottom-up") is None
    assert panel_view(doc, "top-down") == td_before


def test_panel_view_is_none_for_a_panel_without_tabs() -> None:
    assert panel_view(empty_doc(), "top-down") is None


def test_replace_panel_does_not_mutate_its_inputs() -> None:
    raw, doc = _v2(["tab-1"]), empty_doc()
    raw_before, doc_before = copy.deepcopy(raw), copy.deepcopy(doc)
    replace_panel(doc, "bottom-up", raw)
    assert raw == raw_before and doc == doc_before


def _with_tabs(*tabs: dict) -> dict:
    return {**empty_doc(), "tabs": list(tabs)}


@pytest.mark.parametrize("doc", [
    _with_tabs({"tab_id": "t", "panel": "top-down"}, {"tab_id": "t", "panel": "top-down"}),
    _with_tabs({"tab_id": "t", "panel": "middle"}),
    _with_tabs({"panel": "top-down"}),
    {**empty_doc(), "schema_version": 2},
    {**empty_doc(), "tabs": {}},
], ids=["duplicate-key", "bad-panel", "no-tab-id", "wrong-version", "tabs-not-list"])
def test_validate_rejects(doc: dict) -> None:
    with pytest.raises(GraphDocError):
        validate(doc)


def test_legacy_view_keeps_the_shape_each_panel_was_written_in() -> None:
    doc = replace_panel(empty_doc(), "top-down", V1)
    doc = replace_panel(doc, "bottom-up", _v2(["tab-1"]))
    td = legacy_panel_view(doc, "top-down")
    assert "schema_version" not in td
    assert td["panel"] == "top-down"
    assert td["steps"] == V1["steps"] and td["selection"] == ["a"]
    assert td["source"] == "agent" and td["updated_at"]
    assert legacy_panel_view(doc, "bottom-up") == panel_view(doc, "bottom-up")


def test_from_panel_snapshots_merges_both_panels() -> None:
    td = {**V1, "updated_at": "2026-09-01T00:00:00Z"}
    bu = {**_v2(["tab-1"]), "updated_at": "2026-09-05T00:00:00Z"}
    doc = from_panel_snapshots({"top-down": td, "bottom-up": bu})
    validate(doc)
    assert doc["updated_at"] == "2026-09-05T00:00:00Z"
    assert panel_view(doc, "top-down")["updated_at"] == "2026-09-01T00:00:00Z"
    assert panel_view(doc, "bottom-up")["tabs"][0]["tab_id"] == "tab-1"
    assert from_panel_snapshots({"top-down": None, "bottom-up": None})["tabs"] == []


# ── from_draft_nodes: TD DRAFT nodes → one top-down tab (C2b Task 5) ─────────


def _draft(node_id: str, tool: str, *parents: str, params: dict | None = None) -> dict:
    return {
        "node_id": node_id,
        "tool": tool,
        "params": params or {},
        "parent_node_ids": list(parents),
        "submitted_at": f"2026-09-01T00:00:0{len(parents)}Z",
    }


def test_from_draft_nodes_turns_a_parent_child_pair_into_one_two_step_tab() -> None:
    parent = _draft("aaaaaaaa1111", "msconvert")
    child = _draft("bbbbbbbb2222", "topfd", "aaaaaaaa1111")

    tab = from_draft_nodes([child, parent])  # input order must not matter

    assert tab["panel"] == "top-down"
    assert tab["title"] == "TD 草稿"
    assert tab["origin"] == "td-draft-migration"
    assert [s["step_id"] for s in tab["steps"]] == ["aaaaaaaa", "bbbbbbbb"]
    assert [s["tool"] for s in tab["steps"]] == ["msconvert", "topfd"]
    assert tab["edges"] == [{"from": "aaaaaaaa", "to": "bbbbbbbb"}]
    assert tab["positions"] == {}
    validate({**empty_doc(), "tabs": [tab]})


def test_from_draft_nodes_drops_edges_to_parents_outside_the_set() -> None:
    """The real DB's only draft hangs off a COMPLETED msconvert. That parent is
    not a draft and is not migrated, so the step becomes a root of the new tab
    rather than carrying an edge to a step that does not exist."""
    tab = from_draft_nodes([_draft("cccccccc3333", "topfd", "not-a-draft")])

    assert tab["edges"] == []
    assert [s["step_id"] for s in tab["steps"]] == ["cccccccc"]


def test_from_draft_nodes_keeps_step_ids_unique_when_prefixes_collide() -> None:
    """Two node ids sharing their first 8 characters must not collapse into one
    step — that would silently drop a draft."""
    tab = from_draft_nodes([_draft("abcdefgh-1", "msconvert"), _draft("abcdefgh-2", "topfd")])

    assert len({s["step_id"] for s in tab["steps"]}) == 2


def test_from_draft_nodes_copies_params_verbatim() -> None:
    tab = from_draft_nodes([_draft("dddddddd4444", "topfd", params={"max_charge": 30})])

    assert tab["steps"][0]["params"] == {"max_charge": 30}


def test_from_draft_nodes_reads_the_singular_parent_field_too() -> None:
    """`nodes.parent_node_id` is the column every row has; `parent_node_ids` is
    the multi-parent JSON added later. Either has to link the steps up."""
    tab = from_draft_nodes([
        {"node_id": "eeeeeeee1", "tool": "msconvert", "params": {}},
        {"node_id": "ffffffff2", "tool": "topfd", "params": {},
         "parent_node_id": "eeeeeeee1"},
    ])

    assert tab["edges"] == [{"from": "eeeeeeee", "to": "ffffffff"}]


def test_agent_tab_id_and_title_by_survive_a_panel_replace() -> None:
    """The workbench-tabs rules ride on `agent_tab_id` (document) and `title_by`
    (tab); a panel rewrite from a v2 snapshot must not drop either."""
    doc = {**empty_doc(), "agent_tab_id": "tab-a"}
    snap = _v2(["tab-a"])
    snap["tabs"][0]["title_by"] = "user"
    out = replace_panel(doc, "bottom-up", snap)
    validate(out)
    assert out["agent_tab_id"] == "tab-a"
    assert out["tabs"][0]["title_by"] == "user"
    assert panel_view(out, "bottom-up")["tabs"][0]["title_by"] == "user"
