"""Tests for the v1 ⇄ v2 draft_dag snapshot normaliser.

Spec: docs/design/bottom-up-multi-tab-x6.md §2.3.
"""
from __future__ import annotations

from topdown_agent.api.dag_normaliser import (
    append_tab,
    flatten_to_v1,
    make_empty_tab,
    make_tab,
    make_v2_snapshot,
    normalise_draft_dag,
)


# ── v1 → v2 ──────────────────────────────────────────────────────────────────


class TestNormaliseV1ToV2:
    def test_none_passes_through(self) -> None:
        assert normalise_draft_dag(None) is None

    def test_v1_user_draft_becomes_single_user_tab(self) -> None:
        v1 = {
            "panel": "bottom-up",
            "steps": [{"step_id": "a", "tool": "msconvert"}],
            "edges": [{"from": "a", "to": "b"}],
            "selection": ["a"],
            "source": "user",
            "updated_at": "2026-05-17T10:00:00Z",
        }
        v2 = normalise_draft_dag(v1)
        assert v2 is not None
        assert v2["schema_version"] == 2
        assert v2["source"] == "user"
        assert v2["updated_at"] == "2026-05-17T10:00:00Z"
        assert len(v2["tabs"]) == 1
        tab = v2["tabs"][0]
        assert tab["title"] == "Untitled-1"
        assert tab["origin"] == "user"
        assert tab["steps"] == v1["steps"]
        assert tab["edges"] == v1["edges"]
        assert tab["selection"] == ["a"]
        assert tab["positions"] == {}
        assert tab["runs"] == []
        assert "recovery_info" not in tab
        assert v2["active_tab_id"] == tab["tab_id"]

    def test_v2_passes_through_unchanged(self) -> None:
        v2 = {
            "schema_version": 2,
            "active_tab_id": "tab_xyz",
            "tabs": [
                {
                    "tab_id": "tab_xyz",
                    "title": "fp-msfragger",
                    "origin": "template:fp-msfragger",
                    "created_at": "2026-05-18T09:00:00Z",
                    "updated_at": "2026-05-18T09:30:00Z",
                    "steps": [{"step_id": "search"}],
                    "edges": [],
                    "positions": {"search": {"x": 100, "y": 50}},
                    "runs": [],
                    "selection": [],
                }
            ],
            "source": "user",
            "updated_at": "2026-05-18T09:30:00Z",
        }
        normalised = normalise_draft_dag(v2)
        assert normalised is v2

    def test_v1_missing_fields_get_defaults(self) -> None:
        v1 = {"steps": [], "edges": []}  # minimal viable v1
        v2 = normalise_draft_dag(v1)
        assert v2 is not None
        tab = v2["tabs"][0]
        assert tab["selection"] == []
        assert tab["positions"] == {}
        assert v2["source"] == "user"  # default

    def test_v1_to_v2_roundtrip_preserves_semantics(self) -> None:
        """A v1 row normalised to v2 contains all original information."""
        v1 = {
            "panel": "bottom-up",
            "steps": [{"step_id": "s1", "tool": "x", "params": {"a": 1}}],
            "edges": [{"from": "s1", "to": "s2"}],
            "selection": ["s1"],
            "source": "agent",
            "updated_at": "2026-05-17T10:00:00Z",
        }
        v2 = normalise_draft_dag(v1)
        assert v2 is not None
        tab = v2["tabs"][0]
        # All original (steps, edges, selection, source) recoverable
        assert tab["steps"] == v1["steps"]
        assert tab["edges"] == v1["edges"]
        assert tab["selection"] == v1["selection"]
        assert v2["source"] == v1["source"]


# ── make_v2_snapshot / make_tab / append_tab helpers ─────────────────────────


class TestSnapshotHelpers:
    def test_make_empty_tab_defaults(self) -> None:
        tab = make_empty_tab("Untitled-1")
        assert tab["title"] == "Untitled-1"
        assert tab["origin"] == "user"
        assert tab["steps"] == []
        assert tab["edges"] == []
        assert tab["positions"] == {}
        assert tab["runs"] == []
        assert tab["tab_id"].startswith("tab_")

    def test_make_v2_snapshot_from_empty_tab_list_creates_default(self) -> None:
        snap = make_v2_snapshot(tabs=[])
        assert snap["schema_version"] == 2
        assert len(snap["tabs"]) == 1
        assert snap["tabs"][0]["title"] == "Untitled-1"
        assert snap["active_tab_id"] == snap["tabs"][0]["tab_id"]

    def test_make_v2_snapshot_active_falls_back_when_invalid(self) -> None:
        t = make_empty_tab("t1")
        snap = make_v2_snapshot(tabs=[t], active_tab_id="nonexistent")
        assert snap["active_tab_id"] == t["tab_id"]

    def test_append_tab_activates_by_default(self) -> None:
        snap = make_v2_snapshot(tabs=[make_empty_tab("t1")])
        before = snap["active_tab_id"]
        new_tab = make_tab(
            title="agent-suggestion",
            origin="agent",
            steps=[{"step_id": "x"}],
            edges=[],
        )
        snap2 = append_tab(snap, new_tab)
        assert len(snap2["tabs"]) == 2
        assert snap2["active_tab_id"] == new_tab["tab_id"]
        assert snap2["active_tab_id"] != before

    def test_append_tab_without_activation(self) -> None:
        snap = make_v2_snapshot(tabs=[make_empty_tab("t1")])
        before = snap["active_tab_id"]
        new_tab = make_tab(
            title="agent-suggestion", origin="agent",
            steps=[], edges=[],
        )
        snap2 = append_tab(snap, new_tab, activate=False)
        assert snap2["active_tab_id"] == before


# ── v2 → v1 (legacy flatten) ─────────────────────────────────────────────────


class TestFlattenToV1:
    def test_none_passes(self) -> None:
        assert flatten_to_v1(None) is None

    def test_v1_passes_through(self) -> None:
        v1 = {
            "panel": "bottom-up", "steps": [], "edges": [],
            "selection": [], "source": "user",
            "updated_at": "2026-05-17T10:00:00Z",
        }
        assert flatten_to_v1(v1) is v1

    def test_v2_projects_active_tab(self) -> None:
        t1 = make_tab(
            title="other", origin="user",
            steps=[{"step_id": "x"}], edges=[],
        )
        t2 = make_tab(
            title="active", origin="user",
            steps=[{"step_id": "main"}], edges=[{"from": "main", "to": "z"}],
            selection=["main"],
        )
        snap = make_v2_snapshot(tabs=[t1, t2], active_tab_id=t2["tab_id"])
        flat = flatten_to_v1(snap)
        assert flat is not None
        assert flat["steps"] == [{"step_id": "main"}]
        assert flat["edges"] == [{"from": "main", "to": "z"}]
        assert flat["selection"] == ["main"]
        assert flat["panel"] == "bottom-up"

    def test_v2_missing_active_falls_back_to_first(self) -> None:
        t = make_tab(title="only", origin="user", steps=[], edges=[])
        snap = make_v2_snapshot(tabs=[t])
        # corrupt active_tab_id
        snap["active_tab_id"] = "ghost"
        flat = flatten_to_v1(snap)
        assert flat is not None
        # falls back to first tab
        assert flat["steps"] == []
