"""Unit tests: NodeFact invariants + state machine (Tasks 6.1 & 6.2)."""
from __future__ import annotations

from typing import get_args

import pytest

from topdown_agent.runtime.models import (
    AgentContextBundle,
    FrozenNodeError,
    InputSpec,
    InputType,
    JobRef,
    LineageNodeSummary,
    LineageTree,
    NodeFact,
    RecoveryReport,
    TERMINAL_STATES,
    compute_params_fingerprint,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_node(
    node_id: str = "node-1",
    root_id: str = "root-1",
    parent_node_id: str | None = None,
    tool: str = "topfd",
    params: dict | None = None,
    status: str = "PENDING",
) -> NodeFact:
    return NodeFact(
        node_id=node_id,
        root_id=root_id,
        parent_node_id=parent_node_id,
        job_group_id=None,
        tool=tool,
        params=params or {"threads": 4},
        status=status,
    )


# ---------------------------------------------------------------------------
# Task 6.1 – NodeFact invariants
# ---------------------------------------------------------------------------

class TestNodeFactInvariants:
    def test_params_fingerprint_computed_on_init(self) -> None:
        params = {"threads": 4, "ms2_sn": 1.5}
        node = make_node(params=params)
        expected = compute_params_fingerprint(params)
        assert node.params_fingerprint == expected

    def test_params_fingerprint_is_deterministic(self) -> None:
        params = {"b": 2, "a": 1}
        n1 = make_node(params=params)
        n2 = make_node(params={"a": 1, "b": 2})
        assert n1.params_fingerprint == n2.params_fingerprint

    def test_params_fingerprint_differs_for_different_params(self) -> None:
        n1 = make_node(params={"threads": 4})
        n2 = make_node(params={"threads": 8})
        assert n1.params_fingerprint != n2.params_fingerprint

    def test_params_fingerprint_length(self) -> None:
        node = make_node(params={})
        assert len(node.params_fingerprint) == 16

    def test_assert_not_frozen_raises_when_frozen(self) -> None:
        from topdown_agent.runtime.models import _utcnow
        node = make_node()
        node.frozen_at = _utcnow()
        with pytest.raises(FrozenNodeError, match=node.node_id):
            node.assert_not_frozen()

    def test_assert_not_frozen_passes_when_not_frozen(self) -> None:
        node = make_node()
        assert node.frozen_at is None
        node.assert_not_frozen()  # must not raise

    def test_is_frozen_false_by_default(self) -> None:
        node = make_node()
        assert node.is_frozen() is False

    def test_is_frozen_true_when_frozen_at_set(self) -> None:
        from topdown_agent.runtime.models import _utcnow
        node = make_node()
        node.frozen_at = _utcnow()
        assert node.is_frozen() is True

    def test_to_summary_maps_fields(self) -> None:
        node = make_node(node_id="n1", root_id="r1", parent_node_id="p1", tool="msconvert")
        node.output_files = ["/out/f.mzML"]
        summary = node.to_summary()
        assert isinstance(summary, LineageNodeSummary)
        assert summary.node_id == "n1"
        assert summary.parent_node_id == "p1"
        assert summary.tool == "msconvert"
        assert summary.status == "PENDING"
        assert summary.output_files == ["/out/f.mzML"]
        assert summary.params_fingerprint == node.params_fingerprint

    def test_inputs_default_empty(self) -> None:
        node = make_node()
        assert node.inputs == []

    def test_output_files_default_empty(self) -> None:
        node = make_node()
        assert node.output_files == []


# ---------------------------------------------------------------------------
# InputSpec / InputType
# ---------------------------------------------------------------------------

class TestInputSpec:
    def test_frozen(self) -> None:
        spec = InputSpec(path="/f.raw", input_type=InputType.PRIMARY, name="spectrum")
        with pytest.raises(Exception):
            spec.path = "/other.raw"  # type: ignore[misc]

    def test_input_type_values(self) -> None:
        assert InputType.PRIMARY.value == "primary"
        assert InputType.AUXILIARY.value == "auxiliary"
        assert InputType.EXTERNAL.value == "external"

    def test_source_node_id_optional(self) -> None:
        spec = InputSpec(path="/f.mzML", input_type=InputType.PRIMARY, name="spectrum")
        assert spec.source_node_id is None
        assert spec.source_output_name is None
        assert spec.is_required is True


# ---------------------------------------------------------------------------
# Task 6.2 – State machine completeness
# ---------------------------------------------------------------------------

class TestStateMachine:
    def test_terminal_states_set(self) -> None:
        assert TERMINAL_STATES == frozenset(
            {"COMPLETED", "FAILED", "CANCELLED", "DATASET"}
        )

    def test_pending_not_terminal(self) -> None:
        assert "PENDING" not in TERMINAL_STATES

    def test_running_not_terminal(self) -> None:
        assert "RUNNING" not in TERMINAL_STATES

    def test_cancel_requested_not_terminal(self) -> None:
        assert "CANCEL_REQUESTED" not in TERMINAL_STATES

    def test_detached_not_in_node_status_or_terminal(self) -> None:
        from topdown_agent.runtime import models
        assert "DETACHED" not in get_args(models.NodeStatus)
        assert "DETACHED" not in TERMINAL_STATES
        assert not hasattr(models, "DetachedNodeError")

    def test_completed_is_terminal(self) -> None:
        assert "COMPLETED" in TERMINAL_STATES

    def test_failed_is_terminal(self) -> None:
        assert "FAILED" in TERMINAL_STATES

    def test_cancelled_is_terminal(self) -> None:
        assert "CANCELLED" in TERMINAL_STATES

    def test_frozen_node_rejects_update(self) -> None:
        """Once frozen, assert_not_frozen guards all writes."""
        from topdown_agent.runtime.models import _utcnow
        node = make_node(status="RUNNING")
        node.frozen_at = _utcnow()
        with pytest.raises(FrozenNodeError):
            node.assert_not_frozen()
        # status must be unchanged
        assert node.status == "RUNNING"


# ---------------------------------------------------------------------------
# JobRef / LineageTree / RecoveryReport
# ---------------------------------------------------------------------------

class TestSupportingModels:
    def test_jobref_frozen(self) -> None:
        ref = JobRef(
            job_id="j1",
            node_id="n1",
            root_id="r1",
            output_dir="/out",
            log_path=None,
            mode="job",
        )
        with pytest.raises(Exception):
            ref.job_id = "x"  # type: ignore[misc]

    def test_lineage_tree_default_nodes(self) -> None:
        tree = LineageTree(root_id="r1", root_input_path="/data/f.raw")
        assert tree.nodes == []

    def test_recovery_report_default_empty(self) -> None:
        report = RecoveryReport()
        assert not hasattr(report, "detached")
        assert report.force_failed == []
        assert report.lost == []
        assert report.recovered_completed == []


# ---------------------------------------------------------------------------
# Task 1 – NodeFact agent_note and user_tags fields
# ---------------------------------------------------------------------------

def test_node_fact_has_agent_note_and_user_tags():
    node = NodeFact(
        node_id="n1",
        root_id="r1",
        parent_node_id=None,
        job_group_id=None,
        tool="topfd",
    )
    assert node.agent_note is None
    assert node.user_tags == []


def test_node_fact_agent_note_and_user_tags_settable():
    node = NodeFact(
        node_id="n1",
        root_id="r1",
        parent_node_id=None,
        job_group_id=None,
        tool="topfd",
        agent_note="SNR too low",
        user_tags=["favorite"],
    )
    assert node.agent_note == "SNR too low"
    assert node.user_tags == ["favorite"]

