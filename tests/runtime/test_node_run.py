"""F-2 acceptance: NodeStatus / NodeFact / NodeRun extensions for the tree
panel redesign. Covers dataclass defaults, params_fingerprint behaviour, and
state constants."""
from __future__ import annotations

from topdown_agent.runtime.models import (
    NodeFact,
    NodeRun,
    TERMINAL_STATES,
    VALID_PARENT_STATES,
    compute_params_fingerprint,
)


# ---------------------------------------------------------------------------
# NodeStatus / state-constant invariants
# ---------------------------------------------------------------------------

def test_valid_parent_states_admits_draft() -> None:
    """DRAFT parents are legal so users can scaffold nested drafts offline."""
    assert "DRAFT" in VALID_PARENT_STATES
    assert "COMPLETED" in VALID_PARENT_STATES
    assert "DATASET" in VALID_PARENT_STATES


def test_draft_is_not_terminal() -> None:
    """DRAFT is a mutable intermediate; never a terminal state."""
    assert "DRAFT" not in TERMINAL_STATES


# ---------------------------------------------------------------------------
# NodeFact: new fields have safe defaults + round-trip into the dataclass
# ---------------------------------------------------------------------------

def _make_fact(**overrides) -> NodeFact:
    defaults = dict(
        node_id="n1",
        root_id="r1",
        parent_node_id=None,
        job_group_id=None,
        tool="topfd",
        params={"a": 1},
    )
    defaults.update(overrides)
    return NodeFact(**defaults)


def test_node_fact_defaults_parent_version_one_and_no_latest_run() -> None:
    fact = _make_fact()
    # `parent_version` defaults to 1 — the universal "first version of
    # the parent" anchor that DATASETs and unrun DRAFTs both rely on.
    assert fact.parent_version == 1
    assert fact.latest_run_id is None


def test_node_fact_accepts_new_fields() -> None:
    fact = _make_fact(parent_version=3, latest_run_id="run-xyz")
    assert fact.parent_version == 3
    assert fact.latest_run_id == "run-xyz"


def test_node_fact_params_fingerprint_still_computed() -> None:
    """Adding new fields must not break the existing __post_init__ hook."""
    fact = _make_fact(params={"a": 1, "b": [2, 3]})
    assert fact.params_fingerprint == compute_params_fingerprint(fact.params)


# ---------------------------------------------------------------------------
# NodeRun: new dataclass
# ---------------------------------------------------------------------------

def test_node_run_minimal_construction() -> None:
    run = NodeRun(
        run_id="run-1",
        node_id="n1",
        version=1,
        params={"tolerance": 0.5},
    )
    assert run.run_id == "run-1"
    assert run.node_id == "n1"
    assert run.version == 1
    assert run.params == {"tolerance": 0.5}
    assert run.status == "PENDING"
    assert run.output_files == []
    assert run.warnings == []
    assert run.submitted_at  # default_factory populated


def test_node_run_computes_params_fingerprint_on_init() -> None:
    params = {"x": 1, "y": [2, 3]}
    run = NodeRun(run_id="r", node_id="n", version=1, params=params)
    assert run.params_fingerprint == compute_params_fingerprint(params)


def test_node_run_params_fingerprint_is_init_false() -> None:
    """Caller must not pass params_fingerprint; it is derived."""
    import pytest

    with pytest.raises(TypeError):
        NodeRun(  # type: ignore[call-arg]
            run_id="r",
            node_id="n",
            version=1,
            params={},
            params_fingerprint="forced",
        )


def test_node_run_same_params_stable_fingerprint() -> None:
    """Reruns with identical params must share a fingerprint across runs."""
    a = NodeRun(run_id="r1", node_id="n", version=1, params={"a": 1})
    b = NodeRun(run_id="r2", node_id="n", version=2, params={"a": 1})
    assert a.params_fingerprint == b.params_fingerprint


def test_node_run_different_params_differ() -> None:
    a = NodeRun(run_id="r1", node_id="n", version=1, params={"a": 1})
    b = NodeRun(run_id="r2", node_id="n", version=2, params={"a": 2})
    assert a.params_fingerprint != b.params_fingerprint


def test_node_run_captures_execution_metadata() -> None:
    """End-to-end: the fields Re-run uses to record an execution outcome."""
    run = NodeRun(
        run_id="r",
        node_id="n",
        version=3,
        params={"a": 1},
        status="FAILED",
        started_at="2026-04-23T00:00:00Z",
        finished_at="2026-04-23T00:00:05Z",
        duration_seconds=5.0,
        output_dir="/tmp/out/v3",
        output_files=["/tmp/out/v3/result.msalign"],
        log_file="/tmp/out/v3/run.log",
        error_code="TOOL_ERROR",
        error_message="segfault",
        exit_code=139,
        warnings=["latest-release note"],
        log_tail="tail…",
    )
    assert run.version == 3
    assert run.status == "FAILED"
    assert run.output_files == ["/tmp/out/v3/result.msalign"]
    assert run.exit_code == 139
