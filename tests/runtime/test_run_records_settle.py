"""Settling a step recovered after a restart into its workflow's run.json."""
import json

from topdown_agent.runtime import run_records


def _entry(label, node):
    return {"step_id": label, "tool": "t", "status": "COMPLETED", "node_id": node}


def _steps(group):
    return json.loads((group / ".run" / "run.json").read_text())["steps"]


def test_a_later_shard_goes_after_its_siblings(tmp_path):
    """The runner had already settled s[a] into the template slot; s[b] has none."""
    run_records.write_run_manifest(tmp_path, {"job_group_id": "g1", "steps": [
        {"step_id": "s[a]", "status": "COMPLETED", "node_id": "na"},
        {"step_id": "next", "status": "PENDING"}]})
    run_records.settle_manifest_step(tmp_path, "g1", _entry("s[b]", "nb"))
    assert [e["step_id"] for e in _steps(tmp_path)] == ["s[a]", "s[b]", "next"]


def test_another_groups_manifest_or_node_is_left_alone(tmp_path):
    run_records.write_run_manifest(tmp_path, {"job_group_id": "g1", "steps": [
        {"step_id": "s", "status": "RUNNING", "node_id": "other"}]})
    run_records.settle_manifest_step(tmp_path, "g2", _entry("s", "mine"))
    assert [e["node_id"] for e in _steps(tmp_path)] == ["other"]
    run_records.settle_manifest_step(tmp_path, "g1", _entry("s", "mine"))
    assert [e["node_id"] for e in _steps(tmp_path)] == ["other", "mine"]


def test_a_step_recovered_after_a_restart_replaces_its_running_entry(tmp_path):
    run_records.write_run_manifest(tmp_path, {"job_group_id": "g1", "steps": [
        {"step_id": "mq", "status": "RUNNING", "node_id": "n1"}]})
    run_records.settle_manifest_step(tmp_path, "g1", {**_entry("mq", "n1"), "status": "LOST"})
    assert [(e["status"], e["node_id"]) for e in _steps(tmp_path)] == [("LOST", "n1")]


def test_a_settled_entry_is_not_overwritten_by_a_late_settle(tmp_path):
    """Only the RUNNING placeholder is replaced: an entry the runner settled keeps
    what a decision added to it (an excluded shard must stay excluded)."""
    run_records.write_run_manifest(tmp_path, {"job_group_id": "g1", "steps": [
        {"step_id": "mq", "status": "FAILED", "node_id": "n1", "excluded": True}]})
    run_records.settle_manifest_step(tmp_path, "g1", {**_entry("mq", "n1"), "status": "FAILED"})
    assert _steps(tmp_path)[0].get("excluded") is True
