"""L7-F9: the update_goal contract tells the model how replay output is parsed and where the script runs."""
from __future__ import annotations

from topdown_agent.agent.tools.goal import UpdateGoalSchema


def _requirements_description() -> str:
    return UpdateGoalSchema.model_fields["requirements"].description or ""


def test_replay_contract_states_key_value_stdout() -> None:
    desc = _requirements_description()
    assert "KEY=VALUE" in desc
    assert "JSON" in desc


def test_replay_contract_requires_self_contained_workspace_script() -> None:
    desc = _requirements_description()
    assert "self-contained" in desc
    assert "workspace" in desc
    assert "skill" in desc


def test_replay_contract_states_run_directory_and_input_paths() -> None:
    desc = _requirements_description()
    assert "scratch" in desc
    assert "workspace-relative" in desc
