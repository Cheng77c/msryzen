"""Materialized `ptm_lookup` calls use the ordinary file-write approval contract."""
import pytest

from topdown_agent.agent.permissions import decide, is_read_only


@pytest.mark.parametrize("state,path", [
    ({"approval_mode": "interactive"}, "mods.txt"),
    ({"approval_mode": "interactive", "approved_categories": ["tool:write_file"]}, "mods.txt"),
    ({"approval_mode": "auto"}, "mods.txt"),
    ({"approval_mode": "auto"}, "data/mods.txt"),
    ({"approval_mode": "auto"}, "../outside/mods.txt"),
    ({"approval_mode": "auto"}, ".msryzen/state/registry/settings.json"),
], ids=["interactive", "write-grant", "auto", "data", "outside", "settings"])
def test_materialization_keeps_existing_write_approval(tmp_path, state, path):
    ordinary = decide("write_file", {"file_path": path, "content": "x"}, state,
                      workspace_root=str(tmp_path))
    actual = decide("ptm_lookup", {"op": "protocol", "scenario": "histone", "output_path": path}, state,
                    workspace_root=str(tmp_path))
    assert (actual.behavior, actual.category, actual.code) == (
        ordinary.behavior, ordinary.category, ordinary.code), (ordinary, actual)


def test_materialization_is_a_write_call():
    assert not is_read_only("ptm_lookup", {"op": "protocol", "scenario": "histone", "output_path": "mods.txt"})


@pytest.mark.parametrize("args", [
    {"op": "protocol", "scenario": "histone", "output_path": None},
    {"op": "protocol", "scenario": "histone", "output_path": ""},
    {"op": "by_mass", "delta_mass": 79.9663},
], ids=["protocol-none", "protocol-empty", "by-mass"])
def test_pure_lookup_keeps_read_only_policy(tmp_path, args):
    assert is_read_only("ptm_lookup", args)
    assert decide("ptm_lookup", args, {"approval_mode": "interactive"},
                  workspace_root=str(tmp_path)).behavior == "allow"
