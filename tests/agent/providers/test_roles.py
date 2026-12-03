from __future__ import annotations

import pytest

from topdown_agent.agent.providers.roles import profile_for


def test_reason_maps_to_main():
    assert profile_for("reason") == "main"


def test_the_task_subagent_maps_to_main():
    """M2 §4.2 P5: delegated work is the hard kind — the aux tier's conclusion
    is not one the parent would dare act on."""
    assert profile_for("task") == "main"


@pytest.mark.parametrize(
    "role", ["annotate", "experimentalist", "param_suggester"]
)
def test_background_roles_map_to_aux(role):
    assert profile_for(role) == "aux"


def test_unknown_role_raises():
    with pytest.raises(KeyError):
        profile_for("nope")
