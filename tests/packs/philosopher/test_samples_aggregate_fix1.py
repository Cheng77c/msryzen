"""Per-suite tests split from tests/runtime/test_samples_aggregate_fix1.py."""
from __future__ import annotations

from tests.runtime.test_samples_aggregate import (  # noqa: F401  reason: pytest fixtures and helpers imported by name
    FASTA,
    PLEXES,
    TH,
    TMT,
    Rig,
    _files,
    _row,
    _set,
    store,
)
from tests.runtime.test_samples_aggregate_fix1 import LFQ
from topdown_agent.runtime import sample_derive as sd
from topdown_agent.service.specs import TOOL_SPECS


def test_rule_experiments_absent_is_derived_and_present_is_not(tmp_path):
    s = _set(LFQ)
    assert "experiments" in sd.derive("philosopher-report", {}, s, tmp_path).params
    for mine in ([], ["x=a*"]):
        assert sd.derive("philosopher-report", {"experiments": mine}, s, tmp_path).params == {}

def test_a_parameter_the_manifest_derived_is_not_an_edit_of_the_canvas():
    from topdown_agent.agent.adapter import _param_changes
    spec = TOOL_SPECS["philosopher-report"]
    ran = {"experiments": ["g=a"], "psm_fdr": 0.01}
    assert _param_changes({}, ran, spec, {"experiments"}) == []
    # the canvas setting it itself, or a run whose record does not say the system injected it: an edit
    assert _param_changes({"experiments": []}, ran, spec, {"experiments"}) != []
    assert [k for k, _, _ in _param_changes({}, ran, spec)] == ["experiments"]
