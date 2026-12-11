"""Per-suite tests split from tests/service/test_facts_r1_agent.py."""
from __future__ import annotations

from pathlib import Path

from tests.service.test_facts_r1_agent import _MZML, _spec
from topdown_agent.service import checks
from topdown_agent.service.facts import compute_facts
from topdown_agent.service.specs import TOOL_SPECS


def test_database_fact_carries_record_count_and_header_examples(tmp_path: Path) -> None:
    fa = tmp_path / "db.fasta"
    fa.write_text("".join(f">ECA{i:04d} putative protein number {i} " + "x" * 120 + "\nPEPTIDE\n"
                          for i in range(5)))
    f = compute_facts(TOOL_SPECS["msfragger-closed"], output_files=(), input_paths=(),
                      params={"database_path": str(fa), "decoy_prefix": "rev_"})
    assert f["database"]["records"] == 5
    heads = f["database"]["header_examples"]
    assert len(heads) == 3 and heads[0].startswith("ECA0000 putative") and all(len(h) <= 80 for h in heads)
    assert f["database"]["has_decoys"] is False

def test_msfragger_reports_how_many_spectra_it_searched(tmp_path: Path) -> None:
    mz = tmp_path / "s.mzML"
    mz.write_text(_MZML.format(n=2, body=_spec(2) + _spec(2)))
    f = compute_facts(TOOL_SPECS["msfragger-closed"], output_files=(), input_paths=(str(mz),),
                      params={})
    assert f["input_spectra"]["count"] == 2

def test_no_decoy_error_is_plain_product_text_without_internal_operation_names(tmp_path: Path) -> None:
    """The text is stored as the node's failure detail and shown to the person in the
    workbench (FailureSection); the agent's wiring recipe lives in the edit_workflow
    tool description instead (see tests/agent/test_r1_agent_prompts.py)."""
    import pytest

    from topdown_agent.service.models import ParamError
    from topdown_agent.service.specs import TOOL_SPECS

    mz = tmp_path / "s.mzML"
    mz.write_text("<mzML/>")
    fa = tmp_path / "t.fasta"
    fa.write_text(">P1\nPEPTIDE\n")
    with pytest.raises(ParamError) as ei:
        checks.validate_inputs(TOOL_SPECS["msfragger-closed"], (mz,), {"database_path": str(fa)})
    msg = str(ei.value)
    assert "no decoy sequences" in msg
    assert "decoy database" in msg and "connect" in msg
    for internal in ("edit_workflow", "add_step", "bind_input", "workflow.raw", "workflow.fasta"):
        assert internal not in msg, internal
