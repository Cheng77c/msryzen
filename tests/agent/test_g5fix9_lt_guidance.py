"""FIX-LT9: philosopher-report says which layers cut psm.tsv even at default thresholds;
a degenerate Percolator receipt carries a general hint about small inputs."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from tests.agent.test_g5fix_p4 import LOG_FALLBACK, _perc_facts, _report_facts


def _node(tmp_path, name: str, tool: str, facts: dict) -> SimpleNamespace:
    d = tmp_path / name
    (d / ".run").mkdir(parents=True)
    (d / ".run" / "facts.json").write_text(json.dumps(facts))
    return SimpleNamespace(node_id=name, tool=tool, status="COMPLETED", output_dir=str(d),
                           parent_node_ids=[])


def test_report_fact_note_names_the_three_layers_and_thresholds(tmp_path) -> None:
    note = _report_facts(tmp_path)["effective_filters"]["note"]
    low = note.lower()
    assert "psm, peptide and ion" in low and "0.01" in note, note


def test_peptide_and_ion_param_text_says_they_cut_psm_tsv() -> None:
    from topdown_agent.service.specs import TOOL_SPECS

    for k in ("peptide_fdr", "ion_fdr"):
        assert "psm.tsv" in TOOL_SPECS["philosopher-report"].param_defs[k].description, k
    assert "only when" in TOOL_SPECS["philosopher-report"].param_defs["psm_fdr"].description


@pytest.mark.asyncio
async def test_finish_note_states_the_layers_even_at_equal_thresholds(tmp_path) -> None:
    from topdown_agent.agent.tools._shared import input_changes_note

    note = await input_changes_note([_node(tmp_path, "r", "philosopher-report", _report_facts(tmp_path))])
    assert "psm.tsv" in note and "peptide" in note and "ion" in note and "0.01" in note, note


@pytest.mark.asyncio
async def test_percolator_fallback_receipt_carries_the_small_sample_hint(tmp_path) -> None:
    from topdown_agent.agent.tools._shared import input_changes_note

    note = await input_changes_note([_node(tmp_path, "p", "percolator", _perc_facts(tmp_path, LOG_FALLBACK))])
    assert "small" in note and "does not depend on training" in note, note
