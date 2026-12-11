"""Per-suite tests split from tests/agent/test_g5fix_p4.py."""
from __future__ import annotations

import json

import pytest

from tests.agent.test_g5fix_p4 import _report_facts
from tests.agent.test_r1_prod_refusal_and_edit import (  # noqa: F401  reason: pytest fixture imported by name
    CFG,
    _call,
    adapter,
)


def test_report_facts_state_every_threshold_that_cuts_the_psm_table(tmp_path) -> None:
    f = _report_facts(tmp_path, psm_fdr=0.05)["effective_filters"]
    assert f["psm_fdr"] == 0.05 and f["peptide_fdr"] == 0.01 and f["ion_fdr"] == 0.01
    assert f["protein_fdr"] == 0.01
    assert "psm.tsv" in f["note"] and "all" in f["note"]
    assert "decoy" not in f["note"].lower()

def test_without_inference_the_protein_threshold_is_not_in_force(tmp_path) -> None:
    f = _report_facts(tmp_path, inference=False)["effective_filters"]
    assert f["protein_fdr"] is None

def test_report_decoys_true_says_decoys_may_still_be_absent(tmp_path) -> None:
    f = _report_facts(tmp_path, report_decoys=True)["effective_filters"]
    assert f["report_decoys"] is True and "decoy" in f["note"].lower() and "may" in f["note"]

@pytest.mark.asyncio
async def test_the_finish_note_tells_a_psm_fdr_the_other_thresholds_override(tmp_path) -> None:
    from types import SimpleNamespace

    from topdown_agent.agent.tools._shared import input_changes_note

    def node(name: str, **params):
        d = tmp_path / name
        (d / ".run").mkdir(parents=True)
        (d / ".run" / "facts.json").write_text(json.dumps(_report_facts(tmp_path, **params)))
        return SimpleNamespace(node_id=name, tool="philosopher-report", status="COMPLETED",
                               output_dir=str(d), parent_node_ids=[])

    loose = await input_changes_note([node("a", psm_fdr=0.05)])
    assert "psm_fdr" in loose and "0.05" in loose and "does not loosen" in loose, loose
    decoys = await input_changes_note([node("b", report_decoys=True)])
    assert "decoy" in decoys.lower() and "may" in decoys, decoys
    assert "psm.tsv" in await input_changes_note([node("c")])
