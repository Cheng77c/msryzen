"""What the agent reads when it picks a route for LFQ and TMT (R1-AGENT5).

G2 round 2: tpl-lfq-v2 #1 chose MaxQuant on its own and stopped at MaxQuant's
index-out-of-bounds in MS/MS preparation (reproduced outside the product on one
spectrum of the slice: scan 40177); tpl-tmt-v2 #2 swapped TMT-Integrator for
labelquant and got a PSM table without protein-level channels. The tools'
summaries (find_tools search / describe) now say where the tested route is.
"""
from __future__ import annotations

from pathlib import Path

from topdown_agent.service import specs

ROOT = Path(__file__).resolve().parents[2]


def test_maxquant_summary_names_the_tested_lfq_template_and_the_failure():
    s = specs.TOOL_SPECS["maxquant"].summary
    assert "bottomup-lfq" in s and "index-out-of-bounds" in s and "MS/MS preparation" in s
    assert "slice" not in s and "truncated" not in s, "a summary is advice, not the account of an experiment"
    assert (ROOT / "templates/official/bottomup-lfq.yaml").is_file(), "the hint points at a template that exists"


def test_labelquant_summary_says_it_has_no_protein_table_and_where_tmt_proteins_come_from():
    s = specs.TOOL_SPECS["labelquant"].summary
    assert "no protein table" in s and "fp-tmt16" in s and "TMT-Integrator" in s
    assert (ROOT / "templates/official/migrated/fp-tmt16.yaml").is_file()
