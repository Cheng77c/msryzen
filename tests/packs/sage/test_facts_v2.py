"""Per-suite tests split from tests/service/test_facts_v2.py."""
from __future__ import annotations

import csv
from pathlib import Path

from tests.service.test_facts_v2 import (
    COPIES,
    SAGE,
    _wc_l,
    big_sage,  # noqa: F401  reason: pytest fixture imported by name
)
from topdown_agent.service.facts import compute_facts
from topdown_agent.service.specs import TOOL_SPECS


def _truth_sage() -> tuple[int, int, int]:
    """(targets, decoys, decoys within q<=0.01), straight from the table with the csv module."""
    with SAGE.open() as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    return (sum(r["label"] != "-1" for r in rows), sum(r["label"] == "-1" for r in rows),
            sum(r["label"] == "-1" and float(r["spectrum_q"]) <= 0.01 for r in rows))

def test_a_table_of_over_250k_rows_reports_every_row_read(big_sage: Path) -> None:  # noqa: F811  reason: pytest fixture parameter
    rows = _wc_l(big_sage) - 1            # minus the header; true value, independent of the code
    assert rows == COPIES * 631 and rows >= 250_000
    f = compute_facts(TOOL_SPECS["sage"], output_files=(str(big_sage),), input_paths=(), params={})
    assert f["facts_status"] == "ok" and f["schema"] == 2
    psm = f["psm"]
    assert psm["rows"] == rows
    assert psm["coverage"]["rows_read"] == rows == psm["coverage"]["rows_total"]
    assert psm["coverage"]["complete"] is True and psm["coverage"]["why"] is None
    assert psm["coverage"]["files_read"] == 1 and psm["coverage"]["mode"] == "stream"
    assert psm["target_at_q"] == COPIES * 300 and psm["target"] == COPIES * 300
    assert psm["decoy"] == COPIES * 331

def test_label_column_table_gives_decoys_and_an_fdr_estimate() -> None:
    targets, decoys, decoys_at_q = _truth_sage()
    f = compute_facts(TOOL_SPECS["sage"], output_files=(str(SAGE),), input_paths=(), params={})
    p = f["psm"]
    assert (p["target"], p["decoy"]) == (targets, decoys) == (300, 331)
    assert p["decoy_status"] == "present" and p["decoy_at_q"] == decoys_at_q == 21
    assert p["fdr_estimate"] == decoys_at_q / p["target_at_q"]
    assert "decoy" in p["basis"] and p["source"]["files"][0]["size"] == SAGE.stat().st_size
