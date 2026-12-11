"""Per-suite tests split from tests/service/test_facts_v2.py."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from tests.service.test_facts import _case_facts
from tests.service.test_facts_v2 import PHILO_PSM, _wc_l
from topdown_agent.service.facts import compute_facts
from topdown_agent.service.specs import TOOL_SPECS


def test_a_product_without_decoy_rows_gets_no_fdr_estimate() -> None:
    """Philosopher's real psm.tsv holds no decoy rows. Even when a configuration declares a
    prefix rule over it, nothing is estimated: `none_found`, no `decoy`-based numbers."""
    spec = replace(TOOL_SPECS["philosopher-report"], facts={
        "psm": {"kind": "psm", "output_type": "psm_tsv", "q_column": "PeptideProphet Probability",
                "decoy": {"by": "prefix", "column": "Protein", "tag": "rev_"}}})
    f = compute_facts(spec, output_files=(str(PHILO_PSM),), input_paths=(), params={})
    p = f["psm"]
    assert f["facts_status"] == "ok" and p["decoy_status"] == "none_found" and p["decoy"] == 0
    assert "fdr_estimate" not in p and "decoy_at_q" not in p
    assert p["rows"] == _wc_l(PHILO_PSM) - 1

def test_philosopher_report_facts_carry_no_decoy_keys(tmp_path: Path) -> None:
    f = _case_facts("philosopher-report", tmp_path)
    for k, v in f.items():
        if isinstance(v, dict):
            assert not {"decoy", "fdr_estimate", "target"} & set(v), k
