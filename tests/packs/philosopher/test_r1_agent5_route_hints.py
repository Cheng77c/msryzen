"""Per-suite tests split from tests/service/test_r1_agent5_route_hints.py."""
from __future__ import annotations

from tests.packs.conftest import REPO_ROOT as ROOT
from topdown_agent.service import specs


def test_labelquant_summary_says_it_has_no_protein_table_and_where_tmt_proteins_come_from():
    s = specs.TOOL_SPECS["labelquant"].summary
    assert "no protein table" in s and "fp-tmt16" in s and "TMT-Integrator" in s
    assert (ROOT / "templates/official/migrated/fp-tmt16.yaml").is_file()
