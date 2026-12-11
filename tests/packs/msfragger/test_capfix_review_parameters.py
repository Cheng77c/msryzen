"""Per-suite tests split from tests/agent/test_capfix_review_parameters.py."""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.agent.test_capfix_review_parameters import _node
from tests.packs.msfragger.test_wrapper import load_wrapper_module
from topdown_agent.agent.tools._shared import key_run_parameters
from topdown_agent.service.result_checks.l4 import run_l4_checks
from topdown_agent.service.result_checks.models import L4Input
from topdown_agent.service.specs import TOOL_SPECS


@pytest.mark.parametrize("params, field, expected, omitted", [
    ({"extra_params": "precursor_mass_lower = -50\nprecursor_mass_upper = 100"},
     "precursor_window", {"lower": -50, "upper": 100, "unit": "ppm"}, "precursor_tolerance_ppm"),
    ({"extra_params": "fragment_mass_tolerance = 0.5\nfragment_mass_units = 0"},
     "fragment_tolerance", {"value": 0.5, "unit": "Da"}, "fragment_tolerance_ppm"),
    ({"precursor_mass_lower_da": -100, "precursor_mass_upper_da": 500},
     "precursor_window", {"lower": -100, "upper": 500, "unit": "Da"}, "precursor_tolerance_ppm"),
])
async def test_tolerance_projection_matches_rendered_window(tmp_path: Path, params, field, expected, omitted):
    node, used = _node(params)
    rendered = dict(line.split(" = ", 1) for line in
                    load_wrapper_module().render_params(used, db="db.fasta", threads=8).splitlines()
                    if " = " in line)
    if field == "precursor_window":
        assert float(rendered["precursor_mass_lower"]) == expected["lower"]
        assert float(rendered["precursor_mass_upper"]) == expected["upper"]
        unit = rendered["precursor_mass_units"]
    else:
        assert float(rendered["fragment_mass_tolerance"]) == expected["value"]
        unit = rendered["fragment_mass_units"]
    assert {"0": "Da", "1": "ppm"}[unit] == expected["unit"]
    l4 = run_l4_checks(L4Input(spec=TOOL_SPECS["msfragger-closed"], output_root=tmp_path, output_files=(), params=used))
    node.metadata["execution"]["facts"] = l4.facts
    parameters = (await key_run_parameters([node], None))[0]["parameters"]
    assert parameters.get(field) == expected, parameters
    assert omitted not in parameters, parameters
