"""FDR / q-value params in the other tooldefs: reported when non-default, held to 0..1 (L2b-F5)."""
from __future__ import annotations

import pytest

from topdown_agent.agent.tools._shared import _recorded_key_parameters
from topdown_agent.service.service import ToolService
from topdown_agent.service.specs import TOOL_SPECS

_FDR_PARAMS = [
    ("diann", "matrix_spec_qvalue"),
    ("easypqp", "psm_fdr_threshold"),
    ("easypqp", "peptide_fdr_threshold"),
    ("easypqp", "protein_fdr_threshold"),
    ("easypqp", "rt_psm_fdr_threshold"),
    ("easypqp", "im_psm_fdr_threshold"),
    ("ionquant", "ionfdr"),
    ("ionquant", "peptidefdr"),
    ("ionquant", "proteinfdr"),
    ("maxquant", "site_fdr"),
    ("percolator", "train_fdr_initial"),
    ("percolator", "spectral_counting_fdr"),
    ("ptmshepherd", "glyco_fdr"),
    ("tmtintegrator", "glyco_qval"),
]


@pytest.mark.parametrize(("tool", "param"), _FDR_PARAMS)
def test_non_default_fdr_value_is_reported(tool: str, param: str) -> None:
    spec = TOOL_SPECS[tool]
    assert param in spec.report_params
    reported = _recorded_key_parameters(spec, {param: 0.123})
    assert reported[param] == 0.123


@pytest.mark.parametrize(("tool", "param"), _FDR_PARAMS)
def test_fdr_param_has_the_unit_range_upper_bound(tool: str, param: str) -> None:
    pdef = TOOL_SPECS[tool].param_defs[param]
    assert pdef.max_value == 1
    if param != "glyco_qval":  # glyco_qval keeps -1 as its "off" default
        assert pdef.min_value == 0


def test_tmtintegrator_glyco_qval_above_one_is_refused() -> None:
    pdef = TOOL_SPECS["tmtintegrator"].param_defs["glyco_qval"]
    with pytest.raises(ValueError, match="at most"):
        ToolService._coerce_param("glyco_qval", pdef, 1.5)
    assert ToolService._coerce_param("glyco_qval", pdef, 0.01) == 0.01
    assert ToolService._coerce_param("glyco_qval", pdef, pdef.default) == -1.0
