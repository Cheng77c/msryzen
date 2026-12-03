"""TopPIC FDR cutoff: a fraction in (0, 1), refused before submit otherwise; facts agree (L2b-F4)."""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.agent.tools._shared import _recorded_key_parameters
from topdown_agent.service import checks
from topdown_agent.service.specs import TOOL_SPECS

from .test_identification_rate import _toppic
from .test_toppic import _defaults, _seed_inputs

_LEVELS = [("spectrum_cutoff_type", "spectrum_cutoff_value"),
           ("proteoform_cutoff_type", "proteoform_cutoff_value")]


@pytest.mark.parametrize(("type_key", "value_key"), _LEVELS)
@pytest.mark.parametrize("bad", [1, 1.0, 5, 0, -0.01])
def test_fdr_cutoff_outside_the_open_unit_interval_is_refused_before_submit(
        tmp_path: Path, type_key: str, value_key: str, bad: float) -> None:
    msalign, fasta = _seed_inputs(tmp_path)
    with pytest.raises(ValueError, match=r"0\.01") as err:
        checks.validate_inputs(TOOL_SPECS["toppic"], (msalign, fasta),
                               _defaults({type_key: "FDR", value_key: bad}))
    assert value_key in str(err.value) and "fraction" in str(err.value)


@pytest.mark.parametrize(("type_key", "value_key"), _LEVELS)
def test_fdr_cutoff_as_a_fraction_runs_and_is_reported(tmp_path: Path, type_key: str, value_key: str) -> None:
    msalign, fasta = _seed_inputs(tmp_path)
    params = _defaults({type_key: "FDR", value_key: 0.01})
    checks.validate_inputs(TOOL_SPECS["toppic"], (msalign, fasta), params)
    assert {type_key, value_key} <= set(TOOL_SPECS["toppic"].report_params)
    reported = _recorded_key_parameters(TOOL_SPECS["toppic"], params)
    assert reported[value_key] == 0.01 and reported[type_key] == "FDR"


def test_evalue_cutoff_is_not_held_to_the_fraction_range(tmp_path: Path) -> None:
    msalign, fasta = _seed_inputs(tmp_path)
    checks.validate_inputs(TOOL_SPECS["toppic"], (msalign, fasta),
                           _defaults({"spectrum_cutoff_type": "EVALUE", "spectrum_cutoff_value": 1.0}))


def test_facts_do_not_call_fdr_one_filtered(tmp_path: Path) -> None:
    f = _toppic(tmp_path, spectra=2000, cut=("FDR", "1"))
    assert "scope" not in f["identifications"]
    assert "identification_rate" not in f


def test_facts_call_fdr_point_zero_one_filtered(tmp_path: Path) -> None:
    f = _toppic(tmp_path, spectra=2000, cut=("FDR", "0.01"))
    assert f["identifications"]["scope"] == "fdr_filtered" and f["identifications"]["fdr"] == 0.01
