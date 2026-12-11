"""Per-suite tests split from tests/service/test_param_coverage_fixes.py."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from tests.service.test_param_coverage_fixes import _defaults, _out, _seed
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.models import ParamError
from topdown_agent.service.specs import TOOL_SPECS


def _fragger_params_text(tmp_path: Path, overrides: dict | None = None) -> str:
    f = _seed(tmp_path, "run.mzML", "db.fasta")
    out = _out(tmp_path)
    params = _defaults("msfragger-closed", {
        "database_path": str(f["db.fasta"]), "binary_path": "/opt/msfragger.jar",
        "_workspace_root": str(tmp_path),
    })
    if overrides:
        params.update(overrides)
    res = wrapper_exec.dry_run(
        TOOL_SPECS["msfragger-closed"],  # type: ignore[index]  reason: dynamic spec lookup
        params,
        (f["run.mzML"],),
        out,
    )
    return res.files["fragger.params"]

class TestMsfraggerAcquisitionAndEnzymes:
    def test_etd_ion_series_and_activation(self, tmp_path: Path) -> None:
        text = _fragger_params_text(tmp_path, {
            "fragment_ion_series": "c,z", "activation_types": "ETD", "analyzer_types": "FTMS",
        })
        assert "fragment_ion_series = c,z" in text
        assert "activation_types = ETD" in text
        assert "analyzer_types = FTMS" in text

    def test_dia_data_type(self, tmp_path: Path) -> None:
        text = _fragger_params_text(tmp_path, {"data_type": 1, "reuse_dia_fragment_peaks": 1})
        assert "data_type = 1" in text
        assert "reuse_dia_fragment_peaks = 1" in text

    def test_dia_forces_isotope_error_zero(self, tmp_path: Path) -> None:
        """MSFragger aborts at startup when data_type>0 and isotope_error!=0
        ("Change isotope_error to 0"). Caught by a parse-only smoke run, so the
        renderer must honor the constraint rather than emit a command that dies."""
        text = _fragger_params_text(tmp_path, {"data_type": 1})  # default isotope_error=0/1/2
        assert "isotope_error = 0" in text
        assert "isotope_error = 0/1/2" not in text
        # DDA (data_type=0) keeps the multi-isotope default untouched.
        dda = _fragger_params_text(tmp_path, {"data_type": 0})
        assert "isotope_error = 0/1/2" in dda

    def test_second_enzyme(self, tmp_path: Path) -> None:
        text = _fragger_params_text(tmp_path, {
            "enzyme_name_2": "lysc", "enzyme_cut_2": "K", "allowed_missed_cleavage_2": 3,
        })
        assert "search_enzyme_name_2 = lysc" in text
        assert "search_enzyme_cut_2 = K" in text
        assert "allowed_missed_cleavage_2 = 3" in text

    def test_single_enzyme_writes_null_sentinel(self, tmp_path: Path) -> None:
        assert "search_enzyme_name_2 = null" in _fragger_params_text(tmp_path)

    def test_glyco_labile_companions(self, tmp_path: Path) -> None:
        text = _fragger_params_text(tmp_path, {
            "labile_search_mode": "nglycan",
            "Y_type_masses": "0/203.07937",
            "diagnostic_fragments": "204.086646",
            "diagnostic_intensity_filter": 0.1,
            "remainder_fragment_masses": "203.07937",
            "restrict_deltamass_to": "N",
        })
        assert "Y_type_masses = 0/203.07937" in text
        assert "diagnostic_fragments = 204.086646" in text
        assert "diagnostic_intensity_filter = 0.1" in text
        assert "remainder_fragment_masses = 203.07937" in text
        assert "restrict_deltamass_to = N" in text

    def test_arbitrary_fixed_mods(self, tmp_path: Path) -> None:
        text = _fragger_params_text(tmp_path, {
            "fixed_mods": "add_S_serine = 79.96633; add_Nterm_protein = 42.0106",
        })
        assert "add_S_serine = 79.96633" in text
        assert "add_Nterm_protein = 42.0106" in text

    def test_fixed_mods_rejects_non_add_keys(self, tmp_path: Path) -> None:
        with pytest.raises(ParamError, match="add_"):
            _fragger_params_text(tmp_path, {"fixed_mods": "oxidation = 15.9949"})

    def test_previously_hardcoded_keys_are_tunable(self, tmp_path: Path) -> None:
        text = _fragger_params_text(tmp_path, {
            "output_report_topN": 5, "max_fragment_charge": 3, "use_topN_peaks": 300,
            "clear_mz_range": "125.0 131.0", "write_calibrated_mzml": 1,
            "min_matched_fragments": 6, "precursor_mass_mode": "selected",
        })
        assert "output_report_topN = 5" in text
        assert "max_fragment_charge = 3" in text
        assert "use_topN_peaks = 300" in text
        assert "clear_mz_range = 125.0 131.0" in text
        assert "write_calibrated_mzml = 1" in text
        assert "min_matched_fragments = 6" in text
        assert "precursor_mass_mode = selected" in text

    def test_defaults_keep_previous_behaviour(self, tmp_path: Path) -> None:
        """The knobs we un-hardcoded must still render their old values."""
        text = _fragger_params_text(tmp_path)
        for line in ("data_type = 0", "fragment_ion_series = b,y", "precursor_charge = 1 4",
                     "override_charge = 0", "max_fragment_charge = 2", "clip_nTerm_M = 1",
                     "deisotope = 1", "deneutralloss = 1", "remove_precursor_peak = 1",
                     "intensity_transform = 0", "require_precursor = 1",
                     "search_enzyme_sense_1 = C", "max_variable_mods_combinations = 5000",
                     "output_report_topN = 1", "report_alternative_proteins = 1"):
            assert line in text, line

    def test_delta_mass_exclude_default_still_derived(self, tmp_path: Path) -> None:
        closed = _fragger_params_text(tmp_path)
        assert "delta_mass_exclude_ranges = (-0.00001,0.00001)" in closed
        open_search = _fragger_params_text(tmp_path, {"localize_delta_mass": 1})
        assert "delta_mass_exclude_ranges = (-1.5,3.5)" in open_search

    def test_extra_params_overrides(self, tmp_path: Path) -> None:
        text = _fragger_params_text(tmp_path, {"extra_params": "output_max_expect = 1.0"})
        assert "output_max_expect = 1.0" in text
        assert len(re.findall(r"^output_max_expect", text, re.MULTILINE)) == 1

def test_msfragger_deisotope_knobs_are_live(tmp_path: Path) -> None:
    """Regression: both were declared while the renderer still wrote a
    hardcoded `deisotope = 1` / `deneutralloss = 1`."""
    text = _fragger_params_text(tmp_path, {"deisotope": 2, "deneutralloss": 0})
    assert "deisotope = 2" in text
    assert "deneutralloss = 0" in text
    default = _fragger_params_text(tmp_path)
    assert "deisotope = 1" in default and "deneutralloss = 1" in default
