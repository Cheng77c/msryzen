"""Per-suite tests split from tests/service/test_param_coverage_fixes.py."""
from __future__ import annotations

import re
from pathlib import Path

from tests.service.test_param_coverage_fixes import _defaults, _out, _seed
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.specs import TOOL_SPECS


def _shepherd_config(tmp_path: Path, overrides: dict | None = None) -> str:
    f = _seed(tmp_path, "psm.tsv", "sample.mzML")
    out = _out(tmp_path)
    res = wrapper_exec.dry_run(
        TOOL_SPECS["ptmshepherd"],  # type: ignore[index]  reason: dynamic spec lookup
        _defaults("ptmshepherd", overrides),
        (f["psm.tsv"], f["sample.mzML"]),
        out,
    )
    return res.files["ptmshepherd_config.txt"]

class TestPtmShepherdGlycoKey:
    def test_emits_run_glyco_mode_not_glyco_mode(self, tmp_path: Path) -> None:
        """PTM-Shepherd 3.0.11 reads `run_glyco_mode`; `glyco_mode` is the
        FragPipe-side name and is silently ignored by the tool."""
        cfg = _shepherd_config(tmp_path, {"glyco_mode": True})
        assert "run_glyco_mode = true" in cfg
        assert not re.search(r"^glyco_mode\s*=", cfg, re.MULTILINE)

    def test_glyco_block_present_when_enabled(self, tmp_path: Path) -> None:
        cfg = _shepherd_config(tmp_path, {"glyco_mode": True})
        for key in ("n_glyco", "cap_y_ions", "diag_ions", "remainder_masses",
                    "glyco_fdr", "glyco_ppm_tol", "remainder_mass_allowed_res"):
            assert re.search(rf"^{key}\s*=", cfg, re.MULTILINE), key

    def test_glyco_block_absent_when_disabled(self, tmp_path: Path) -> None:
        cfg = _shepherd_config(tmp_path, {"glyco_mode": False})
        assert "run_glyco_mode = false" in cfg
        assert not re.search(r"^cap_y_ions\s*=", cfg, re.MULTILINE)

    def test_n_glyco_is_wired(self, tmp_path: Path) -> None:
        """Was declared but never read by build_command."""
        cfg = _shepherd_config(tmp_path, {"glyco_mode": True, "n_glyco": False})
        assert "n_glyco = false" in cfg

    def test_keys_unknown_to_ptmshepherd_are_gone(self, tmp_path: Path) -> None:
        cfg = _shepherd_config(tmp_path)
        for dead in ("normalization-psms", "normalization-scans", "run-shepherd"):
            assert dead not in cfg

    def test_ghost_params_are_declarable(self, tmp_path: Path) -> None:
        """These were read by build_command but not declared, so
        service.validate rejected them as UNKNOWN_PARAM."""
        spec = TOOL_SPECS["ptmshepherd"]  # type: ignore[index]  reason: dynamic spec lookup
        for name in ("histo_bindivs", "histo_smoothbins", "histo_normalizeTo",
                     "peakpicking_mass_units", "spectra_condPeaks", "spectra_condRatio",
                     "spectra_maxPrecursorCharge", "localization_background",
                     "localization_allowed_res", "localize_delta_mass",
                     "use_msfragger_localization", "msfragger_massdiff_to_varmod"):
            assert name in spec.param_defs, name
        cfg = _shepherd_config(tmp_path, {"histo_bindivs": 1234})
        assert "histo_bindivs = 1234" in cfg

    def test_diagmine_mode(self, tmp_path: Path) -> None:
        cfg = _shepherd_config(tmp_path, {"run_diagmine_mode": True, "diagmine_minPeps": 7})
        assert "run_diagmine_mode = true" in cfg
        assert "diagmine_minPeps = 7" in cfg

    def test_extra_params_overrides_and_appends(self, tmp_path: Path) -> None:
        cfg = _shepherd_config(
            tmp_path, {"extra_params": "spectra_ppmtol = 5.0; brand_new_key = 3"},
        )
        assert "spectra_ppmtol = 5.0" in cfg
        assert cfg.count("spectra_ppmtol") == 1
        assert "brand_new_key = 3" in cfg
