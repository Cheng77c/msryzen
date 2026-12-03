"""Regression suite for the 2026-07-24 bottom-up parameter-integration audit.

Every test here pins one finding from
``docs/bottom-up-参数集成审计-2026-07-24.md``:

* P0 — parameters that were silently ineffective (wrong config key, invalid
  CLI flag, declared-but-never-read).
* P1 — capabilities the tool supports but the spec could not express.
* P2 — "ghost" params (read by ``build_command`` but never declared, so
  ``service.validate`` rejected anyone who tried to set them) and the
  escape hatches that make the long tail reachable.

The authority for every flag/key asserted here is the tool's own output
(``--help`` / ``--config`` / shipped default params file), captured while
running the audit.
"""
from __future__ import annotations

import inspect
import re
from pathlib import Path

import pytest
import yaml

from tests.service import _plans
from topdown_agent.service import hookkit
from topdown_agent.service import specs as specs_mod
from topdown_agent.service.models import InputError, ParamError
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service.tooldefs import BUILTIN_DIR, hooks_module
from topdown_agent.service import checks

BU_TOOLS = (
    "msconvert", "philosopher-database", "msfragger-closed", "msbooster",
    "percolator", "percolator-to-pepxml", "peptideprophet", "iprophet",
    "proteinprophet", "ptmprophet", "ptmshepherd", "crystalc", "opair",
    "ionquant", "tmtintegrator", "diann", "diaumpire", "diatracer",
    "easypqp", "philosopher-report",
    # P1-12: philosopher 的三个定量/合并子命令（2026-07-24 接入）
    "freequant", "labelquant", "abacus",
)


def _defaults(tool: str, overrides: dict | None = None) -> dict:
    spec = TOOL_SPECS[tool]  # type: ignore[index]
    base = {n: p.default for n, p in spec.param_defs.items() if p.default is not None}
    if overrides:
        base.update(overrides)
    return base


def _seed(tmp_path: Path, *names: str) -> dict[str, Path]:
    src = tmp_path / "in"
    src.mkdir(exist_ok=True)
    made: dict[str, Path] = {}
    for name in names:
        p = src / name
        if name.endswith((".fasta", ".fas")):
            p.write_text(">rev_sp|X\nPEPTIDEK\n>sp|X\nPEPTIDEK\n")
        else:
            p.write_text("x\n")
        made[name] = p
    return made


def _out(tmp_path: Path) -> Path:
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    return out


# ---------------------------------------------------------------------------
# P0-1 / P0-3 — PTM-Shepherd glyco toggle wrote a key the tool doesn't read
# ---------------------------------------------------------------------------


def _shepherd_config(tmp_path: Path, overrides: dict | None = None) -> str:
    f = _seed(tmp_path, "psm.tsv", "sample.mzML")
    out = _out(tmp_path)
    TOOL_SPECS["ptmshepherd"].build_command(  # type: ignore[index]
        _defaults("ptmshepherd", overrides), (f["psm.tsv"], f["sample.mzML"]), out,
    )
    return (out / "ptmshepherd_config.txt").read_text()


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
        spec = TOOL_SPECS["ptmshepherd"]  # type: ignore[index]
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


# ---------------------------------------------------------------------------
# P0-2 / P1-4 — DIA-NN emitted an option the binary does not recognise, and
# could not express a library-free search
# ---------------------------------------------------------------------------


def _diann_cmd(tmp_path: Path, overrides: dict | None = None) -> list[str]:
    f = _seed(tmp_path, "run.mzML", "lib.tsv", "db.fasta")
    params = _defaults("diann", {"library_path": str(f["lib.tsv"])})
    if overrides:
        params.update(overrides)
    return TOOL_SPECS["diann"].build_command(  # type: ignore[index]
        params, (f["run.mzML"], f["db.fasta"]), _out(tmp_path),
    )


class TestDiannQuantFlags:
    def test_no_quant_is_never_emitted(self, tmp_path: Path) -> None:
        """`--no-quant` is not a DIA-NN 1.8.x option — the binary answers
        'unrecognised option' and quantifies anyway."""
        cmd = _diann_cmd(tmp_path, {"skip_quant": True})
        assert "--no-quant" not in cmd

    def test_real_quant_switches(self, tmp_path: Path) -> None:
        cmd = _diann_cmd(tmp_path, {"no_quant_files": True, "quant_only": True})
        assert "--no-quant-files" in cmd
        assert "--quant-only" in cmd


class TestDiannLibraryFree:
    def test_fasta_search_without_library(self, tmp_path: Path) -> None:
        f = _seed(tmp_path, "run.mzML", "db.fasta")
        params = _defaults("diann", {
            "fasta_search": True, "gen_spec_lib": True, "predictor": True,
            "fasta_path": str(f["db.fasta"]),
        })
        params.pop("library_path", None)
        cmd = TOOL_SPECS["diann"].build_command(  # type: ignore[index]
            params, (f["run.mzML"],), _out(tmp_path),
        )
        assert "--fasta-search" in cmd
        assert "--gen-spec-lib" in cmd
        assert "--predictor" in cmd
        assert "--out-lib" in cmd
        assert "--lib" not in cmd

    def test_validate_inputs_allows_library_free(self, tmp_path: Path) -> None:
        """validate_inputs guards submit; it must agree with build_command."""
        f = _seed(tmp_path, "run.mzML", "db.fasta")
        spec = TOOL_SPECS["diann"]  # type: ignore[index]
        params = _defaults("diann", {"fasta_search": True, "fasta_path": str(f["db.fasta"])})
        params.pop("library_path", None)
        checks.validate_inputs(spec, (f["run.mzML"],), params)  # must not raise
        params.pop("fasta_path")
        with pytest.raises(ParamError, match="fasta"):
            checks.validate_inputs(spec, (f["run.mzML"],), params)

    def test_validate_inputs_still_requires_library_otherwise(self, tmp_path: Path) -> None:
        f = _seed(tmp_path, "run.mzML")
        params = _defaults("diann")
        params.pop("library_path", None)
        with pytest.raises(ParamError, match="library_path"):
            checks.validate_inputs(TOOL_SPECS["diann"], (f["run.mzML"],), params)  # type: ignore[index]  # reason: TOOL_SPECS is keyed by ToolName

    def test_missing_library_and_no_fasta_search_still_errors(self, tmp_path: Path) -> None:
        f = _seed(tmp_path, "run.mzML")
        params = _defaults("diann")
        params.pop("library_path", None)
        with pytest.raises(InputError, match="library_path"):
            TOOL_SPECS["diann"].build_command(  # type: ignore[index]
                params, (f["run.mzML"],), _out(tmp_path),
            )

    def test_fasta_search_requires_fasta(self, tmp_path: Path) -> None:
        f = _seed(tmp_path, "run.mzML")
        params = _defaults("diann", {"fasta_search": True})
        params.pop("library_path", None)
        with pytest.raises(InputError, match="fasta"):
            TOOL_SPECS["diann"].build_command(  # type: ignore[index]
                params, (f["run.mzML"],), _out(tmp_path),
            )

    def test_digest_and_accuracy_knobs(self, tmp_path: Path) -> None:
        cmd = _diann_cmd(tmp_path, {
            "cut": "K*,R*", "missed_cleavages": 2, "min_pep_len": 7, "max_pep_len": 30,
            "max_pr_charge": 4, "mass_acc": 15.0, "mass_acc_ms1": 12.0, "scan_window": 8,
            "met_excision": True, "unimod4": True, "unimod35": True, "max_var_mods": 2,
            "var_mods": "UniMod:21,79.966331,STY", "pg_level": 2, "smart_profiling": True,
        })
        pairs = list(zip(cmd, cmd[1:]))
        assert ("--cut", "K*,R*") in pairs
        assert ("--missed-cleavages", "2") in pairs
        assert ("--mass-acc", "15.0") in pairs
        assert ("--mass-acc-ms1", "12.0") in pairs
        assert ("--window", "8") in pairs
        assert ("--var-mods", "2") in pairs
        assert ("--var-mod", "UniMod:21,79.966331,STY") in pairs
        assert ("--pg-level", "2") in pairs
        for flag in ("--met-excision", "--unimod4", "--unimod35", "--smart-profiling"):
            assert flag in cmd

    def test_extra_cmdline_is_shell_quoted(self, tmp_path: Path) -> None:
        cmd = _diann_cmd(tmp_path, {"extra_cmdline": "--out-lib '/tmp/a b'"})
        assert "--out-lib" in cmd
        assert "/tmp/a b" in cmd


# ---------------------------------------------------------------------------
# P1-1 … P1-3 — MSFragger could not express ETD / DIA / dual enzyme / glyco
# ---------------------------------------------------------------------------


def _fragger_params_text(tmp_path: Path, overrides: dict | None = None) -> str:
    f = _seed(tmp_path, "run.mzML", "db.fasta")
    out = _out(tmp_path)
    params = _defaults("msfragger-closed", {
        "database_path": str(f["db.fasta"]), "binary_path": "/opt/msfragger.jar",
    })
    if overrides:
        params.update(overrides)
    TOOL_SPECS["msfragger-closed"].build_command(  # type: ignore[index]
        params, (f["run.mzML"],), out,
    )
    return (out / "fragger.params").read_text()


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


# ---------------------------------------------------------------------------
# P1-5 … P1-7 — IonQuant labelling / MBR / ion mobility
# ---------------------------------------------------------------------------


def _ionquant_cmd(tmp_path: Path, overrides: dict | None = None) -> list[str]:
    src = tmp_path / "in"
    src.mkdir(exist_ok=True)
    mz = src / "run.mzML"; mz.write_text("<mzML/>")
    psm = src / "psm.tsv"; psm.write_text("Assigned Modifications\n")
    return TOOL_SPECS["ionquant"].build_command(  # type: ignore[index]
        _defaults("ionquant", overrides), (mz, psm), _out(tmp_path),
    )


class TestIonQuantCoverage:
    def test_silac_labels(self, tmp_path: Path) -> None:
        cmd = _ionquant_cmd(tmp_path, {
            "light_labels": "K0.0;R0.0", "heavy_labels": "K8.014199;R10.008269",
            "label_formula": "C(2)H(2)O", "requantify": False,
        })
        pairs = list(zip(cmd, cmd[1:]))
        assert ("--light", "K0.0;R0.0") in pairs
        assert ("--heavy", "K8.014199;R10.008269") in pairs
        assert ("--formula", "C(2)H(2)O") in pairs
        assert ("--requantify", "0") in pairs

    def test_label_flags_absent_without_labels(self, tmp_path: Path) -> None:
        cmd = _ionquant_cmd(tmp_path)
        for flag in ("--light", "--medium", "--heavy", "--formula", "--requantify"):
            assert flag not in cmd

    def test_mbr_tuning_is_sent_whenever_it_is_set(self, tmp_path: Path) -> None:
        """Not gated on --mbr: FragPipe sends the block on every label-free run.

        chemprot-ABPP-ipIAA's captured run has `--mbr 0` and still carries
        `--mbrrttol 1 --mbrtoprun 10 --ionfdr 0.01 --proteinfdr 1 --peptidefdr 1`
        (IonQuant's transferred-ion FDR thresholds also bound the requantify
        pass). Gating them here dropped `--ionfdr 0.01` from six templates —
        see tests/templates/test_ionquant_matches_captured_runs.py.
        """
        off = _ionquant_cmd(tmp_path, {"mbrrttol": 2.0})
        assert ("--mbrrttol", "2.0") in list(zip(off, off[1:]))
        unset = _ionquant_cmd(tmp_path, {})
        assert "--mbrrttol" not in unset
        on = _ionquant_cmd(tmp_path, {"mbr": True, "mbrrttol": 2.0, "mbrtoprun": 5,
                                      "ionfdr": 0.05})
        pairs = list(zip(on, on[1:]))
        assert ("--mbrrttol", "2.0") in pairs
        assert ("--mbrtoprun", "5") in pairs
        assert ("--ionfdr", "0.05") in pairs

    def test_ion_mobility_and_quant_strategy(self, tmp_path: Path) -> None:
        cmd = _ionquant_cmd(tmp_path, {
            "ionmobility": True, "imtol": 0.03, "uniqueness": 1,
            "intensitymode": 1, "minions": 2, "locprob": 0.75,
        })
        pairs = list(zip(cmd, cmd[1:]))
        assert ("--ionmobility", "1") in pairs
        assert ("--imtol", "0.03") in pairs
        assert ("--uniqueness", "1") in pairs
        assert ("--intensitymode", "1") in pairs
        assert ("--minions", "2") in pairs
        assert ("--locprob", "0.75") in pairs

    def test_extra_cmdline(self, tmp_path: Path) -> None:
        cmd = _ionquant_cmd(tmp_path, {"extra_cmdline": "--excludemods K42.0106"})
        assert "--excludemods" in cmd


# ---------------------------------------------------------------------------
# P1-8 — DIA-Umpire isolation scheme
# ---------------------------------------------------------------------------


def _umpire_params(tmp_path: Path, overrides: dict | None = None) -> str:
    f = _seed(tmp_path, "run.mzML")
    out = _out(tmp_path)
    TOOL_SPECS["diaumpire"].build_command(  # type: ignore[index]
        _defaults("diaumpire", overrides), (f["run.mzML"],), out,
    )
    return (out / "diaumpire_se.params").read_text()


class TestDiaUmpireWindows:
    def test_window_scheme_written(self, tmp_path: Path) -> None:
        # WindowSize is an int: DIA_Umpire_SE parses it with Integer.parseInt
        # and dies on "25.0" (FragPipe's own default params write `= 10`).
        text = _umpire_params(tmp_path, {"WindowType": "V_SWATH", "WindowSize": 25})
        assert "WindowType = V_SWATH" in text
        assert "WindowSize = 25\n" in text

    def test_signal_extraction_knobs(self, tmp_path: Path) -> None:
        text = _umpire_params(tmp_path, {"Resolution": 120000, "StartCharge": 2,
                                         "EndRT": 90.0, "MinFrag": 6})
        assert "SE.Resolution = 120000" in text
        assert "SE.StartCharge = 2" in text
        assert "SE.EndRT = 90.0" in text
        assert "SE.MinFrag = 6" in text

    def test_extra_params(self, tmp_path: Path) -> None:
        text = _umpire_params(tmp_path, {"extra_params": "SE.MS1PPM = 5.0"})
        assert "SE.MS1PPM = 5.0" in text
        assert len(re.findall(r"^SE\.MS1PPM", text, re.MULTILINE)) == 1


# ---------------------------------------------------------------------------
# P1-9 / P2-1 — TMT-Integrator hyperplex + previously undeclared keys
# ---------------------------------------------------------------------------


def _tmt_config(tmp_path: Path, overrides: dict | None = None) -> dict:
    src = tmp_path / "in"; src.mkdir(exist_ok=True)
    psm = src / "psm.tsv"; psm.write_text("Probability\n1\n")
    annot = src / "annot.txt"; annot.write_text("126 pool\n")
    out = _out(tmp_path)
    params = _defaults("tmtintegrator", {"annotation_file": str(annot)})
    if overrides:
        params.update(overrides)
    TOOL_SPECS["tmtintegrator"].build_command(params, (psm,), out)  # type: ignore[index]
    return yaml.safe_load((out / "tmt-i_config.yml").read_text())["tmtintegrator"]


class TestTmtIntegratorCoverage:
    def test_ghost_params_are_honored(self, tmp_path: Path) -> None:
        conf = _tmt_config(tmp_path, {"label_masses": 304.20715, "min_ntt": 2,
                                      "max_pep_prob_thres": 0.99, "glyco_qval": 0.01})
        assert conf["label_masses"] == 304.20715
        assert conf["min_ntt"] == 2
        assert conf["max_pep_prob_thres"] == 0.99
        assert conf["glyco_qval"] == 0.01

    def test_print_ref_int_and_glycan_composition_not_hardcoded(self, tmp_path: Path) -> None:
        conf = _tmt_config(tmp_path, {"print_RefInt": True, "use_glycan_composition": True})
        assert conf["print_RefInt"] is True
        assert conf["use_glycan_composition"] is True

    def test_hyperplex_and_report_shape(self, tmp_path: Path) -> None:
        conf = _tmt_config(tmp_path, {
            "medium_subplex": "18:pool", "heavy_subplex": "18:pool",
            "abn_type": 1, "min_resolution": 30000.0,
        })
        assert conf["medium_subplex"] == "18:pool"
        assert conf["heavy_subplex"] == "18:pool"
        assert conf["abn_type"] == 1
        assert conf["min_resolution"] == 30000.0

    def test_optional_keys_absent_by_default(self, tmp_path: Path) -> None:
        conf = _tmt_config(tmp_path)
        for key in ("medium_subplex", "heavy_subplex", "abn_type", "min_resolution",
                    "combined_protein"):
            assert key not in conf

    def test_extra_params_typed_via_yaml(self, tmp_path: Path) -> None:
        conf = _tmt_config(tmp_path, {"extra_params": "some_flag = true; some_int = 3"})
        assert conf["some_flag"] is True
        assert conf["some_int"] == 3

    def test_itraq4_label_mass_matches_fragpipe(self) -> None:
        assert hooks_module("tmtintegrator")._default_label_mass(4) == 144.10207


# ---------------------------------------------------------------------------
# P1-10 … P1-13 — Philosopher family
# ---------------------------------------------------------------------------


class TestPeptideProphetModels:
    def test_ptm_motif_models_and_thresholds(self, tmp_path: Path) -> None:
        f = _seed(tmp_path, "run.pepXML", "db.fasta")
        cmd = TOOL_SPECS["peptideprophet"].build_command(  # type: ignore[index]
            _defaults("peptideprophet", {"phospho": True, "glyc": True, "min_prob": 0.5,
                                         "min_pep_len": 9, "mass_width": 3.0,
                                         "ignore_charges": "1,5"}),
            (f["run.pepXML"], f["db.fasta"]), _out(tmp_path),
        )
        chain = _plans.chain(cmd)
        assert "--phospho" in chain
        assert "--glyc" in chain
        assert "--minprob 0.5" in chain
        assert "--minpeplen 9" in chain
        assert "--masswidth 3.0" in chain
        assert "--ignorechg 1,5" in chain


class TestPhilosopherDatabaseCoverage:
    def test_add_and_proteome_id(self, tmp_path: Path) -> None:
        f = _seed(tmp_path, "db.fasta", "extra.fasta")
        cmd = TOOL_SPECS["philosopher-database"].build_command(  # type: ignore[index]
            _defaults("philosopher-database", {
                "add_sequences": str(f["extra.fasta"]), "proteome_id": "UP000005640",
            }),
            (f["db.fasta"],), _out(tmp_path),
        )
        cmd = _plans.the_argv(cmd)
        pairs = list(zip(cmd, cmd[1:]))
        assert ("--add", str(f["extra.fasta"])) in pairs
        assert ("--id", "UP000005640") in pairs


class TestPhilosopherReportCoverage:
    def test_filter_thresholds_and_report_formats(self, tmp_path: Path) -> None:
        f = _seed(tmp_path, "interact.pep.xml", "db.fasta")
        cmd = TOOL_SPECS["philosopher-report"].build_command(  # type: ignore[index]
            _defaults("philosopher-report", {
                "pep_prob": 0.9, "prot_prob": 0.8, "min_pep_len": 8,
                "peptide_weight": 0.5, "map_mods": True, "report_mzid": True,
                "report_ionmobility": True,
            }),
            (f["interact.pep.xml"], f["db.fasta"]), _out(tmp_path),
        )
        chain = _plans.chain(cmd)
        assert "--pepProb 0.9" in chain
        assert "--protProb 0.8" in chain
        assert "--minPepLen 8" in chain
        assert "--weight 0.5" in chain
        assert "--mapmods" in chain
        assert "--mzid" in chain
        assert "--ionmobility" in chain


# ---------------------------------------------------------------------------
# P1-16 / P1-11 — Percolator + PTMProphet
# ---------------------------------------------------------------------------


class TestPercolatorCoverage:
    def _cmd(self, tmp_path: Path, overrides: dict) -> list[str]:
        f = _seed(tmp_path, "run.pin")
        return TOOL_SPECS["percolator"].build_command(  # type: ignore[index]
            _defaults("percolator", overrides), (f["run.pin"],), _out(tmp_path),
        )

    def test_pep_algorithm(self, tmp_path: Path) -> None:
        assert "--pava-pep" in self._cmd(tmp_path, {"pep_algorithm": "pava"})
        assert "--irls-pep" in self._cmd(tmp_path, {"pep_algorithm": "irls"})
        assert not any(f.endswith("-pep") for f in self._cmd(tmp_path, {}))

    def test_training_controls(self, tmp_path: Path) -> None:
        cmd = self._cmd(tmp_path, {"quick_validation": True, "nested_xval_bins": 5,
                                   "train_fdr_initial": 0.02, "default_direction": "hyperscore"})
        pairs = list(zip(cmd, cmd[1:]))
        assert "--quick-validation" in cmd
        assert ("--nested-xval-bins", "5") in pairs
        assert ("--train-fdr-initial", "0.02") in pairs
        assert ("--default-direction", "hyperscore") in pairs

    def test_pin_stays_last_positional(self, tmp_path: Path) -> None:
        cmd = self._cmd(tmp_path, {"extra_cmdline": "--no-analytics"})
        assert cmd[-1].endswith("run.pin")
        assert "--no-analytics" in cmd


class TestPtmProphetCoverage:
    def _cmd(self, tmp_path: Path, overrides: dict | None = None) -> list[str]:
        f = _seed(tmp_path, "interact.pep.xml", "run.mzML")
        return TOOL_SPECS["ptmprophet"].build_command(  # type: ignore[index]
            _defaults("ptmprophet", overrides),
            (f["interact.pep.xml"], f["run.mzML"]), _out(tmp_path),
        )

    def test_threads_is_tunable(self, tmp_path: Path) -> None:
        """`threads` replaces legacy `maxthreads`."""
        assert "threads" in TOOL_SPECS["ptmprophet"].param_defs
        assert "MAXTHREADS=8" in self._cmd(tmp_path, {"threads": 8})

    def test_order_sensitive_flags_precede_mods(self, tmp_path: Path) -> None:
        cmd = self._cmd(tmp_path, {"nostack": True, "lability": True,
                                   "massdiffmode": True, "denoise": True})
        mods_idx = next(i for i, a in enumerate(cmd) if a.startswith("STY:"))
        for flag in ("NOSTACK", "LABILITY", "MASSDIFFMODE", "DENOISE"):
            assert cmd.index(flag) < mods_idx, flag
        # MINPROB must follow the mods string (PTMProphet is order-sensitive).
        assert next(i for i, a in enumerate(cmd) if a.startswith("MINPROB=")) > mods_idx

    def test_tolerance_variants(self, tmp_path: Path) -> None:
        cmd = self._cmd(tmp_path, {"daltontol": 0.05, "ppmtol": 5.0, "maxfragz": -1,
                                   "cions": "y,z"})
        assert "DALTONTOL=0.05" in cmd
        assert "PPMTOL=5.0" in cmd
        assert "MAXFRAGZ=-1" in cmd
        assert "CIONS=y,z" in cmd


# ---------------------------------------------------------------------------
# P1-14 / P1-15 — EasyPQP + MSBooster
# ---------------------------------------------------------------------------


class TestEasyPqpCoverage:
    def _chain(self, tmp_path: Path, overrides: dict) -> str:
        src = tmp_path / "in"; src.mkdir(exist_ok=True)
        pep = src / "interact.pep.xml"; pep.write_text("x")
        psm = src / "psm.tsv"; psm.write_text("x")
        (src / "peptide.tsv").write_text("x")
        mz = src / "run.mzML"; mz.write_text("x")
        cmd = TOOL_SPECS["easypqp"].build_command(  # type: ignore[index]
            _defaults("easypqp", overrides), (pep, mz, psm), _out(tmp_path),
        )
        return _plans.chain(cmd)

    def test_rt_im_reference_alignment(self, tmp_path: Path) -> None:
        chain = self._chain(tmp_path, {"rt_reference": "/ref/irt.tsv", "rt_filter": "QC",
                                       "im_reference": "/ref/im.tsv",
                                       "rt_psm_fdr_threshold": 0.005, "min_peptides": 10})
        assert "--rt_reference /ref/irt.tsv" in chain
        assert "--rt_filter QC" in chain
        assert "--im_reference /ref/im.tsv" in chain
        assert "--rt_psm_fdr_threshold 0.005" in chain
        assert "--min_peptides 10" in chain

    def test_pi0_lambda_triplet(self, tmp_path: Path) -> None:
        chain = self._chain(tmp_path, {"pi0_lambda": "0.4 0 0"})
        assert "--pi0_lambda 0.4 0 0" in chain

    def test_pi0_lambda_validates(self, tmp_path: Path) -> None:
        with pytest.raises(ParamError, match="pi0_lambda"):
            self._chain(tmp_path, {"pi0_lambda": "0.4 0"})

    def test_proteotypic_and_consensus_toggles(self, tmp_path: Path) -> None:
        chain = self._chain(tmp_path, {"proteotypic": False, "consensus": False})
        assert "--no-proteotypic" in chain
        assert "--no-consensus" in chain

    def test_convert_unimod_controls(self, tmp_path: Path) -> None:
        chain = self._chain(tmp_path, {"unimod_xml": "/db/unimod.xml",
                                       "exclude_range": "-1.5,3.5",
                                       "enable_massdiff": True, "precision_digits": 4})
        assert "--unimod /db/unimod.xml" in chain
        assert "--exclude-range -1.5,3.5" in chain
        assert "--enable_massdiff" in chain
        assert "--precision_digits 4" in chain


class TestMsBoosterCoverage:
    def _params_text(self, tmp_path: Path, overrides: dict | None = None) -> str:
        src = tmp_path / "in"; src.mkdir(exist_ok=True)
        pin = src / "run.pin"; pin.write_text("x")
        mz = src / "run.mzML"; mz.write_text("x")
        fragger = src / "fragger.params"; fragger.write_text("x")
        out = _out(tmp_path)
        TOOL_SPECS["msbooster"].build_command(  # type: ignore[index]
            _defaults("msbooster", overrides), (pin, mz, fragger), out,
        )
        return (out / "msbooster_params.txt").read_text()

    def test_koina_and_tolerance(self, tmp_path: Path) -> None:
        text = self._params_text(tmp_path, {
            "use_koina": True, "koina_url": "https://koina.example/v2",
            "ppm_tolerance": 15.0, "instrument": "LUMOS",
            "fragmentation_type": "HCD", "find_best_rt_model": True,
        })
        assert "useKoina = true" in text
        assert "KoinaURL = https://koina.example/v2" in text
        assert "ppmTolerance = 15.0" in text
        assert "instrument = LUMOS" in text
        assert "FragmentationType = HCD" in text
        assert "findBestRtModel = true" in text

    def test_defaults_unchanged(self, tmp_path: Path) -> None:
        text = self._params_text(tmp_path)
        assert "useKoina = false" in text
        assert "KoinaURL = " in text
        assert "useDetect = false" in text
        assert "deletePreds = false" in text

    def test_extra_params(self, tmp_path: Path) -> None:
        text = self._params_text(tmp_path, {"extra_params": "numPinColumns = 90000"})
        assert "numPinColumns = 90000" in text


class TestOpairCoverage:
    def test_verbosity_and_extra(self, tmp_path: Path) -> None:
        src = tmp_path / "in"; src.mkdir(exist_ok=True)
        psm = src / "psm.tsv"; psm.write_text("x")
        mz = src / "run.mzML"; mz.write_text("x")
        cmd = TOOL_SPECS["opair"].build_command(  # type: ignore[index]
            _defaults("opair", {"verbosity": "minimal", "extra_cmdline": "-q 1"}),
            (psm, mz), _out(tmp_path),
        )
        chain = _plans.chain(cmd)
        assert "-v minimal" in chain
        assert "-q 1" in chain


# ---------------------------------------------------------------------------
# P2-1 — no build_command may read an undeclared parameter
# ---------------------------------------------------------------------------

# Injected by the runner / infrastructure rather than user-settable params.
_INFRA_KEYS = {
    "binary_path", "jar_path", "launcher_path", "batmass_jar_path",
    "grppr_jar_path", "classpath_extra", "dotnet_bin", "fragpipe_jar_path",
}

_EXTRA_SOURCES = {
    "msfragger-closed": ("_render_msfragger_closed_params",),
    "maxquant": ("_render_maxquant_mqpar",),
    # build_command only plans the steps; the search argv (all params) is built here
    "mspathfindert": ("_mspathfindert_argv",),
}


def _params_read_by(tool: str) -> set[str]:
    spec = TOOL_SPECS[tool]  # type: ignore[index]
    source = inspect.getsource(spec.build_command)
    for helper in _EXTRA_SOURCES.get(tool, ()):
        source += inspect.getsource(getattr(hooks_module(tool), helper))
    keys: set[str] = set()
    for pattern in (r'params\.get\(\s*[\'"]([A-Za-z0-9_]+)[\'"]',
                    r'params\[\s*[\'"]([A-Za-z0-9_]+)[\'"]\s*\]',
                    r'p\.get\(\s*[\'"]([A-Za-z0-9_]+)[\'"]',
                    r'p\[\s*[\'"]([A-Za-z0-9_]+)[\'"]\s*\]'):
        keys |= set(re.findall(pattern, source))
    return keys - _INFRA_KEYS


@pytest.mark.parametrize("tool", BU_TOOLS)
def test_no_ghost_parameters(tool: str) -> None:
    """A key read by build_command but missing from param_defs is unreachable:
    service.validate rejects it as UNKNOWN_PARAM, so it is a silent hardcode."""
    spec = TOOL_SPECS[tool]  # type: ignore[index]
    ghosts = sorted(_params_read_by(tool) - set(spec.param_defs))
    assert not ghosts, f"{tool} reads undeclared params: {ghosts}"


@pytest.mark.parametrize("tool", [
    "msfragger-closed", "ptmshepherd", "diaumpire", "msbooster", "tmtintegrator",
    "diann", "ionquant", "percolator", "ptmprophet", "opair", "easypqp",
    "freequant", "labelquant", "abacus",
])
def test_escape_hatch_declared(tool: str) -> None:
    """Tools whose option surface we cannot fully model must expose a hatch."""
    names = set(TOOL_SPECS[tool].param_defs)  # type: ignore[index]
    assert names & {"extra_params", "extra_cmdline",
                    "extra_convert_cmdline", "extra_library_cmdline"}, tool


class TestEscapeHatchHelpers:
    def test_extra_argv_respects_quotes(self) -> None:
        assert specs_mod._extra_argv("--a 'x y' --b") == ["--a", "x y", "--b"]

    def test_extra_argv_empty(self) -> None:
        assert specs_mod._extra_argv("") == []
        assert specs_mod._extra_argv(None) == []

    def test_extra_argv_rejects_unbalanced_quotes(self) -> None:
        with pytest.raises(ParamError):
            specs_mod._extra_argv("--a 'unterminated")

    def test_parse_extra_params(self) -> None:
        assert hookkit.parse_extra_params("a = 1\n# c\nb=2;c = x y") == {
            "a": "1", "b": "2", "c": "x y",
        }

    def test_parse_extra_params_requires_equals(self) -> None:
        with pytest.raises(ParamError, match="key = value"):
            hookkit.parse_extra_params("just_a_key")

    def test_merge_overrides_in_place(self) -> None:
        merged = hookkit.merge_config_lines(["a = 1", "b = 2"], "a = 9; c = 3")
        assert merged == ["a = 9", "b = 2", "c = 3"]


@pytest.mark.parametrize("tool", BU_TOOLS)
def test_version_metadata_matches_default_binary(tool: str) -> None:
    """Version strings drifted from the binaries that actually run
    (IonQuant 1.11.9 vs the 1.11.20 jar, Crystal-C 1.5.0 vs 1.5.10)."""
    spec = TOOL_SPECS[tool]  # type: ignore[index]
    expected = {
        "ionquant": ("1.11.20", "IonQuant-1.11.20.jar"),
        "crystalc": ("1.5.10", "original-crystalc-1.5.10.jar"),
    }
    if tool not in expected:
        pytest.skip("no binary-embedded version to compare")
    version, binary_name = expected[tool]
    assert spec.version == version
    assert spec.default_binary.endswith(binary_name)


# ---------------------------------------------------------------------------
# The reverse of test_no_ghost_parameters: a param that is declared but never
# read is just as broken — it renders a knob in the UI (and in describe_tool)
# that silently does nothing. This is how PTM-Shepherd's `n_glyco` stayed dead.
# ---------------------------------------------------------------------------

# Documented no-ops: kept only so existing graphs/templates still validate.
_KNOWN_INERT_PARAMS = {
    ("diann", "skip_quant"),
}


def _param_consuming_source(tool: str) -> str:
    spec = TOOL_SPECS[tool]  # type: ignore[index]
    source = inspect.getsource(spec.build_command)
    for helper in _EXTRA_SOURCES.get(tool, ()):
        source += inspect.getsource(getattr(hooks_module(tool), helper))
    for fn in (spec.hook("validate_inputs"), spec.hook("parse_progress")):
        try:
            source += inspect.getsource(fn)
        except (OSError, TypeError):  # builtins / lambdas
            pass
    # A steps declaration (tooldefs/<tool>/tool.yaml run.steps) names the params it
    # reads in its pieces; its build_command is generic executor code.
    run = yaml.safe_load((BUILTIN_DIR / tool / "tool.yaml").read_text())["run"]
    if run["kind"] == "steps":
        for step in run["steps"]["steps"]:
            for piece in step["args"]:
                head, _, rest = str(piece).partition(":")
                if head in ("flag", "opt", "present", "switch", "param", "extra"):
                    source += f' "{rest.rsplit(":", 1)[-1].rsplit("=", 1)[-1]}"'
    return source


def _sentinel_for(pd) -> object:
    """A legal value that differs from this param's default."""
    if pd.type == "bool":
        return not bool(pd.default)
    if pd.enum_values:
        for v in pd.enum_values:
            if v != pd.default:
                return v
        return pd.default
    if pd.type == "int":
        return int(pd.default or 0) + 7
    if pd.type == "float":
        return float(pd.default or 0) + 0.5
    if pd.type == "str_list":
        return ["_probe_"]
    return "_probe_sentinel_"


def _generically_emitted(tool: str) -> set[str]:
    """Params a generically-driven build_command emits without naming them.

    The literal-name scan below assumes hooks are written one param at a time.
    An auto-drafted toolpack instead sweeps ``params.items()`` and derives each
    flag from the param name, so nothing appears as a literal — yet every param
    is read. Answering that textually is impossible; answering it functionally
    is easy: build the command twice, once with defaults and once with the
    param removed, and see whether the argv changes.
    """
    spec = TOOL_SPECS[tool]  # type: ignore[index]
    if "params.items()" not in inspect.getsource(spec.build_command):
        return set()
    base = {n: pd.default for n, pd in spec.param_defs.items()}
    base["binary_path"] = spec.default_binary
    # One input per declared extension, so multi-slot tools bind every slot.
    import tempfile
    probe_root = Path(tempfile.mkdtemp())
    inputs = tuple(
        probe_root / f"in{i}{ext}"
        for i, ext in enumerate(spec.supported_input_extensions or (".dat",))
    )
    for p_ in inputs:
        p_.write_text("")

    def _shot(params: dict) -> tuple | None:
        """argv plus anything build_command wrote — a config-driven tool
        delivers its parameters through a rendered file, not through argv."""
        d = Path(tempfile.mkdtemp())
        try:
            argv = spec.build_command(dict(params), inputs, d)
        except Exception:
            return None
        written = tuple(sorted(
            (f.name, f.read_text(errors="ignore"))
            for f in d.rglob("*") if f.is_file()))
        # Absolute temp paths differ per call; compare only the shape.
        return (tuple(a.replace(str(d), "@out") for a in argv), written)

    full = _shot(base)
    if full is None:
        return set()
    emitted = set()
    for name, pd in spec.param_defs.items():
        # Perturb rather than remove: a param whose default is "" is skipped by
        # a generic emitter at its default, so deleting it changes nothing —
        # yet setting it very much does. The question is whether the VALUE
        # reaches argv, not whether the key's absence is noticed.
        probed = dict(base)
        probed[name] = _sentinel_for(pd)
        changed = _shot(probed)
        if changed is not None and changed != full:
            emitted.add(name)
    return emitted


@pytest.mark.parametrize("tool", sorted(TOOL_SPECS))
def test_no_declared_but_unread_parameters(tool: str) -> None:
    source = _param_consuming_source(tool)
    generic = _generically_emitted(tool)
    dead = sorted(
        name for name in TOOL_SPECS[tool].param_defs  # type: ignore[index]
        if name not in {"binary_path", "jar_path"}
        and (tool, name) not in _KNOWN_INERT_PARAMS
        and name not in generic
        and f'"{name}"' not in source
        and f"'{name}'" not in source
    )
    assert not dead, (
        f"{tool} declares params nothing reads: {dead} — they show up in "
        "describe_tool and the params form but change nothing"
    )


def test_msfragger_deisotope_knobs_are_live(tmp_path: Path) -> None:
    """Regression: both were declared while the renderer still wrote a
    hardcoded `deisotope = 1` / `deneutralloss = 1`."""
    text = _fragger_params_text(tmp_path, {"deisotope": 2, "deneutralloss": 0})
    assert "deisotope = 2" in text
    assert "deneutralloss = 0" in text
    default = _fragger_params_text(tmp_path)
    assert "deisotope = 1" in default and "deneutralloss = 1" in default
