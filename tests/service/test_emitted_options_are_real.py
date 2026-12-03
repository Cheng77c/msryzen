"""Every flag / config key we emit must be one the tool actually reads.

This is the guard for the worst defect class the 2026-07-24 audit found: a
command that passes every preflight check, exits 0, produces outputs — and is
silently wrong, because the tool ignored what we sent.

  * DIA-NN answers an unknown option with one WARNING line and runs anyway
    (we shipped ``--no-quant``, which does not exist).
  * PTM-Shepherd silently drops config keys it does not know (we shipped
    ``glyco_mode``; the jar reads ``run_glyco_mode``. Its own ``--config``
    template even prints ``diag_ions_normalize`` while the parser reads
    ``glyco_diag_ions_normalize``).

No amount of input/param validation catches those. The only defence is to diff
what we emit against the tool's own advertised surface, which is what this test
does. Fixtures live in ``fixtures/tool_option_surface/`` — each file records the
capture command in its header; regenerate them (and re-verify) on a tool upgrade.
"""
from __future__ import annotations


import re
from pathlib import Path
from tests.service._plans import main_argvs

import pytest
import yaml

from topdown_agent.service.specs import TOOL_SPECS

pytestmark = pytest.mark.usefixtures("roomy_host_memory")

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "tool_option_surface"

# Flags the JVM / dotnet / bash wrapper owns — not the tool's option surface.
_LAUNCHER_FLAGS = re.compile(
    r"^(?:-X(?:mx|ms|ss)\d|-[D][^=]+=|-cp$|-jar$|-c$|-classpath$)"
)


def _surface(name: str) -> set[str]:
    path = FIXTURES / name
    assert path.is_file(), f"missing option-surface fixture: {name}"
    return {
        line.strip() for line in path.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    }


def _defaults(tool: str, overrides: dict | None = None) -> dict:
    spec = TOOL_SPECS[tool]  # type: ignore[index]
    base = {n: p.default for n, p in spec.param_defs.items() if p.default is not None}
    if overrides:
        base.update(overrides)
    return base


def _seed(tmp_path: Path, *names: str) -> dict[str, Path]:
    src = tmp_path / "in"
    src.mkdir(exist_ok=True)
    out: dict[str, Path] = {}
    for name in names:
        p = src / name
        if name.endswith((".fasta", ".fas")):
            p.write_text(">rev_sp|X\nPEPTIDEK\n>sp|X\nPEPTIDEK\n")
        elif name.endswith(".d"):
            p.mkdir(exist_ok=True)
        else:
            p.write_text("x\n")
        out[name] = p
    return out


def _out(tmp_path: Path) -> Path:
    d = tmp_path / "out"
    d.mkdir(exist_ok=True)
    return d


def _emitted_flags(argv: list[str]) -> set[str]:
    """Option tokens in an argv, minus launcher flags and negative numbers."""
    flags: set[str] = set()
    for token in argv:
        token = str(token)
        if not token.startswith("-") or token == "-":
            continue
        if _LAUNCHER_FLAGS.match(token):
            continue
        if re.match(r"^-\d", token):  # a negative number, not a flag
            continue
        flags.add(token.split("=", 1)[0])
    return flags


def test_launcher_flag_filter_only_ignores_real_launcher_tokens() -> None:
    emitted = _emitted_flags([
        "tool",
        "-Xmx16G",
        "-Dlibs.thermo.dir=/opt/thermo",
        "-cp",
        "a.jar:b.jar",
        "-Xfuture-tool-flag",
        "-Dtool-flag",
    ])

    assert "-Xmx16G" not in emitted
    assert "-Dlibs.thermo.dir" not in emitted
    assert "-cp" not in emitted
    assert "-Xfuture-tool-flag" in emitted
    assert "-Dtool-flag" in emitted


def _chain_stages(argv) -> list[list[str]]:
    """A built command's programs: a step plan's steps, or the one argv."""
    return main_argvs(argv)


def _config_keys(text: str) -> set[str]:
    return {
        m.group(1) for line in text.splitlines()
        if not line.strip().startswith("#")
        for m in [re.match(r"^\s*([A-Za-z0-9_.\-]+)\s*=", line)] if m
    }


# ---------------------------------------------------------------------------
# CLI tools — every emitted flag must exist in the tool's --help
# ---------------------------------------------------------------------------


class TestCliFlagsExist:
    def _assert(self, tool: str, argv: list[str], surface_file: str,
                stage_index: int | None = None) -> None:
        stages = _chain_stages(argv)
        argvs = stages if stage_index is None else [stages[stage_index]]
        emitted = set().union(*(_emitted_flags(a) for a in argvs)) if argvs else set()
        unknown = sorted(emitted - _surface(surface_file))
        assert not unknown, (
            f"{tool} emits option(s) the tool does not advertise: {unknown} "
            f"(surface: {surface_file})"
        )

    def test_diann_every_flag_is_real(self, tmp_path: Path) -> None:
        """Turn every DIA-NN switch on at once so the whole emitted surface is
        covered in one build."""
        f = _seed(tmp_path, "run.mzML", "lib.tsv", "db.fasta")
        params = _defaults("diann", {
            "library_path": str(f["lib.tsv"]), "fasta_path": str(f["db.fasta"]),
            "mbr": True, "matrices": True, "relaxed_protein_inference": True,
            "no_protein_inference": True, "no_quant_files": True, "quant_only": True,
            "fasta_search": True, "gen_spec_lib": True, "predictor": True,
            "cut": "K*,R*", "missed_cleavages": 2, "min_pep_len": 7, "max_pep_len": 30,
            "min_pr_mz": 300.0, "max_pr_mz": 1800.0, "min_pr_charge": 1,
            "max_pr_charge": 4, "min_fr_mz": 200.0, "max_fr_mz": 1800.0,
            "met_excision": True, "unimod4": True, "unimod35": True, "max_var_mods": 2,
            "var_mods": "UniMod:21,79.966331,STY", "mass_acc": 15.0,
            "mass_acc_ms1": 12.0, "scan_window": 8, "smart_profiling": True,
            "peak_center": True, "no_ifs_removal": True, "no_maxlfq": True,
            "no_normalization": True, "pg_level": 2, "il_eq": True, "reannotate": True,
            "temp_dir": "diann_tmp", "out_lib": str(tmp_path / "lib.out.tsv"),
        })
        argv = TOOL_SPECS["diann"].build_command(  # type: ignore[index]
            params, (f["run.mzML"],), _out(tmp_path))
        self._assert("diann", argv, "diann.flags")

    def test_diann_rejects_the_removed_no_quant(self, tmp_path: Path) -> None:
        """Belt and braces: the option that started this guard stays gone."""
        assert "--no-quant" not in _surface("diann.flags")

    def test_ionquant_every_flag_is_real(self, tmp_path: Path) -> None:
        src = tmp_path / "in"; src.mkdir(exist_ok=True)
        mz = src / "run.mzML"; mz.write_text("<mzML/>")
        psm = src / "psm.tsv"; psm.write_text("Assigned Modifications\n")
        params = _defaults("ionquant", {
            "mbr": True, "perform_isoquant": True, "annotation_file": str(src / "a.txt"),
            "ionmobility": True, "imtol": 0.03, "isotol_ppm": 12.0, "minions": 2,
            "minexps": 1, "minfreq": 0.5, "topn_ions": 3, "uniqueness": 1,
            "intensitymode": 1, "locprob": 0.75, "excludemods": "K42.0106",
            "ibaq": True, "writeindex": True, "site_reports": True,
            "mbrrttol": 1.0, "mbrimtol": 0.05, "mbrtoprun": 10, "mbrmincorr": 0.5,
            "ionfdr": 0.01, "peptidefdr": 1.0, "proteinfdr": 1.0,
            "light_labels": "K0.0", "medium_labels": "K4.0", "heavy_labels": "K8.014199",
            "label_formula": "C(2)H(2)O", "requantify": True,
        })
        argv = TOOL_SPECS["ionquant"].build_command(  # type: ignore[index]
            params, (mz, psm), _out(tmp_path))
        self._assert("ionquant", argv, "ionquant.flags")

    def test_percolator_every_flag_is_real(self, tmp_path: Path) -> None:
        f = _seed(tmp_path, "run.pin", "db.fasta")
        params = _defaults("percolator", {
            "picked_protein_fasta": str(f["db.fasta"]), "only_psms": False,
            "post_processing_tdc": True, "quick_validation": True,
            "nested_xval_bins": 5, "train_fdr_initial": 0.02,
            "train_best_positive": True, "default_direction": "hyperscore",
            "init_weights": str(tmp_path / "w.tsv"), "static_weights": True,
            "unit_norm": True, "test_each_iteration": True, "pep_algorithm": "pava",
            "output_retention_time": True, "pepxml_output": str(tmp_path / "o.pep.xml"),
            "protein_enzyme": "trypsin", "protein_report_fragments": True,
            "protein_report_duplicates": True, "spectral_counting_fdr": 0.05,
            "no_terminate": True, "verbose": 2,
        })
        argv = TOOL_SPECS["percolator"].build_command(  # type: ignore[index]
            params, (f["run.pin"],), _out(tmp_path))
        self._assert("percolator", argv, "percolator.flags")

    def test_diatracer_every_flag_is_real(self, tmp_path: Path) -> None:
        f = _seed(tmp_path, "sample.d")
        argv = TOOL_SPECS["diatracer"].build_command(  # type: ignore[index]
            _defaults("diatracer", {"writeInter": True}), (f["sample.d"],), _out(tmp_path))
        self._assert("diatracer", argv, "diatracer.flags")

    def test_msconvert_every_flag_is_real(self, tmp_path: Path) -> None:
        f = _seed(tmp_path, "sample.raw")
        params = _defaults("msconvert", {
            "precision": 32, "zlib": True, "verbose": True, "extension": "mzML",
            "mz_precision": 64, "inten_precision": 32, "mz_truncation": 3,
            "inten_truncation": 2, "numpress_linear": True, "numpress_pic": True,
            "numpress_slof": True, "numpress_all": True, "numpress_linear_abs_tol": 1e-5,
            "mz_delta": True, "inten_delta": True, "mz_linear": True, "inten_linear": True,
            "noindex": True, "single_threaded": True, "continue_on_error": True,
            "merge": True, "combine_ion_mobility_spectra": True, "dda_processing": True,
            "gzip": True, "sim_as_spectra": True, "srm_as_spectra": True,
            "ignore_calibration_scans": True, "accept_zero_length_spectra": True,
            "ignore_missing_zero_samples": True, "ignore_unknown_instrument_error": True,
            "strip_location_from_source_files": True, "strip_version_from_software": True,
            "outfile": "out.mzML", "contact_info": str(tmp_path / "c.txt"),
            "filelist": str(tmp_path / "f.txt"), "config_file": str(tmp_path / "cfg.txt"),
            "mzmlb_chunk_size": 1, "mzmlb_compression_level": 4, "run_index_set": "1",
        })
        argv = TOOL_SPECS["msconvert"].build_command(  # type: ignore[index]
            params, (f["sample.raw"],), _out(tmp_path))
        self._assert("msconvert", argv, "msconvert.flags")

    def test_msconvert_zlib_off_flag_is_real(self, tmp_path: Path) -> None:
        # `wine msconvert.exe --help`: "-z [ --zlib ] [=arg(=1)] ... (add =off to disable
        # compression)"; run on 3.0.25323 it gives Compression-None / MS:1000576.
        f = _seed(tmp_path, "sample.raw")
        argv = TOOL_SPECS["msconvert"].build_command(  # type: ignore[index]
            _defaults("msconvert", {"zlib": False}), (f["sample.raw"],), _out(tmp_path))
        assert "--zlib=off" in argv
        self._assert("msconvert", argv, "msconvert.flags")

    def test_philosopher_database_flags_are_real(self, tmp_path: Path) -> None:
        f = _seed(tmp_path, "db.fasta", "extra.fasta")
        params = _defaults("philosopher-database", {
            "contam_prefix": True, "isoform": True, "reviewed": True,
            "add_sequences": str(f["extra.fasta"]), "proteome_id": "UP000005640",
        })
        argv = TOOL_SPECS["philosopher-database"].build_command(  # type: ignore[index]
            params, (f["db.fasta"],), _out(tmp_path))
        self._assert("philosopher-database", argv, "philosopher-database.flags")

    def test_peptideprophet_flags_are_real(self, tmp_path: Path) -> None:
        f = _seed(tmp_path, "run.pepXML", "db.fasta")
        params = _defaults("peptideprophet", {
            "min_prob": 0.5, "min_pep_len": 9, "mass_width": 3.0, "clevel": 1,
            "enzyme": "trypsin", "ignore_charges": "1,5", "phospho": True, "glyc": True,
            "expectscore": True, "no_mass_model": True, "no_nmc_model": True,
            "no_ntt_model": True,
        })
        argv = TOOL_SPECS["peptideprophet"].build_command(  # type: ignore[index]
            params, (f["run.pepXML"], f["db.fasta"]), _out(tmp_path))
        # stage 0 is `philosopher database`, stage 1 is `philosopher peptideprophet`
        stages = _chain_stages(argv)
        db_unknown = sorted(_emitted_flags(stages[0]) - _surface("philosopher-database.flags"))
        pp_unknown = sorted(_emitted_flags(stages[1]) - _surface("philosopher-peptideprophet.flags"))
        assert not db_unknown, f"database stage emits unknown flags: {db_unknown}"
        assert not pp_unknown, f"peptideprophet stage emits unknown flags: {pp_unknown}"

    def test_iprophet_flags_are_real(self, tmp_path: Path) -> None:
        f = _seed(tmp_path, "interact.pep.xml")
        params = _defaults("iprophet", {
            "min_prob": 0.5, "length": True, "sharpnse": True, "no_fpkm": True,
            "no_nrs": True, "no_nse": True, "no_nsi": True, "no_nsm": True,
            "no_nsp": True, "no_nss": True,
        })
        argv = TOOL_SPECS["iprophet"].build_command(  # type: ignore[index]
            params, (f["interact.pep.xml"],), _out(tmp_path))
        self._assert("iprophet", argv, "philosopher-iprophet.flags")

    def test_proteinprophet_flags_are_real(self, tmp_path: Path) -> None:
        f = _seed(tmp_path, "interact.pep.xml")
        params = _defaults("proteinprophet", {
            "iprophet": True, "no_nsp": True, "subgroups": True, "unmapped": True,
        })
        argv = TOOL_SPECS["proteinprophet"].build_command(  # type: ignore[index]
            params, (f["interact.pep.xml"],), _out(tmp_path))
        self._assert("proteinprophet", argv, "philosopher-proteinprophet.flags")

    def test_philosopher_report_chain_flags_are_real(self, tmp_path: Path) -> None:
        f = _seed(tmp_path, "interact.pep.xml", "db.fasta")
        params = _defaults("philosopher-report", {
            "picked": True, "sequential": True, "report_decoys": True,
            "report_msstats": True, "remove_contam": True, "pep_prob": 0.9,
            "prot_prob": 0.8, "min_pep_len": 8, "peptide_weight": 0.5,
            "two_dimensional": True, "group_filter": True, "map_mods": True,
            "print_models": True, "report_mzid": True, "report_ionmobility": True,
            "report_prefix": True,
        })
        argv = TOOL_SPECS["philosopher-report"].build_command(  # type: ignore[index]
            params, (f["interact.pep.xml"], f["db.fasta"]), _out(tmp_path))
        stages = _chain_stages(argv)
        by_subcommand = {
            "database": "philosopher-database.flags",
            "proteinprophet": "philosopher-proteinprophet.flags",
            "filter": "philosopher-filter.flags",
            "report": "philosopher-report.flags",
        }
        seen = set()
        for stage in stages:
            sub = next((a for a in stage if a in by_subcommand), None)
            assert sub, f"unrecognised chain stage: {stage[:3]}"
            seen.add(sub)
            unknown = sorted(_emitted_flags(stage) - _surface(by_subcommand[sub]))
            assert not unknown, f"{sub} stage emits unknown flags: {unknown}"
        assert seen == set(by_subcommand), f"chain lost a stage: {sorted(seen)}"

    def test_easypqp_flags_are_real(self, tmp_path: Path) -> None:
        src = tmp_path / "in"; src.mkdir(exist_ok=True)
        pep = src / "interact.pep.xml"; pep.write_text("x")
        psm = src / "psm.tsv"; psm.write_text("x")
        (src / "peptide.tsv").write_text("x")
        mz = src / "run.mzML"; mz.write_text("x")
        params = _defaults("easypqp", {
            "enable_specific_losses": True, "enable_unspecific_losses": True,
            "enable_unannotated": True, "enable_massdiff": True,
            "unimod_xml": str(src / "unimod.xml"), "exclude_range": "-1.5,3.5",
            "precision_digits": 4, "rt_reference": str(src / "irt.tsv"),
            "rt_filter": "QC", "im_reference": str(src / "im.tsv"), "im_filter": "QC",
            "rt_psm_fdr_threshold": 0.001, "im_psm_fdr_threshold": 0.001,
            "min_peptides": 5, "pi0_lambda": "0.1 0.5 0.05", "proteotypic": False,
            "consensus": False, "nofdr": True, "diannpqp": True,
        })
        argv = TOOL_SPECS["easypqp"].build_command(  # type: ignore[index]
            params, (pep, mz, psm), _out(tmp_path))
        for stage in _chain_stages(argv):
            if stage and stage[0] == "mkdir":
                continue
            surface = ("easypqp-convert.flags" if "convert" in stage
                       else "easypqp-library.flags")
            unknown = sorted(_emitted_flags(stage) - _surface(surface))
            assert not unknown, f"{surface} stage emits unknown flags: {unknown}"

    def test_easypqp_convertpsm_flags_are_real(self, tmp_path: Path) -> None:
        """`speclibgen.convert-psm=true` swaps in a different subcommand whose
        option surface is NOT a superset of `convert`'s (it has --psm,
        --decoy_prefix, --labile_mods, --max_glycan_q; it has no --pepxml)."""
        src = tmp_path / "in"; src.mkdir(exist_ok=True)
        psm = src / "psm.tsv"; psm.write_text("x")
        (src / "peptide.tsv").write_text("x")
        mz = src / "run.mzML"; mz.write_text("x")
        params = _defaults("easypqp", {
            "convert_from_psm": True, "labile_mods": "nglyc+",
            "max_glycan_q": 0.01, "decoy_prefix": "rev_",
            "enable_specific_losses": True, "enable_unspecific_losses": True,
            "enable_unannotated": True, "enable_massdiff": True,
            "unimod_xml": str(src / "unimod.xml"), "exclude_range": "-1.5,3.5",
            "precision_digits": 4,
        })
        argv = TOOL_SPECS["easypqp"].build_command(  # type: ignore[index]
            params, (mz, psm), _out(tmp_path))
        stages = [s for s in _chain_stages(argv) if s and s[0] != "mkdir"]
        assert any("convertpsm" in s for s in stages)
        for stage in stages:
            surface = ("easypqp-convertpsm.flags" if "convertpsm" in stage
                       else "easypqp-library.flags")
            unknown = sorted(_emitted_flags(stage) - _surface(surface))
            assert not unknown, f"{surface} stage emits unknown flags: {unknown}"

    def test_opair_flags_are_real(self, tmp_path: Path) -> None:
        src = tmp_path / "in"; src.mkdir(exist_ok=True)
        psm = src / "psm.tsv"; psm.write_text("x")
        mz = src / "run.mzML"; mz.write_text("x")
        params = _defaults("opair", {"filter_oxonium": True,
                                     "oxonium_filter_file": str(src / "oxo.tsv")})
        argv = TOOL_SPECS["opair"].build_command(  # type: ignore[index]
            params, (psm, mz), _out(tmp_path))
        # last stage is the dotnet CMD.dll call; earlier ones are cp / java PairScans
        stage = _chain_stages(argv)[-1]
        unknown = sorted(_emitted_flags(stage) - _surface("opair.flags"))
        assert not unknown, f"opair emits unknown flags: {unknown}"


# ---------------------------------------------------------------------------
# params-file tools — every emitted key must be one the tool parses
# ---------------------------------------------------------------------------


class TestConfigKeysExist:
    def _assert_keys(self, tool: str, text: str, surface_file: str) -> None:
        unknown = sorted(_config_keys(text) - _surface(surface_file))
        assert not unknown, (
            f"{tool} writes config key(s) the tool never reads: {unknown} "
            f"(surface: {surface_file}). Silently ignored keys are how the "
            f"glyco_mode / diag_ions_normalize bugs happened."
        )

    def test_msfragger_keys_are_real(self, tmp_path: Path) -> None:
        f = _seed(tmp_path, "run.mzML", "db.fasta")
        out = _out(tmp_path)
        params = _defaults("msfragger-closed", {
            "database_path": str(f["db.fasta"]), "binary_path": "/opt/msfragger.jar",
            "tmt_label_mass": 229.16293, "variable_mods": "79.966331 STY 3",
            "enzyme_name_2": "lysc", "fixed_mods": "add_S_serine = 79.96633",
            "labile_search_mode": "nglycan", "Y_type_masses": "0/203.07937",
            "diagnostic_fragments": "204.086646", "remainder_fragment_masses": "203.07937",
        })
        TOOL_SPECS["msfragger-closed"].build_command(  # type: ignore[index]
            params, (f["run.mzML"],), out)
        self._assert_keys("msfragger-closed", (out / "fragger.params").read_text(),
                          "msfragger-closed.keys")

    def test_ptmshepherd_keys_are_real(self, tmp_path: Path) -> None:
        f = _seed(tmp_path, "psm.tsv", "sample.mzML", "db.fasta")
        out = _out(tmp_path)
        params = _defaults("ptmshepherd", {
            "glyco_mode": True, "run_diagmine_mode": True, "run_diagextract_mode": True,
            "glycodatabase": "HexNAc(2)Hex(3)",
        })
        TOOL_SPECS["ptmshepherd"].build_command(  # type: ignore[index]
            params, (f["psm.tsv"], f["sample.mzML"], f["db.fasta"]), out)
        self._assert_keys("ptmshepherd", (out / "ptmshepherd_config.txt").read_text(),
                          "ptmshepherd.keys")

    def test_diaumpire_keys_are_real(self, tmp_path: Path) -> None:
        f = _seed(tmp_path, "run.mzML")
        out = _out(tmp_path)
        TOOL_SPECS["diaumpire"].build_command(  # type: ignore[index]
            _defaults("diaumpire"), (f["run.mzML"],), out)
        self._assert_keys("diaumpire", (out / "diaumpire_se.params").read_text(),
                          "diaumpire.keys")

    def test_msbooster_keys_are_real(self, tmp_path: Path) -> None:
        src = tmp_path / "in"; src.mkdir(exist_ok=True)
        pin = src / "run.pin"; pin.write_text("x")
        mz = src / "run.mzML"; mz.write_text("x")
        fragger = src / "fragger.params"; fragger.write_text("x")
        out = _out(tmp_path)
        params = _defaults("msbooster", {
            "use_koina": True, "koina_url": "https://koina.example/v2",
            "ppm_tolerance": 15.0, "instrument": "LUMOS", "features": "unweighted_spectral_entropy",
            "find_best_rt_model": True, "find_best_spectra_model": True,
            "find_best_im_model": True, "use_detect": True, "delete_predictions": True,
        })
        TOOL_SPECS["msbooster"].build_command(params, (pin, mz, fragger), out)  # type: ignore[index]
        self._assert_keys("msbooster", (out / "msbooster_params.txt").read_text(),
                          "msbooster.keys")

    def test_crystalc_keys_are_real(self, tmp_path: Path) -> None:
        f = _seed(tmp_path, "run.pepXML", "db.fasta", "run.mzML")
        out = _out(tmp_path)
        TOOL_SPECS["crystalc"].build_command(  # type: ignore[index]
            _defaults("crystalc"), (f["run.pepXML"], f["db.fasta"], f["run.mzML"]), out)
        self._assert_keys("crystalc", (out / "crystalc.params").read_text(),
                          "crystalc.keys")

    def test_tmtintegrator_keys_are_real(self, tmp_path: Path) -> None:
        src = tmp_path / "in"; src.mkdir(exist_ok=True)
        psm = src / "psm.tsv"; psm.write_text("Probability\n1\n")
        annot = src / "annot.txt"; annot.write_text("126 pool\n")
        out = _out(tmp_path)
        params = _defaults("tmtintegrator", {
            "annotation_file": str(annot), "medium_subplex": "18:pool",
            "heavy_subplex": "18:pool", "abn_type": 1, "min_resolution": 30000.0,
            "combined_protein": str(src / "combined_protein.tsv"),
        })
        TOOL_SPECS["tmtintegrator"].build_command(params, (psm,), out)  # type: ignore[index]
        conf = yaml.safe_load((out / "tmt-i_config.yml").read_text())["tmtintegrator"]
        unknown = sorted(set(conf) - _surface("tmtintegrator.keys"))
        assert not unknown, f"tmtintegrator writes unknown YAML keys: {unknown}"


# ---------------------------------------------------------------------------
# The fixtures themselves
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fixture", sorted(p.name for p in FIXTURES.glob("*")))
def test_fixture_records_its_provenance(fixture: str) -> None:
    """Each surface file must say how it was captured — otherwise nobody can
    re-verify it after a tool upgrade."""
    head = (FIXTURES / fixture).read_text().splitlines()[0]
    assert head.startswith("#") and len(head) > 20, (
        f"{fixture} must start with a comment naming the capture command"
    )
