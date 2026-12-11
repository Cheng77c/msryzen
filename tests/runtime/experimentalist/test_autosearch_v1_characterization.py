"""Characterization tests pinning AutoSearch v1 search space, knobs, and stage plans.

These tests lock the pre-refactor contract for top-down search and deconvolution
tuning (knobs, bounds, flags, conditions, modes, scheduler order, acquire plans,
and execute command construction) so refactoring to registry + tuning.yml keeps
behavior identical.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from topdown_agent.runtime.experimentalist import (
    config as exp_config,
)
from topdown_agent.runtime.experimentalist import (
    fdr,
    knobs,
    scheduler,
    search_space,
)
from topdown_agent.runtime.experimentalist import (
    trials as T,
)
from topdown_agent.runtime.experimentalist.checkpoint import RunState
from topdown_agent.runtime.experimentalist.controller import StageOutput
from topdown_agent.runtime.experimentalist.factory import make_stages
from topdown_agent.runtime.experimentalist.knobs import ParamClass
from topdown_agent.runtime.experimentalist.knowledge_router import _ROUTES, KnowledgeRouter
from topdown_agent.runtime.experimentalist.scratch import ScratchPad
from topdown_agent.runtime.experimentalist.stages import acquire, execute, execute_io
from topdown_agent.runtime.experimentalist.stages.llm import prompts, schemas
from topdown_agent.runtime.experimentalist.stages.llm._ctx import SweepContext

_T = ParamClass.TUNABLE
_L = ParamClass.LOW_LEVERAGE
_D = ParamClass.FIXED_DATASET
_I = ParamClass.FIXED_INFRA

_EXPECTED_SEARCH_KNOBS: tuple[tuple[Any, ...], ...] = (
    ("num_shift", _T, "--num-shift", "int", 1, 0, 2, (0, 1, 2), (), (1, 2), ()),
    ("mass_error_tolerance", _T, "--mass-error-tolerance", "int", 10, 1, 50, (), (), (10, 5, 15, 3, 20), ()),
    ("approximate_spectra", _T, "--approximate-spectra", "bool", False, None, None, (True, False), (), (True,), ()),
    (
        "proteoform_type",
        _T,
        "--proteoform-type",
        "list",
        "COMPLETE,PREFIX,SUFFIX,INTERNAL",
        None,
        None,
        (),
        ("COMPLETE", "PREFIX", "SUFFIX", "INTERNAL"),
        ("COMPLETE,PREFIX,SUFFIX,INTERNAL",),
        (),
    ),
    (
        "n_terminal_form",
        _T,
        "--n-terminal-form",
        "list",
        "NONE,NME,NME_ACETYLATION,M_ACETYLATION",
        None,
        None,
        (),
        ("NONE", "NME", "NME_ACETYLATION", "M_ACETYLATION"),
        ("NONE,NME,NME_ACETYLATION,M_ACETYLATION",),
        (),
    ),
    ("min_shift", _T, "--min-shift", "float", -500.0, -5000.0, -100.0, (), (), (-500.0, -2000.0), ("num_shift",)),
    ("max_shift", _T, "--max-shift", "float", 500.0, 100.0, 5000.0, (), (), (500.0, 2000.0, 3000.0), ("num_shift",)),
    ("ptm_strategy", _T, None, "symbolic", "unknown_only", None, None, (), (), (), ()),
    ("variable_ptms", _T, None, "symbolic", None, None, None, (), (), (), ("num_shift",)),
    ("variable_ptm_num", _T, "--variable-ptm-num", "int", 3, 1, 5, (), (), (3, 1, 5), ("ptm_strategy",)),
    (
        "miscore_threshold",
        _T,
        "--miscore-threshold",
        "float",
        0.15,
        0.0,
        1.0,
        (),
        (),
        (0.15, 0.05, 0.4),
        ("num_shift",),
    ),
    ("proteoform_error_tolerance", _L, "--proteoform-error-tolerance", "float", 1.2, 0.1, 20.0, (), (), (), ()),
    ("activation", _D, "--activation", "str", "FILE", None, None, ("CID", "ETD", "HCD", "UVPD", "FILE"), (), (), ()),
    ("fixed_mod", _T, "--fixed-mod", "str", None, None, None, (None, "C57", "C58"), (), ("C57",), ()),
    ("num_combined_spectra", _D, "--num-combined-spectra", "int", 1, 1, 10, (), (), (), ()),
    ("spectrum_cutoff_type", _I, "--spectrum-cutoff-type", "str", "FDR", None, None, (), (), (), ()),
    ("spectrum_cutoff_value", _I, "--spectrum-cutoff-value", "float", 0.01, None, None, (), (), (), ()),
    ("proteoform_cutoff_type", _I, "--proteoform-cutoff-type", "str", "FDR", None, None, (), (), (), ()),
    ("proteoform_cutoff_value", _I, "--proteoform-cutoff-value", "float", 0.01, None, None, (), (), (), ()),
    ("decoy", _I, "--decoy", "bool", True, None, None, (), (), (), ()),
    ("keep_decoy_ids", _I, "--keep-decoy-ids", "bool", True, None, None, (), (), (), ()),
    ("no_topfd_feature", _I, "--no-topfd-feature", "bool", False, None, None, (), (), (), ()),
    ("lookup_table", _I, "--lookup-table", "bool", False, None, None, (), (), (), ()),
    ("threads", _I, "--thread-number", "int", 1, None, None, (), (), (), ()),
)

_EXPECTED_DECONV_KNOBS: tuple[tuple[Any, ...], ...] = (
    ("ms_two_sn_ratio", _T, "--ms-two-sn-ratio", "float", 1.0, 0.5, 5.0, (), (), (1.0, 2.0, 3.0), ()),
    ("ms_one_sn_ratio", _T, "--ms-one-sn-ratio", "float", 3.0, 0.5, 10.0, (), (), (3.0, 1.5, 5.0), ()),
    ("ecscore_cutoff", _T, "--ecscore-cutoff", "float", 0.1, 0.0, 0.9, (), (), (0.1, 0.0, 0.3), ()),
    ("env_cnn_cutoff", _T, "--env-cnn-cutoff", "float", 0.0, 0.0, 0.9, (), (), (0.0, 0.2, 0.5), ("use_msdeconv",)),
    ("mz_error", _T, "--mz-error", "float", 0.02, 0.005, 0.05, (), (), (0.02, 0.01, 0.03), ()),
    ("max_charge", _T, "--max-charge", "int", 30, 10, 60, (), (), (30, 45), ()),
    ("max_mass", _T, "--max-mass", "float", 50000.0, 10000.0, 100000.0, (), (), (50000.0, 70000.0), ()),
    ("min_scan_number", _T, "--min-scan-number", "int", 1, 1, 3, (1, 2, 3), (), (1, 2), ()),
    ("use_msdeconv", _T, "--msdeconv", "bool", False, None, None, (True, False), (), (True,), ()),
    ("disable_frag_num_filtering", _T, "-d", "bool", False, None, None, (True, False), (), (True,), ()),
    ("single_scan_noise", _T, "--single-scan-noise", "bool", False, None, None, (True, False), (), (True,), ()),
    ("precursor_window", _L, "--precursor-window", "float", 3.0, 1.0, 6.0, (), (), (), ()),
    ("split_intensity_ratio", _L, "--split-intensity-ratio", "float", 2.5, 1.0, 10.0, (), (), (), ()),
    (
        "disable_additional_feature_search",
        _L,
        "--disable-additional-feature-search",
        "bool",
        False,
        None,
        None,
        (),
        (),
        (),
        (),
    ),
    (
        "activation",
        _D,
        "--activation",
        "str",
        "FILE",
        None,
        None,
        ("CID", "ETD", "HCD", "MPD", "UVPD", "FILE"),
        (),
        (),
        (),
    ),
    ("missing_level_one", _D, "--missing-level-one", "bool", False, None, None, (), (), (), ()),
    ("threads", _I, "--thread-number", "int", 1, None, None, (), (), (), ()),
    ("skip_html_folder", _I, "--skip-html-folder", "bool", False, None, None, (), (), (), ()),
)


def _knob_tuple(k: knobs.Knob) -> tuple[Any, ...]:
    return (k.param, k.cls, k.flag, k.type, k.default, k.min, k.max, k.choices, k.members, k.ladder, k.confounds)


def test_toppic_and_topfd_knob_tables_match_exact_contract() -> None:
    assert knobs.TOOLS == ("topfd", "toppic")
    assert tuple(_knob_tuple(k) for k in knobs.KNOBS) == _EXPECTED_SEARCH_KNOBS
    assert tuple(_knob_tuple(k) for k in knobs.TOPFD_KNOBS) == _EXPECTED_DECONV_KNOBS
    assert all(k.tool == "toppic" and k.heuristic.strip() for k in knobs.KNOBS)
    assert all(k.tool == "topfd" and k.heuristic.strip() for k in knobs.TOPFD_KNOBS)
    assert knobs.knobs_for("toppic") == knobs.KNOBS
    assert knobs.knobs_for("topfd") == knobs.TOPFD_KNOBS
    assert knobs.knobs_for("unknown") == ()


def test_search_space_derived_maps_and_conditions_match_contract() -> None:
    expected_space = {
        "toppic": {row[0]: row[1] for row in _EXPECTED_SEARCH_KNOBS},
        "topfd": {row[0]: row[1] for row in _EXPECTED_DECONV_KNOBS},
    }
    assert expected_space == search_space.SEARCH_SPACE
    assert sorted(search_space.CONDITIONS) == [
        ("topfd", "env_cnn_cutoff"),
        ("toppic", "max_shift"),
        ("toppic", "min_shift"),
        ("toppic", "miscore_threshold"),
        ("toppic", "variable_ptm_num"),
    ]
    sp = search_space.SearchSpace(("topfd", "toppic"))
    assert sp.inactive_reason("toppic", "min_shift", {"toppic": {"num_shift": 0}}) is not None
    assert sp.inactive_reason("toppic", "min_shift", {"toppic": {"num_shift": 1}}) is None
    assert sp.inactive_reason("toppic", "max_shift", {"toppic": {"num_shift": 0}}) is not None
    assert sp.inactive_reason("toppic", "miscore_threshold", {"toppic": {"num_shift": 0}}) is not None
    assert sp.inactive_reason("toppic", "variable_ptm_num", {"toppic": {}}) is not None
    assert sp.inactive_reason("toppic", "variable_ptm_num", {"toppic": {"ptm_strategy": "histone_hybrid"}}) is None
    assert sp.inactive_reason("toppic", "variable_ptm_num", {"toppic": {"variable_ptms": "acetyl"}}) is None
    assert sp.inactive_reason("topfd", "env_cnn_cutoff", {"topfd": {"use_msdeconv": True}}) is not None
    assert sp.inactive_reason("topfd", "env_cnn_cutoff", {"topfd": {"use_msdeconv": False}}) is None


def test_search_space_validate_changes_for_joint_toppic_and_topfd() -> None:
    sp = search_space.SearchSpace(("topfd", "toppic"), fixed={"toppic": {"fixed_mod": "C57"}})
    changes, dropped = sp.validate_changes(
        {
            "toppic.num_shift": 2,
            "toppic.mass_error_tolerance": 999,
            "toppic.decoy": False,
            "toppic.fixed_mod": "C58",
            "topfd.ms_one_sn_ratio": 1.5,
        },
        tools=("toppic",),
    )
    assert changes == {"toppic": {"num_shift": 2, "mass_error_tolerance": 50}}
    assert len(dropped) == 3
    assert any("decoy" in d for d in dropped)
    assert any("fixed_mod" in d for d in dropped)
    assert any("topfd.ms_one_sn_ratio" in d for d in dropped)

    deconv_changes, deconv_dropped = sp.validate_changes(
        {"topfd.max_mass": 70000, "topfd.use_msdeconv": True, "topfd.threads": 4},
        tools=("topfd",),
    )
    assert deconv_changes == {"topfd": {"max_mass": 70000.0, "use_msdeconv": True}}
    assert len(deconv_dropped) == 1 and "threads" in deconv_dropped[0]


def test_modes_pipeline_maps_fdr_policy_and_scheduler_contract() -> None:
    assert exp_config.MODES == ("toppic", "topfd", "joint")
    assert exp_config.TUNED_TOOLS == {
        "toppic": ("toppic",),
        "topfd": ("topfd",),
        "joint": ("topfd", "toppic"),
    }
    assert exp_config.PIPELINE_TOOLS == {
        "toppic": ("toppic",),
        "topfd": ("topfd", "toppic"),
        "joint": ("topfd", "toppic"),
    }
    assert exp_config.infer_mode({"dataset_path": "a.msalign"}) == "toppic"
    assert exp_config.infer_mode({"mzml_path": "a.mzML"}) == "joint"
    assert exp_config.infer_mode({}) == "toppic"

    expected_fdr = {
        "decoy": True,
        "keep_decoy_ids": True,
        "spectrum_cutoff_type": "FDR",
        "spectrum_cutoff_value": 0.01,
        "proteoform_cutoff_type": "FDR",
        "proteoform_cutoff_value": 0.01,
    }
    assert expected_fdr == fdr.FORCED_TOPPIC_FLAGS
    assert frozenset(expected_fdr) == fdr.LOCKED_PARAMS

    state = RunState(run_id="r-sched", cycle_id=0)
    assert scheduler.current_block(state, ("topfd", "toppic")) == "toppic"
    state_up = RunState(run_id="r-up", cycle_id=0)
    sched = scheduler.configure_initial_order(state_up, ("topfd", "toppic"), upstream_first=True, reason="low cov")
    assert sched["block"] == "topfd"
    assert sched["order"] == ["toppic", "topfd"]
    assert sched["log"][-1]["event"] == "start topfd first: low cov"


def test_trials_composite_shift_and_flat_params_contract() -> None:
    assert T.COMPOSITE_SHIFT_KNOB == "toppic.min_shift+toppic.max_shift"
    base = {"toppic": {}, "topfd": {}}
    widened = {"toppic": {"min_shift": -2000.0, "max_shift": 2000.0}, "topfd": {}}
    rows = T.attributed_diff(widened, base)
    assert len(rows) == 1
    assert T.knob_name(rows[0][0], rows[0][1]) == "toppic.min_shift+toppic.max_shift"
    assert execute_io.flat_params({"toppic": {"num_shift": 2}, "topfd": {"max_mass": 70000}}) == {
        "num_shift": 2,
        "topfd.max_mass": 70000,
    }
    assert execute_io._normalize_param_keys({"toppic.num_shift": 2, "topfd.max_mass": 70000, "plain": 1}) == {
        "num_shift": 2,
        "max_mass": 70000,
        "plain": 1,
    }


def test_acquire_classic_plans_for_toppic_and_topfd_blocks() -> None:
    state = RunState(run_id="r-acq", cycle_id=1)
    baseline = T.Trial(
        trial_id="t-base",
        cycle_id=0,
        config={"topfd": {}, "toppic": {}},
        split="A",
        pfm=50.0,
        role="baseline",
    )
    T.Ledger(state.trials).add(baseline)
    state.baseline_id = state.incumbent_id = baseline.trial_id
    state.evidence["mass_error"] = {"suggested_tolerance_ppm": 5, "median_ppm": 0.4, "sigma_ppm": 1.1, "n": 30}
    state.evidence["fasta_stats"] = {
        "n_proteins": 10,
        "cys_protein_fraction": 0.0,
        "max_mass_da": 60000.0,
        "median_mass_da": 55000.0,
    }
    state.evidence["topfd_diagnostics"] = {"deconv_coverage": 0.4, "median_peaks_per_spectrum": 30.0}

    ctx = SweepContext(mode="joint", validation="holdout")
    toppic_cands = acquire.classic_candidates(state, ctx, "toppic", baseline)
    toppic_knobs = [c.knob for c in toppic_cands]
    assert toppic_knobs[0] == "toppic.mass_error_tolerance"
    assert "toppic.min_shift+toppic.max_shift" in toppic_knobs
    assert "toppic.fixed_mod" not in toppic_knobs

    topfd_cands = acquire.classic_candidates(state, ctx, "topfd", baseline)
    topfd_knobs = [c.knob for c in topfd_cands]
    assert topfd_knobs[:2] == ["topfd.max_charge", "topfd.max_mass"]
    assert set(topfd_knobs) == {
        "topfd.max_charge",
        "topfd.max_mass",
        "topfd.ms_two_sn_ratio",
        "topfd.ms_one_sn_ratio",
        "topfd.ecscore_cutoff",
        "topfd.disable_frag_num_filtering",
        "topfd.single_scan_noise",
    }


def test_execute_stage_cli_args_factory_and_knowledge_routes(tmp_path: Path) -> None:
    toppic_args = execute_io._build_args(
        fdr.apply_fdr_policy({"num_shift": 2, "mass_error_tolerance": 5, "min_shift": -2000.0, "max_shift": 2000.0}),
        work_dir=tmp_path,
        write_files=False,
    )
    assert "--decoy" in toppic_args
    assert "--keep-decoy-ids" in toppic_args
    assert "--num-shift" in toppic_args and "2" in toppic_args
    assert "--mass-error-tolerance" in toppic_args and "5" in toppic_args
    assert "--min-shift" in toppic_args and "-2000" in toppic_args
    assert "--max-shift" in toppic_args and "2000" in toppic_args

    topfd_args = execute_io._build_topfd_args(
        {"ms_one_sn_ratio": 1.5, "use_msdeconv": True, "disable_frag_num_filtering": True}
    )
    assert topfd_args == ["--ms-one-sn-ratio", "1.5", "--msdeconv", "-d"]

    stages = make_stages(
        fasta_path=tmp_path / "db.fasta",
        msalign_path=None,
        mzml_path=tmp_path / "in.mzML",
        work_root=tmp_path,
        scratch=ScratchPad(tmp_path, "r-char"),
        mode="joint",
    )
    assert [s.name for s in stages] == ["gap", "hypothesize", "design", "acquire", "execute", "reflect"]
    exec_stage = stages[4]
    assert isinstance(exec_stage, execute.ExecuteStage)
    assert exec_stage.pipeline_tools == ("topfd", "toppic")
    assert exec_stage.baseline_config() == {"topfd": {}, "toppic": {}}
    assert set(exec_stage.run_identity()) >= {"mode", "toppic", "topfd_input"}

    assert _ROUTES == {
        "gap": [("tool:toppic", "诊断与协议"), ("tool:topfd", "诊断与协议")],
        "hypothesize": [("tool:toppic", "指标"), ("tool:topfd", "指标")],
        "design": [("ptm", None), ("tool:toppic", "诊断与协议")],
        "reflect": [("tool:toppic", "指标"), ("tool:toppic", "诊断与协议"), ("tool:topfd", "指标")],
    }
    assert KnowledgeRouter().for_stage("gap")


def test_prompt_and_schema_strings_keep_tool_qualified_examples() -> None:
    assert "toppic.num_shift" in prompts.HYPOTHESIZE_SYSTEM
    assert "toppic.ptm_strategy" in prompts.DESIGN_SYSTEM
    assert "toppic.variable_ptms" in prompts.DESIGN_SYSTEM
    assert "TopFD" in prompts._EVIDENCE_RULES
    changes_desc = schemas.Plan.model_fields["changes"].description or ""
    assert "toppic.num_shift" in changes_desc
    assert "topfd.ms_one_sn_ratio" in changes_desc
    assert "toppic.ptm_strategy" in changes_desc
    assert StageOutput(proposals=[]).proposals == []
