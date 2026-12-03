"""Contract tests for L2b-M7b: core promotions, native options, hatch preflight, and S8.4."""
from __future__ import annotations

from pathlib import Path

from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import edit_workflow
from topdown_agent.runtime import extra_keys
from topdown_agent.service import tool_catalog
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.service import ToolService
from topdown_agent.service.specs import TOOL_SPECS

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPECTED_CORE_PROMOTIONS: dict[str, tuple[str, ...]] = {
    "toppic": ("variable_ptm_num",),
    "maxquant": ("threads",),
    "msfragger-closed": ("clear_mz_range", "output_format"),
    "ionquant": ("ionfdr", "locprob", "minfreq", "topn_ions", "requantify"),
    "diann": ("individual_mass_acc", "individual_windows"),
    "peptideprophet": ("accmass", "ppm"),
    "ptmshepherd": ("isotope_error", "precursor_mass_units"),
    "tmtintegrator": ("max_pep_prob_thres", "min_resolution"),
}
EXPECTED_CORE_COUNTS: dict[str, int] = {
    "toppic": 12,
    "maxquant": 15,
    "msfragger-closed": 25,
    "ionquant": 21,
    "diann": 14,
    "peptideprophet": 8,
    "ptmshepherd": 15,
    "tmtintegrator": 18,
}


def test_m7b_core_promotions_and_toppic_variable_ptm_num_bounds() -> None:
    """All 17 confirmed M7b promotions are core; toppic.variable_ptm_num allows 0..10."""
    for tool, params in EXPECTED_CORE_PROMOTIONS.items():
        spec = TOOL_SPECS[tool]
        for pname in params:
            assert spec.param_defs[pname].primary is True, f"{tool}.{pname} should be core"
        core_count = sum(1 for p in spec.param_defs.values() if p.primary)
        assert core_count == EXPECTED_CORE_COUNTS[tool], (tool, core_count)
    vptm = TOOL_SPECS["toppic"].param_defs["variable_ptm_num"]
    assert vptm.min_value == 0 and vptm.max_value == 10
    assert TOOL_SPECS["toppic"].param_defs["n_terminal_form"].primary is False
    assert TOOL_SPECS["promex"].param_defs["write_csv"].primary is False


def test_msconvert_filters_workflow_rule_migrated_to_skill() -> None:
    """Workflow instruction is absent from msconvert.filters description and generic in SKILL.md."""
    desc = TOOL_SPECS["msconvert"].param_defs["filters"].description
    assert "Keep the default unless" not in desc and "tell the user" not in desc
    skill_text = (REPO_ROOT / "topdown_agent/skills/workflow-authoring/SKILL.md").read_text(encoding="utf-8")
    assert "msconvert" not in skill_text.lower()
    assert "格式转换" in skill_text and "filters" in skill_text and "peakPicking" in skill_text


def test_tool_catalog_detail_exposes_unmapped_native_options() -> None:
    """detail() returns unmapped_native_options and its count from native-options.txt."""
    def locate(_spec):
        return ("/bin/true", None)
    perc = tool_catalog.detail(TOOL_SPECS["percolator"], locate)
    assert isinstance(perc["unmapped_native_options"], list)
    assert perc["unmapped_native_options_count"] == len(perc["unmapped_native_options"])
    assert perc["unmapped_native_options_count"] > 0
    assert "--Cpos" in perc["unmapped_native_options"]
    assert "--testFDR" not in perc["unmapped_native_options"]

    sage = tool_catalog.detail(TOOL_SPECS["sage"], locate)
    assert sage["unmapped_native_options"] == []
    assert sage["unmapped_native_options_count"] == 0


def test_dead_describe_tool_spec_removed_and_unknown_param_hint_updated() -> None:
    """Dead describe_tool_spec is deleted and UNKNOWN_PARAM points to find_tools."""
    assert not hasattr(AgentAdapter, "describe_tool_spec")
    svc = ToolService(ToolServiceConfig())
    _, errors = svc._normalize_params(TOOL_SPECS["msfragger-closed"], {"bogus_param_xyz": 1})
    assert errors and "find_tools(op='describe', tool='msfragger-closed')" in errors[0].message
    assert "describe_tool(" not in errors[0].message


def test_unified_escape_hatch_preflight_covers_argv_and_key_value_hatches() -> None:
    """extra_keys.preflight_hatches checks both key_value and argv hatches; edit_workflow delegates."""
    assert not hasattr(edit_workflow, "_extra_param_warnings")

    perc = TOOL_SPECS["percolator"]
    errs, warns = extra_keys.preflight_hatches(perc, {"extra_cmdline": "--testFDR 0.05"}, step_id="s1")
    assert errs and errs[0]["code"] == "PARAM_EXTRA_CONFLICT" and "--testFDR" in errs[0]["message"]
    assert not warns

    errs2, warns2 = extra_keys.preflight_hatches(perc, {"extra_cmdline": "--no-such-flag-xyz 1"}, step_id="s1")
    assert not errs2
    assert warns2 and warns2[0]["code"] == "EXTRA_PARAM_UNKNOWN" and warns2[0]["key"] == "--no-such-flag-xyz"

    errs3, warns3 = extra_keys.preflight_hatches(perc, {"extra_cmdline": "--Cpos 1.0"}, step_id="s1")
    assert not errs3 and not warns3


def test_tools_without_escape_hatch_report_no_unmapped_native_options() -> None:
    """Tools with no escape_hatch return [] and msconvert maps short/long flag synonyms."""
    def locate(_spec):
        return ("/bin/true", None)

    for name, spec in TOOL_SPECS.items():
        if spec.origin == "builtin" and not spec.escape_hatches:
            d = tool_catalog.detail(spec, locate)
            assert d["unmapped_native_options"] == [], (name, d["unmapped_native_options"])
            assert d["unmapped_native_options_count"] == 0, name
        unmapped = tool_catalog.unmapped_native_options(spec)
        assert not ({"--help", "-h", "--version", "-V"} & set(unmapped)), (name, unmapped)

    ms_mapped = tool_catalog.mapped_native_options(TOOL_SPECS["msconvert"])
    for syn in ("--verbose", "--outdir", "-g", "-n", "-32", "-64", "--ext"):
        assert syn in ms_mapped, syn


def test_opair_comment_does_not_mark_dash_p_mapped_or_conflict() -> None:
    """AST-based literal scanning ignores comments like `# No -p:` in opair/hooks.py."""
    opair = TOOL_SPECS["opair"]
    assert "-p" in tool_catalog.unmapped_native_options(opair)
    assert "-p" not in tool_catalog.mapped_native_options(opair)

    errs, warns = extra_keys.preflight_hatches(opair, {"extra_cmdline": "-p /tmp/pairs"}, step_id="o1")
    assert not errs and not warns, (errs, warns)

    errs_t, _ = extra_keys.preflight_hatches(opair, {"extra_cmdline": "-t 4"}, step_id="o1")
    assert errs_t and errs_t[0]["code"] == "PARAM_EXTRA_CONFLICT" and "-t" in errs_t[0]["message"]
