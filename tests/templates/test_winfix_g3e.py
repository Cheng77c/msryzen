"""WINFIX-G3E (DEC-131): decoy prefix agreement, labelquant plex, ionquant isoquant annotation."""
from __future__ import annotations

import pytest

from topdown_agent.runtime import plan_run
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.templates.loader import validate
from topdown_agent.templates.semantic_preflight import preflight_template


def _template(steps: list[dict], edges: list[dict]):
    return validate({"id": "g3e", "label": "g3e", "description": "t", "steps": steps, "edges": edges},
                    origin="user")


def _issues(report, code: str) -> list:
    return [i for i in report.errors if i.code == code]


# ── 1. decoy prefix ─────────────────────────────────────────────────────────

def _decoy_graph(dd_params: dict, search_params: dict | None = None):
    return _template(
        [{"step_id": "dd", "tool": "decoy-database", "params": dd_params},
         {"step_id": "search", "tool": "msfragger-closed", "params": search_params or {}},
         {"step_id": "pep", "tool": "peptideprophet"}],
        [{"from": "dd", "to": "search"}, {"from": "search", "to": "pep"}],
    )


def test_decoy_database_default_prefix_agrees_with_every_consumer() -> None:
    mine = TOOL_SPECS["decoy-database"].param_defs["decoy_string"].default
    consumers = {n: s.param_defs["decoy_prefix"].default for n, s in TOOL_SPECS.items()
                 if "decoy_prefix" in s.param_defs}
    assert consumers and set(consumers.values()) == {"rev_"}, consumers
    assert mine == "rev_"


def test_default_decoy_database_into_default_search_has_no_prefix_error() -> None:
    rep = preflight_template(_decoy_graph({}), submitting=True)
    assert not _issues(rep, "DECOY_PREFIX_MISMATCH"), rep.errors


def test_explicit_mismatch_is_refused_with_both_prefixes_and_the_way_out() -> None:
    rep = preflight_template(_decoy_graph({"decoy_string": "DECOY_"}), submitting=True)
    found = _issues(rep, "DECOY_PREFIX_MISMATCH")
    assert found, rep.errors
    msg = found[0].message
    assert "DECOY_" in msg and "rev_" in msg and "dd" in msg and "search" in msg
    assert "decoy_string" in msg and "decoy_prefix" in msg       # says what to change


def test_matching_custom_prefix_on_both_sides_passes() -> None:
    graph = _template(
        [{"step_id": "dd", "tool": "decoy-database", "params": {"decoy_string": "DECOY_"}},
         {"step_id": "search", "tool": "msfragger-closed", "params": {"decoy_prefix": "DECOY_"}}],
        [{"from": "dd", "to": "search"}],
    )
    assert not _issues(preflight_template(graph, submitting=True), "DECOY_PREFIX_MISMATCH")


def test_suffix_decoys_are_refused_because_consumers_read_prefixes() -> None:
    rep = preflight_template(_decoy_graph({"decoy_string": "_rev", "decoy_string_position": "suffix"}),
                             submitting=True)
    assert _issues(rep, "DECOY_PREFIX_MISMATCH"), rep.errors


# ── 2. labelquant plex ──────────────────────────────────────────────────────

def _lq(params: dict):
    return _template(
        [{"step_id": "report", "tool": "philosopher-report"},
         {"step_id": "lq", "tool": "labelquant", "params": params}],
        [{"from": "report", "to": "lq"}],
    )


def test_labelquant_without_plex_is_refused_before_it_runs() -> None:
    rep = preflight_template(_lq({}), submitting=True, dataset_context={"labeling": "TMT10"})
    found = _issues(rep, "LABELQUANT_PLEX_MISSING")
    assert found and found[0].field == "steps.lq.params.plex", rep.errors
    assert "plex" in found[0].message and "10" in found[0].message      # the hint from TMT10


def test_labelquant_with_brand_and_plex_passes() -> None:
    rep = preflight_template(_lq({"brand": "tmt", "plex": "10"}), submitting=True)
    assert not _issues(rep, "LABELQUANT_PLEX_MISSING")


# ── 3. ionquant isoquant annotation ─────────────────────────────────────────

def _iq(tmt_annotation: str = ""):
    return _template(
        [{"step_id": "report", "tool": "philosopher-report"},
         {"step_id": "quant", "tool": "ionquant", "params": {"perform_isoquant": True, "isotype": "TMT-10"}},
         {"step_id": "tmt", "tool": "tmtintegrator", "params": {"annotation_file": tmt_annotation}}],
        [{"from": "report", "to": "quant"}, {"from": "quant", "to": "tmt"}],
    )


def test_annotation_only_on_tmtintegrator_leaves_ionquant_without_one() -> None:
    rep = preflight_template(_iq("/x/annotation.txt"), submitting=True, dataset_context={"labeling": "TMT10"})
    found = [i for i in _issues(rep, "MISSING_ANNOTATION") if "quant" in i.field and "tmt" not in i.field]
    assert found and found[0].field == "steps.quant.params.annotation_file", rep.errors


def test_run_level_annotation_satisfies_ionquant() -> None:
    rep = preflight_template(_iq(), submitting=True, annotation_path="/x/annotation.txt",
                             dataset_context={"labeling": "TMT10"})
    assert not _issues(rep, "MISSING_ANNOTATION"), rep.errors


def test_ionquant_without_isoquant_needs_no_annotation() -> None:
    graph = _template([{"step_id": "report", "tool": "philosopher-report"},
                       {"step_id": "quant", "tool": "ionquant"}], [{"from": "report", "to": "quant"}])
    assert not _issues(preflight_template(graph, submitting=True), "MISSING_ANNOTATION")


def test_resource_check_of_an_ionquant_annotation_is_not_skipped(tmp_path) -> None:
    ann = tmp_path / "annotation.txt"
    ann.write_text("126 a\n127N b\n")
    job = {"kind": "annotation", "field": "quant.params.annotation_file", "path": str(ann)}
    found = plan_run._run_resource_checks([job])
    assert all(f.code != "RESOURCE_CHECK_SKIPPED" for _, f in found), found



# ── 5. review round 1 (CX-1) ────────────────────────────────────────────────

def _two_branches(search2_edge_from: str):
    return _template(
        [{"step_id": "dd1", "tool": "decoy-database"},
         {"step_id": "dd2", "tool": "decoy-database", "params": {"decoy_string": "DECOY_"}},
         {"step_id": "s1", "tool": "msfragger-closed", "params": {"decoy_prefix": "rev_"}},
         {"step_id": "s2", "tool": "msfragger-closed", "params": {"decoy_prefix": "DECOY_"}}],
        [{"from": "dd1", "to": "s1"}, {"from": search2_edge_from, "to": "s2"}],
    )


def test_each_branch_is_compared_only_with_its_own_decoy_database() -> None:
    rep = preflight_template(_two_branches("dd2"), submitting=True)
    assert not _issues(rep, "DECOY_PREFIX_MISMATCH"), rep.errors


def test_crossed_branch_is_still_a_mismatch() -> None:
    rep = preflight_template(_two_branches("dd1"), submitting=True)
    found = _issues(rep, "DECOY_PREFIX_MISMATCH")
    assert found and "s2" in found[0].message, rep.errors


@pytest.mark.parametrize("extra", ["--brand tmt --plex 10", "--plex=10", "--level 2 --plex 11"])
def test_labelquant_plex_given_in_extra_cmdline_counts(extra: str) -> None:
    rep = preflight_template(_lq({"extra_cmdline": extra}), submitting=True)
    assert not _issues(rep, "LABELQUANT_PLEX_MISSING"), rep.errors


def test_labelquant_extra_cmdline_without_plex_is_still_refused() -> None:
    rep = preflight_template(_lq({"extra_cmdline": "--brand tmt"}), submitting=True)
    assert _issues(rep, "LABELQUANT_PLEX_MISSING")


def test_suffix_decoys_only_warn_for_readers_not_known_to_need_a_prefix() -> None:
    graph = _template(
        [{"step_id": "dd", "tool": "decoy-database",
          "params": {"decoy_string": "_rev", "decoy_string_position": "suffix"}},
         {"step_id": "rep", "tool": "philosopher-report"}],
        [{"from": "dd", "to": "rep"}])
    rep = preflight_template(graph, submitting=True)
    assert not _issues(rep, "DECOY_PREFIX_MISMATCH"), rep.errors
    assert any(w.code == "DECOY_SUFFIX_UNVERIFIED" for w in rep.warnings), rep.warnings


def test_annotation_sample_names_with_spaces_are_refused_and_say_so(tmp_path) -> None:
    from topdown_agent.service import resource_check
    ann = tmp_path / "a.txt"
    ann.write_text("126\tsample one\n127N\tb\n")
    found = resource_check.check_annotation(ann)
    assert found and found[0].code == "ANNOTATION_INVALID" and "样本名不能含空格" in found[0].message
