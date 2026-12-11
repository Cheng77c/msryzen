from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.templates.loader import load_all, validate
from topdown_agent.templates.policy import UNSUPPORTED_TEMPLATE_REASONS
from topdown_agent.templates.semantic_preflight import (
    preflight_template,
    redundant_conversion_steps,
)


def _template(steps: list[dict], edges: list[dict]):
    return validate({
        "id": "semantic-test",
        "label": "semantic test",
        "description": "test",
        "steps": steps,
        "edges": edges,
    }, origin="user")


def _codes(report) -> set[str]:
    return {issue.code for issue in report.errors}


def test_invalid_param_value_is_rejected_before_save() -> None:
    template = _template(
        [{"step_id": "convert", "tool": "msconvert",
          "params": {"output_format": 42}}],
        [],
    )
    assert "INVALID_PARAM_VALUE" in _codes(preflight_template(template))


def test_incompatible_workflow_binding_is_rejected() -> None:
    template = _template(
        [{"step_id": "convert", "tool": "msconvert",
          "inputs": {"spectra": {"from": "workflow.fasta"}}}],
        [],
    )
    assert "INCOMPATIBLE_WORKFLOW_SOURCE" in _codes(
        preflight_template(template)
    )


def test_a_workflow_source_is_judged_against_the_role_it_fills() -> None:
    """The tool-level extension list mixes every role together.

    Measured on a registered Comet: `workflow.fasta -> database` was refused
    because the top-level list held only spectra, the agent rebound the
    database to the spectra source, preflight passed, and the run died at
    submit with "needs input(s) for ['database']". Sage declares per-role
    extensions, so its database slot must not accept the spectra source.
    """
    template = _template(
        [{"step_id": "search", "tool": "sage",
          "inputs": {"database": {"from": "workflow.raw"}}}],
        [],
    )
    assert "INCOMPATIBLE_WORKFLOW_SOURCE" in _codes(preflight_template(template))


def test_a_binding_that_used_to_pass_is_told_why_it_no_longer_does() -> None:
    """Saved workflows are runtime data — not in the repo, not in fixtures, so
    neither grep nor pytest can find the ones carrying this binding. A run that
    turns red with no explanation is its own defect, so the refusal has to say
    why it passed before. Only for bindings that really did pass: the tool
    takes that source in some other role."""
    template = _template(
        [{"step_id": "search", "tool": "sage",
          "inputs": {"database": {"from": "workflow.raw"}}}],
        [],
    )
    issue = next(i for i in preflight_template(template).errors
                 if i.code == "INCOMPATIBLE_WORKFLOW_SOURCE")
    assert "accepted until now" in issue.message
    assert "rebind database" in issue.message


def test_a_binding_that_never_passed_is_not_told_it_did() -> None:
    """TopPIC takes no raw spectra in any role, so this one was always refused
    — claiming it used to work would send the user looking for a change that
    never happened."""
    template = _template(
        [{"step_id": "search", "tool": "toppic",
          "inputs": {"database": {"from": "workflow.raw"}}}],
        [],
    )
    issue = next(i for i in preflight_template(template).errors
                 if i.code == "INCOMPATIBLE_WORKFLOW_SOURCE")
    assert "accepted until now" not in issue.message


def test_the_role_that_does_take_the_source_is_not_refused() -> None:
    """The other direction of the same change: sage's database takes FASTA."""
    template = _template(
        [{"step_id": "search", "tool": "sage",
          "inputs": {"database": {"from": "workflow.fasta"},
                     "spectra": {"from": "workflow.raw"}}}],
        [],
    )
    assert "INCOMPATIBLE_WORKFLOW_SOURCE" not in _codes(preflight_template(template))


def test_a_spec_without_per_role_extensions_keeps_the_tool_level_verdict() -> None:
    """2 of 32 built-in specs carry `input_roles`; the rest must not lose this
    check. TopPIC's list has FASTA and no raw spectra, and that verdict — for
    every role — is what it was before role-aware judging existed."""
    accepted = _template(
        [{"step_id": "search", "tool": "toppic",
          "inputs": {"database": {"from": "workflow.fasta"}}}],
        [],
    )
    assert "INCOMPATIBLE_WORKFLOW_SOURCE" not in _codes(preflight_template(accepted))
    refused = _template(
        [{"step_id": "search", "tool": "toppic",
          "inputs": {"database": {"from": "workflow.raw"}}}],
        [],
    )
    assert "INCOMPATIBLE_WORKFLOW_SOURCE" in _codes(preflight_template(refused))


def test_falling_back_to_the_tool_level_list_says_so() -> None:
    """Only when that list could actually mislead — it holds both kinds.

    Warning on all 30 roleless specs would bury the two it is about
    (mspathfindert, crystalc), so "no role data" must not quietly read as
    "checked and fine" for exactly those.
    """
    template = _template(
        [{"step_id": "search", "tool": "mspathfindert",
          "inputs": {"database": {"from": "workflow.fasta"}}}],
        [],
    )
    report = preflight_template(template)
    assert "ROLE_EXTENSIONS_UNKNOWN" in {issue.code for issue in report.warnings}
    # and it stays a warning: the run is not blocked on a guess
    assert "ROLE_EXTENSIONS_UNKNOWN" not in _codes(report)


def test_an_unambiguous_tool_level_list_is_not_warned_about() -> None:
    """TopPIC's list has no raw spectra, so role data would change nothing."""
    template = _template(
        [{"step_id": "search", "tool": "toppic",
          "inputs": {"database": {"from": "workflow.fasta"}}}],
        [],
    )
    report = preflight_template(template)
    assert "ROLE_EXTENSIONS_UNKNOWN" not in {issue.code for issue in report.warnings}


def test_diann_library_branch_must_bypass_to_original_raw() -> None:
    template = _template(
        [
            {"step_id": "library", "tool": "easypqp"},
            {"step_id": "quant", "tool": "diann"},
        ],
        [{"from": "library", "to": "quant"}],
    )
    assert "DIANN_RAW_BYPASS_REQUIRED" in _codes(preflight_template(template))


def test_site_level_ubiquitin_quant_requires_localization() -> None:
    template = _template(
        [
            {"step_id": "report", "tool": "philosopher-report"},
            {"step_id": "isoquant", "tool": "ionquant"},
            {"step_id": "quant", "tool": "tmtintegrator",
             "params": {"mod_tag": "K(114.0429)"}},
        ],
        [{"from": "report", "to": "isoquant"}, {"from": "isoquant", "to": "quant"}],
    )
    assert "SITE_QUANT_REQUIRES_LOCALIZATION" in _codes(
        preflight_template(template)
    )


def test_submit_checks_dataset_label_and_annotation() -> None:
    template = _template(
        [
            {"step_id": "report", "tool": "philosopher-report"},
            {"step_id": "isoquant", "tool": "ionquant"},
            {"step_id": "quant", "tool": "tmtintegrator"},
        ],
        [{"from": "report", "to": "isoquant"}, {"from": "isoquant", "to": "quant"}],
    )
    report = preflight_template(
        template,
        raw_paths=["sample.raw"],
        dataset_context={"labeling": "LFQ"},
        submitting=True,
    )
    assert {"MISSING_ANNOTATION", "LABELING_MISMATCH"} <= _codes(report)


def test_a_report_with_no_psm_validator_upstream_is_refused() -> None:
    """P13: MSFragger's raw pepXML filled report's slot, preflight said valid,
    and ProteinProphet stopped at run time on the missing probabilities."""
    template = _template(
        [
            {"step_id": "search", "tool": "msfragger-closed"},
            {"step_id": "report", "tool": "philosopher-report"},
        ],
        [{"from": "search", "to": "report"}],
    )
    missing = [e for e in preflight_template(template).errors if e.code == "MISSING_INPUT"]
    assert [e.field for e in missing] == ["steps.report.inputs.psms"]
    assert "peptideprophet" in missing[0].message


def test_a_validated_chain_has_nothing_missing() -> None:
    template = _template(
        [
            {"step_id": "search", "tool": "msfragger-closed"},
            {"step_id": "validate", "tool": "peptideprophet"},
            {"step_id": "report", "tool": "philosopher-report"},
        ],
        [{"from": "search", "to": "validate"}, {"from": "validate", "to": "report"}],
    )
    assert "MISSING_INPUT" not in _codes(preflight_template(template))


def test_a_reused_step_reads_nothing_so_nothing_is_missing_for_it() -> None:
    template = _template(
        [
            {"step_id": "report", "tool": "philosopher-report"},
            {"step_id": "quant", "tool": "ionquant"},
        ],
        [{"from": "report", "to": "quant"}],
    )
    assert "MISSING_INPUT" in _codes(preflight_template(template))
    assert "MISSING_INPUT" not in _codes(preflight_template(template, reused={"report"}))


def test_grouping_experiments_needs_per_run_peptideprophet_output() -> None:
    """P17: a combined PeptideProphet result is one pepXML for every run."""
    def chain(combine: bool):
        return _template(
            [
                {"step_id": "search", "tool": "msfragger-closed"},
                {"step_id": "validate", "tool": "peptideprophet",
                 "params": {"combine": combine}},
                {"step_id": "report", "tool": "philosopher-report",
                 "params": {"experiments": ["*"]}},
            ],
            [{"from": "search", "to": "validate"}, {"from": "validate", "to": "report"}],
        )
    combined = preflight_template(chain(True))
    assert [e.field for e in combined.errors if e.code == "EXPERIMENTS_NEED_PER_RUN_PSMS"] == [
        "steps.validate.params.combine"]
    assert "EXPERIMENTS_NEED_PER_RUN_PSMS" not in _codes(preflight_template(chain(False)))


def test_the_official_lfq_template_preflights_clean_for_a_run() -> None:
    from pathlib import Path

    import yaml

    from topdown_agent.templates.loader import validate

    path = Path(__file__).resolve().parents[2] / "templates" / "official" / "bottomup-lfq.yaml"
    report = preflight_template(
        validate(yaml.safe_load(path.read_text())),
        raw_paths=["/d/day30a_1.mzML", "/d/day59a_1.mzML"],
        fasta_path="/d/target_decoy.fasta", submitting=True,
    )
    assert report.valid, report.errors


def test_implicit_dependencies_are_visible_in_execution_plan() -> None:
    template = _template(
        [
            {"step_id": "convert", "tool": "msconvert"},
            {"step_id": "search", "tool": "msfragger-closed"},
            {"step_id": "rescore", "tool": "percolator"},
            {"step_id": "convert_psm", "tool": "percolator-to-pepxml"},
        ],
        [
            {"from": "convert", "to": "search"},
            {"from": "search", "to": "rescore"},
            {"from": "rescore", "to": "convert_psm"},
        ],
    )
    report = preflight_template(template)
    dependencies = report.execution_plan["implicit_dependencies"]
    assert {
        (item["from"], item["to"], item["wiring"])
        for item in dependencies
    } == {
        ("convert", "convert_psm", "artifact_injection"),
        ("search", "convert_psm", "artifact_injection"),
    }


def test_explicit_database_search_edge_requires_typed_spectra() -> None:
    template = _template(
        [
            {"step_id": "database", "tool": "philosopher-database"},
            {"step_id": "search", "tool": "msfragger-closed"},
        ],
        [{"from": "database", "to": "search"}],
    )
    assert "DATABASE_EDGE_REQUIRES_TYPED_SPECTRA" in _codes(
        preflight_template(template)
    )


_DB_SEARCH_STEPS = [
    {"step_id": "database", "tool": "philosopher-database",
     "inputs": {"database": {"from": "workflow.fasta"}}},
]


def _search_with(inputs: dict):
    return _template(
        _DB_SEARCH_STEPS + [{"step_id": "search", "tool": "msfragger-closed", "inputs": inputs}],
        [{"from": "database", "to": "search"}],
    )


def test_database_bound_from_the_decoy_step_is_not_a_missing_spectra_binding() -> None:
    """R1-AGENT4 (wrongfasta #2): the agent bound the search's `database` from the decoy
    step and its `spectra` from workflow.raw -- the one correct wiring -- and preflight
    answered "requires a typed spectra binding", so the run was never resubmitted."""
    report = preflight_template(_search_with({
        "spectra": {"from": "workflow.raw"}, "database": {"from": "database"}}))
    assert "DATABASE_EDGE_REQUIRES_TYPED_SPECTRA" not in _codes(report), report.errors


def test_spectra_taken_from_the_decoy_step_or_left_unbound_is_still_refused() -> None:
    from_db = preflight_template(_search_with({"spectra": {"from": "database"}}))
    only_db = preflight_template(_search_with({"database": {"from": "database"}}))
    assert "DATABASE_EDGE_REQUIRES_TYPED_SPECTRA" in _codes(from_db)
    assert "DATABASE_EDGE_REQUIRES_TYPED_SPECTRA" in _codes(only_db)


def test_a_database_slot_filtered_to_a_non_fasta_product_of_the_decoy_step_is_refused() -> None:
    """The database role is no longer judged by the database-edge rule, so a product of the
    decoy step that is not a FASTA (here a `.tsv` filter on its outputs) must still be
    stopped by the artifact-type check (cx review of R1-AGENT4)."""
    report = preflight_template(_search_with({
        "spectra": {"from": "workflow.raw"}, "database": {"from": "database.tsv"}}))
    assert "INCOMPATIBLE_ARTIFACT" in _codes(report), report.errors
    assert preflight_template(_search_with({
        "spectra": {"from": "workflow.raw"}, "database": {"from": "database"}})).valid


def test_the_refusal_says_which_binding_to_add() -> None:
    report = preflight_template(_search_with({"database": {"from": "database"}}))
    issue = next(i for i in report.errors if i.code == "DATABASE_EDGE_REQUIRES_TYPED_SPECTRA")
    assert "bind_input" in issue.message and "workflow.raw" in issue.message


def test_named_data_boundary_requires_instrument_context() -> None:
    template = _template([{"step_id": "convert", "tool": "msconvert"}], [])
    template = replace(template, id="fp-chemprot-pal")
    report = preflight_template(
        template,
        raw_paths=["pal.raw"],
        submitting=True,
    )
    assert {
        "MS2_RESOLUTION_MISMATCH",
        "MS2_ANALYZER_MISMATCH",
    } <= _codes(report)

    valid = preflight_template(
        template,
        raw_paths=["pal.raw"],
        dataset_context={
            "high_resolution_ms2": True,
            "ms2_analyzer": "Orbitrap Eclipse",
        },
        submitting=True,
    )
    assert valid.valid


def test_map_over_rejects_rank_artifact_as_fanout_axis() -> None:
    template = _template(
        [
            {"step_id": "convert", "tool": "msconvert"},
            {"step_id": "search", "tool": "msfragger-closed"},
            {
                "step_id": "rescore",
                "tool": "percolator",
                "map_over": "search",
            },
        ],
        [
            {"from": "convert", "to": "search"},
            {"from": "search", "to": "rescore"},
        ],
    )
    assert "INVALID_FANOUT_AXIS" in _codes(preflight_template(template))


def test_all_runnable_official_templates_pass_static_semantics() -> None:
    root = Path(__file__).resolve().parents[2] / "templates"
    templates, warnings = load_all(root)
    assert warnings == ()
    failures = {}
    for template_id, template in templates.items():
        if template_id in UNSUPPORTED_TEMPLATE_REASONS:
            continue
        report = preflight_template(template)
        if not report.valid:
            failures[template_id] = [issue.as_dict() for issue in report.errors]
    assert failures == {}


def test_every_shipped_template_passes_preflight_unless_upstream_contradicts_itself() -> None:
    """WINFIX-G3B: a template that submit refuses at once (plus-ubiq lacked its ptmprophet step) is
    worse than none. The unsupported list is not a way to hide a template we can fix: the only
    ones allowed to fail preflight are those whose own source workflow contradicts itself."""
    root = Path(__file__).resolve().parents[2] / "templates"
    templates, _ = load_all(root)
    unfixable = {"fp-glyco-n-dia"}      # DIA forces a standard search while the workflow asks for labile Y ions
    failures = {}
    for template_id, template in templates.items():
        report = preflight_template(template)
        if not report.valid and template_id not in unfixable:
            failures[template_id] = [issue.code for issue in report.errors]
    assert failures == {}


# ── P9: 已经是 mzML 的输入不该再转一遍 ──────────────────────────────────────


def _convert_then_search(tool: str = "msconvert"):
    params = {"output_format": "mzML"} if tool == "msconvert" else {}
    return _template(
        [{"step_id": "convert", "tool": tool, "params": params},
         {"step_id": "search", "tool": "msfragger-closed"}],
        [{"from": "convert", "to": "search"}],
    )


def test_a_converter_is_redundant_only_when_every_input_is_already_mzml() -> None:
    """P9：案例 ③ 把 21 个 mzML 又转成了 mzML，约 73 min 纯开销。

    混合输入不算：有一个 .raw 就得留着这一步，否则那个文件根本进不了下游。
    """
    template = _convert_then_search()
    assert redundant_conversion_steps(template, ["/d/a.mzML", "/d/b.mzML"]) == ("convert",)
    assert redundant_conversion_steps(template, ["/d/a.mzXML"]) == ()
    # 大小写按后缀判，不按字面
    assert redundant_conversion_steps(template, ["/d/A.MZML"]) == ("convert",)
    for mixed in (["/d/a.raw", "/d/b.mzML"], ["/d/a.raw"], ["/d/a.d"], ["/d/a.wiff"]):
        assert redundant_conversion_steps(template, mixed) == (), mixed
    # 没有输入就无从判断，什么都不说
    assert redundant_conversion_steps(template, []) == ()


def test_only_a_format_converter_counts_not_a_deconvoluter() -> None:
    """DIA-Umpire / DIA-Tracer 与 msconvert 同在那个集合里，但它们不是格式转换：
    它们从 DIA 谱图造出伪 DDA 谱图。输入已是 mzML 并不让它们变成多余的一步。"""
    for tool in ("diaumpire", "diatracer"):
        template = _convert_then_search(tool)
        assert redundant_conversion_steps(template, ["/d/a.mzML"]) == (), tool


def test_preflight_says_the_conversion_is_pure_overhead() -> None:
    """不是错误——图跑得起来，只是白跑。所以是 warning，提交照常放行。"""
    report = preflight_template(
        _convert_then_search(),
        raw_paths=["/d/day30a_1.mzML", "/d/day59a_1.mzML"],
        fasta_path="/d/target_decoy.fasta", submitting=True)
    redundant = [w for w in report.warnings if w.code == "REDUNDANT_CONVERSION"]
    assert [w.field for w in redundant] == ["steps.convert"]
    assert "mzML" in redundant[0].message
    assert report.valid, report.errors


def test_preflight_keeps_quiet_when_something_still_needs_converting() -> None:
    report = preflight_template(
        _convert_then_search(),
        raw_paths=["/d/day30a_1.raw", "/d/day59a_1.mzML"],
        fasta_path="/d/target_decoy.fasta", submitting=True)
    assert "REDUNDANT_CONVERSION" not in {w.code for w in report.warnings}


def test_the_official_closed_search_template_is_flagged_on_mzml_input() -> None:
    import yaml

    path = Path(__file__).resolve().parents[2] / "templates" / "official" / "bottomup-closed.yaml"
    template = validate(yaml.safe_load(path.read_text()))
    assert "msconvert" in {s.tool for s in template.steps}
    assert redundant_conversion_steps(template, ["/d/a.mzML", "/d/b.mzML"]) == ("convert",)
    assert redundant_conversion_steps(template, ["/d/a.raw"]) == ()


def test_the_lfq_template_has_no_converter_left_to_flag() -> None:
    """P9 的那次 73 min 花在 bottomup-lfq 上，而 c0319a7c 已经把 msconvert 从这张
    模板里删掉了（YAML 头部的注释写着原因）。这条用例钉住它不要再长回来。"""
    import yaml

    path = Path(__file__).resolve().parents[2] / "templates" / "official" / "bottomup-lfq.yaml"
    template = validate(yaml.safe_load(path.read_text()))
    assert "msconvert" not in {s.tool for s in template.steps}
    assert redundant_conversion_steps(template, ["/d/a.mzML"]) == ()


def test_run_level_fasta_satisfies_msfragger_database_path() -> None:
    """A closed-search DAG with no philosopher-database step is submittable
    when the run carries a FASTA: dag_runner binds it into `database_path`
    (binding.py's workflow candidate pool), so preflight must not reject it.

    Regression: the workbench puts its FASTA on the TAB, never in step params,
    which made every bottom-up canvas run fail preflight with
    "database_path: required parameter is missing".
    """
    template = _template(
        [{"step_id": "convert", "tool": "msconvert"},
         {"step_id": "search", "tool": "msfragger-closed"}],
        [{"from": "convert", "to": "search"}],
    )
    report = preflight_template(template, fasta_path="/data/target-decoy.fas")
    assert "INVALID_PARAM_VALUE" not in _codes(report)


def test_missing_database_path_still_rejected_without_any_fasta() -> None:
    """The exemption is only for a FASTA the run actually carries — with no
    database step and no run-level FASTA, nothing can fill the parameter and
    the error must stand."""
    template = _template(
        [{"step_id": "convert", "tool": "msconvert"},
         {"step_id": "search", "tool": "msfragger-closed"}],
        [{"from": "convert", "to": "search"}],
    )
    assert "INVALID_PARAM_VALUE" in _codes(preflight_template(template))


# ── R1-PROD: PD-3 / PD-5 ─────────────────────────────────────────────────────


def _issues(report, code: str) -> list:
    return [i for i in report.errors if i.code == code]


def test_pd3_a_fasta_bound_to_a_typed_database_slot_is_not_refused_by_extension() -> None:
    """INCOMPATIBLE_WORKFLOW_SOURCE "msfragger-closed does not accept workflow.fasta" came
    from the tool-level extension list (spectra only) while the binding planner of the same
    report said param_injection for that binding. The named slot is typed `fasta`, so the
    slot's own check judges it."""
    template = _template(
        [{"step_id": "search", "tool": "msfragger-closed",
          "inputs": {"database": {"from": "workflow.fasta"}}}],
        [],
    )
    report = preflight_template(template, fasta_path="/data/db.fasta")
    assert not _issues(report, "INCOMPATIBLE_WORKFLOW_SOURCE"), report.errors


def test_pd3_the_report_does_not_contradict_itself() -> None:
    """No error about the binding while the plan says it is injected."""
    template = _template(
        [{"step_id": "search", "tool": "msfragger-closed",
          "inputs": {"database": {"from": "workflow.fasta"}}}],
        [],
    )
    report = preflight_template(template, fasta_path="/data/db.fasta")
    assert not _issues(report, "INCOMPATIBLE_WORKFLOW_SOURCE"), report.errors
    # ... and the binding planner really does inject it: the two halves agree.
    from topdown_agent.runtime.dag_plan import _simulated_products, _simulated_workflow_inputs
    from topdown_agent.service.binding import resolve
    products = _simulated_products(template, TOOL_SPECS)
    workflow = _simulated_workflow_inputs(template)
    step = template.steps[0]
    got = {b["role"]: b["wiring"] for b in
           resolve(template, step, products, workflow, TOOL_SPECS).bindings}
    assert got.get("database") == "param_injection", got


def test_pd3_raw_bound_to_the_database_slot_is_still_refused() -> None:
    """⑰ the type check must still bite: spectra into a fasta slot."""
    template = _template(
        [{"step_id": "search", "tool": "msfragger-closed",
          "inputs": {"database": {"from": "workflow.raw"}}}],
        [],
    )
    report = preflight_template(template, raw_paths=["/d/a.mzML"], fasta_path="/data/db.fasta")
    assert _issues(report, "INCOMPATIBLE_WORKFLOW_SOURCE"), report.errors


def test_pd3_fasta_bound_to_the_spectra_slot_is_still_refused() -> None:
    template = _template(
        [{"step_id": "search", "tool": "msfragger-closed",
          "inputs": {"spectra": {"from": "workflow.fasta"}}}],
        [],
    )
    report = preflight_template(template, fasta_path="/data/db.fasta")
    assert _issues(report, "INCOMPATIBLE_WORKFLOW_SOURCE"), report.errors


def test_pd3_a_binding_naming_no_slot_keeps_the_tool_level_verdict() -> None:
    """The extension fallback is only skipped for a NAMED typed slot."""
    template = _template(
        [{"step_id": "convert", "tool": "msconvert",
          "inputs": {"nonsense": {"from": "workflow.fasta"}}}],
        [],
    )
    assert _issues(preflight_template(template), "INCOMPATIBLE_WORKFLOW_SOURCE")


def _two_searches(db_a: str, db_b: str):
    return _template(
        [{"step_id": "convert", "tool": "msconvert"},
         {"step_id": "search_full", "tool": "msfragger-closed",
          "params": {"database_path": db_a}},
         {"step_id": "search_half", "tool": "msfragger-closed",
          "params": {"database_path": db_b}}],
        [{"from": "convert", "to": "search_full"}, {"from": "convert", "to": "search_half"}],
    )


def _two_searches_joined(db_a: str, db_b: str):
    """The same two searches feeding ONE validator: which library does it read?"""
    return _template(
        [{"step_id": "search_full", "tool": "msfragger-closed", "params": {"database_path": db_a}},
         {"step_id": "search_half", "tool": "msfragger-closed", "params": {"database_path": db_b}},
         {"step_id": "join", "tool": "peptideprophet"}],
        [{"from": "search_full", "to": "join"}, {"from": "search_half", "to": "join"}],
    )


def test_pd5b_parallel_chains_with_their_own_libraries_are_accepted() -> None:
    """B tier: each chain reads its own library, so two libraries are not an error."""
    report = preflight_template(_two_searches("/db/full.fasta", "/db/half.fasta"))
    assert not _issues(report, "MULTIPLE_DATABASES"), report.errors


def test_pd5b_each_step_reads_the_nearest_library_upstream() -> None:
    from topdown_agent.templates.semantic_preflight import nearest_databases
    template = _template(
        [{"step_id": "s1", "tool": "msfragger-closed", "params": {"database_path": "/db/a.fasta"}},
         {"step_id": "s2", "tool": "msfragger-closed", "params": {"database_path": "/db/b.fasta"}},
         {"step_id": "p1", "tool": "peptideprophet"}, {"step_id": "p2", "tool": "peptideprophet"},
         {"step_id": "r2", "tool": "philosopher-report"}],
        [{"from": "s1", "to": "p1"}, {"from": "s2", "to": "p2"}, {"from": "p2", "to": "r2"}],
    )
    assert nearest_databases(template) == {
        "s1": ["/db/a.fasta"], "s2": ["/db/b.fasta"], "p1": ["/db/a.fasta"],
        "p2": ["/db/b.fasta"], "r2": ["/db/b.fasta"]}


def test_pd5b_a_step_fed_by_two_different_libraries_is_refused() -> None:
    report = preflight_template(_two_searches_joined("/db/full.fasta", "/db/half.fasta"))
    found = _issues(report, "MULTIPLE_DATABASES")
    assert found and found[0].field == "steps.join", report.errors
    assert "/db/full.fasta" in found[0].message and "/db/half.fasta" in found[0].message


def test_pd5b_a_join_of_one_library_spelled_twice_is_fine() -> None:
    report = preflight_template(_two_searches_joined("/db/full.fasta", "/db//full.fasta"))
    assert not _issues(report, "MULTIPLE_DATABASES"), report.errors


def test_pd5_two_steps_with_different_explicit_fasta_are_refused() -> None:
    """A run-level FASTA would replace both."""
    report = preflight_template(_two_searches("/db/full.fasta", "/db/half.fasta"),
                                fasta_path="/db/run.fasta")
    found = _issues(report, "MULTIPLE_DATABASES")
    assert found, report.errors
    assert "统一的蛋白库" in found[0].message
    assert "/db/full.fasta" in found[0].message and "/db/half.fasta" in found[0].message


def test_pd5_two_steps_with_the_same_explicit_fasta_are_fine() -> None:
    """⑰ the check must not fire on one database used twice."""
    report = preflight_template(_two_searches_joined("/db/full.fasta", "/db/full.fasta"))
    assert not _issues(report, "MULTIPLE_DATABASES"), report.errors


def test_pd5_the_same_path_spelled_differently_is_one_database() -> None:
    report = preflight_template(_two_searches_joined("/db/full.fasta", "/db//full.fasta"))
    assert not _issues(report, "MULTIPLE_DATABASES"), report.errors
    report = preflight_template(_two_searches_joined("C:\\db\\full.fasta", "C:/db/full.fasta"))
    assert not _issues(report, "MULTIPLE_DATABASES"), report.errors


def test_pd5_one_explicit_database_next_to_an_unset_one_is_fine() -> None:
    template = _template(
        [{"step_id": "convert", "tool": "msconvert"},
         {"step_id": "s1", "tool": "msfragger-closed", "params": {"database_path": "/db/a.fasta"}},
         {"step_id": "s2", "tool": "msfragger-closed"}],
        [{"from": "convert", "to": "s1"}, {"from": "convert", "to": "s2"}],
    )
    report = preflight_template(template, fasta_path="/db/a.fasta")
    assert not _issues(report, "MULTIPLE_DATABASES"), report.errors


def test_pd3_a_workflow_fasta_binding_fills_database_path_when_previewing() -> None:
    """An edit preview has no fasta_path yet; the step's own workflow.fasta binding is
    what will fill `database_path`, so it is not "missing"."""
    template = _template(
        [{"step_id": "search", "tool": "msfragger-closed",
          "inputs": {"database": {"from": "workflow.fasta"}}}],
        [],
    )
    assert "INVALID_PARAM_VALUE" not in _codes(preflight_template(template))


def test_pd5_a_reused_database_step_still_counts_like_the_runner_counts_it() -> None:
    """dag_runner takes the first fasta database_path of ANY step as the workflow FASTA,
    reused or not, so the check must see the same steps."""
    report = preflight_template(_two_searches("/db/full.fasta", "/db/half.fasta"),
                                reused={"search_full"}, fasta_path="/db/run.fasta")
    assert _issues(report, "MULTIPLE_DATABASES"), report.errors


def test_pd5_preflight_and_runner_pick_the_database_with_one_function() -> None:
    from topdown_agent.templates.semantic_preflight import fasta_database_steps
    template = _two_searches("/db/full.fasta", "/db/half.fasta")
    assert [(sid, db) for sid, db in fasta_database_steps(template)] == [
        ("search_full", "/db/full.fasta"), ("search_half", "/db/half.fasta")]


def test_pd5_dotdot_relative_absolute_and_symlink_spellings_are_one_database(tmp_path) -> None:
    ws = tmp_path / "ws"
    (ws / "db" / "sub").mkdir(parents=True)
    real = ws / "db" / "a.fasta"
    real.write_text(">x\nAC\n")
    link = ws / "db" / "link.fasta"
    link.symlink_to(real)
    for other in (str(ws / "db" / "sub" / ".." / "a.fasta"), "db/a.fasta", str(link),
                  "db/sub/../a.fasta"):
        report = preflight_template(_two_searches_joined(str(real), other), workspace=str(ws))
        assert not _issues(report, "MULTIPLE_DATABASES"), (other, report.errors)
    (ws / "db" / "b.fasta").write_text(">y\nAC\n")
    report = preflight_template(_two_searches_joined(str(real), "db/b.fasta"), workspace=str(ws))
    assert _issues(report, "MULTIPLE_DATABASES")


def test_pd5_windows_folds_case_when_comparing_databases(monkeypatch) -> None:
    from topdown_agent.templates import semantic_preflight as sp
    monkeypatch.setattr(sp, "IS_WINDOWS", True)
    report = preflight_template(_two_searches_joined("C:/DB/Full.fasta", "c:/db/full.fasta"))
    assert not _issues(report, "MULTIPLE_DATABASES"), report.errors
    monkeypatch.setattr(sp, "IS_WINDOWS", False)
    report = preflight_template(_two_searches_joined("/DB/Full.fasta", "/db/full.fasta"))
    assert _issues(report, "MULTIPLE_DATABASES")


def test_pd5_relative_paths_without_a_workspace_draw_no_conclusion(tmp_path, monkeypatch) -> None:
    """No workspace (saving a template): a relative path is not resolved against the
    process's directory, so 'db/a.fasta' next to '/x/b.fasta' is not "two libraries"."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "db").mkdir()
    (tmp_path / "db" / "a.fasta").write_text(">a\n")
    report = preflight_template(_two_searches_joined("db/a.fasta", str(tmp_path / "db" / "a.fasta")))
    assert not _issues(report, "MULTIPLE_DATABASES"), report.errors
    report = preflight_template(_two_searches_joined("db/a.fasta", "other/b.fasta"))
    assert not _issues(report, "MULTIPLE_DATABASES"), report.errors
    # two different absolute libraries are still two libraries without a workspace
    report = preflight_template(_two_searches_joined("/db/a.fasta", "/db/b.fasta"))
    assert _issues(report, "MULTIPLE_DATABASES")


def _labelquant_to_tmt(*, via_ionquant: bool = False):
    steps = [
        {"step_id": "report", "tool": "philosopher-report"},
        {"step_id": "lq", "tool": "labelquant"},
        {"step_id": "tmt", "tool": "tmtintegrator"},
    ]
    edges = [{"from": "report", "to": "lq"}, {"from": "lq", "to": "tmt"}]
    if via_ionquant:
        steps.append({"step_id": "iq", "tool": "ionquant"})
        edges = [{"from": "report", "to": "lq"}, {"from": "report", "to": "iq"},
                 {"from": "iq", "to": "tmt"}]
    return _template(steps, edges)


def test_labelquant_into_tmtintegrator_is_refused_with_reason_and_alternative() -> None:
    report = preflight_template(_labelquant_to_tmt())
    issues = [i for i in report.errors if i.code == "LABELQUANT_TMTINTEGRATOR_INCOMPATIBLE"]
    assert len(issues) == 1
    assert issues[0].field == "steps.tmt.inputs"
    # reason (the column layout) and the replacement (IonQuant) both in the text
    assert "Intensity" in issues[0].message and "IonQuant" in issues[0].message


def test_ionquant_into_tmtintegrator_is_still_allowed() -> None:
    report = preflight_template(_labelquant_to_tmt(via_ionquant=True))
    assert "LABELQUANT_TMTINTEGRATOR_INCOMPATIBLE" not in _codes(report)


def test_labelquant_refusal_also_holds_when_submitting() -> None:
    report = preflight_template(_labelquant_to_tmt(), submitting=True)
    assert "LABELQUANT_TMTINTEGRATOR_INCOMPATIBLE" in _codes(report)


def test_labelquant_tool_description_warns_about_tmtintegrator() -> None:
    from topdown_agent.service.specs import TOOL_SPECS

    assert "cannot be fed to TMT-Integrator" in TOOL_SPECS["labelquant"].summary


def test_a_missing_fasta_says_where_the_file_goes() -> None:
    """pruk2026 PXD060431: the agent bound workflow.fasta in the tab but left the
    FASTA out of the run's inputs, read "requires a target FASTA", rebound the
    database slot twice and was refused the same way each time."""
    import yaml

    from topdown_agent.templates.loader import validate

    path = Path(__file__).resolve().parents[2] / "templates" / "official" / "migrated" / "fp-lfq-mbr.yaml"
    report = preflight_template(
        validate(yaml.safe_load(path.read_text())),
        raw_paths=["/d/day30a_1.mzML"], fasta_path=None, submitting=True,
    )
    issue = next(i for i in report.errors if i.code == "MISSING_FASTA")
    assert "datasets" in issue.message and ".fasta" in issue.message


# ── J5: a capability, not a tool name, triggers the rule (L2b §5.2) ─────────────────────────

def _user_pack(source: str, name: str, capabilities: tuple[str, ...]):
    return replace(TOOL_SPECS[source], name=name, origin="user", capabilities=capabilities)


def _with(pack, steps: list[dict], edges: list[dict]):
    specs = {**TOOL_SPECS, pack.name: pack}
    return validate({"id": "semantic-test", "label": "semantic test", "description": "test",
                     "steps": steps, "edges": edges}, origin="user", specs=specs), specs


def _fanout_over(pack):
    return _with(pack,
        [{"step_id": "convert", "tool": pack.name},
         {"step_id": "search", "tool": "msfragger-closed", "map_over": "convert"}],
        [{"from": "convert", "to": "search"}],
    )


def test_j5_a_user_pack_declaring_spectra_producer_is_a_fanout_axis() -> None:
    template, specs = _fanout_over(_user_pack("msconvert", "my-converter", ("spectra_producer",)))
    assert "INVALID_FANOUT_AXIS" not in _codes(preflight_template(template, specs=specs))


def test_j5_the_same_pack_without_the_capability_is_not() -> None:
    template, specs = _fanout_over(_user_pack("msconvert", "my-converter", ()))
    assert "INVALID_FANOUT_AXIS" in _codes(preflight_template(template, specs=specs))


def _rescore_after(pack):
    return _with(pack,
        [{"step_id": "convert", "tool": pack.name},
         {"step_id": "search", "tool": "msfragger-closed"},
         {"step_id": "rescore", "tool": "percolator"},
         {"step_id": "back", "tool": "percolator-to-pepxml"}],
        [{"from": "convert", "to": "search"}, {"from": "search", "to": "rescore"},
         {"from": "rescore", "to": "back"}],
    )


def test_j5_a_builtin_rule_counts_a_user_pack_ancestor_by_its_capability() -> None:
    template, specs = _rescore_after(_user_pack("msconvert", "my-converter", ("spectra_producer",)))
    assert "MISSING_SPECTRA_ANCESTOR" not in _codes(preflight_template(template, specs=specs))
    template, specs = _rescore_after(_user_pack("msconvert", "my-converter", ()))
    assert "MISSING_SPECTRA_ANCESTOR" in _codes(preflight_template(template, specs=specs))


def test_j5_a_capability_changes_no_origin_or_trust_field(tmp_path) -> None:
    from tests.helpers.user_pack import clone_pack_fixture
    from topdown_agent.service import packs

    src = Path(__file__).resolve().parents[1] / "service" / "_toolpack_fixtures" / "demotool" / "9.9.9"
    plain_suite = clone_pack_fixture(src, tmp_path / "plain")
    plain = packs.load_suite(plain_suite, origin="user", strict=False)["demotool"]
    cap_suite = clone_pack_fixture(
        src,
        tmp_path / "cap",
        lambda d: d.update(capabilities=["spectra_producer", "decoy_database_producer"]),
    )
    capable = packs.load_suite(cap_suite, origin="user", strict=False)["demotool"]
    assert capable.capabilities == ("spectra_producer", "decoy_database_producer")
    for field in ("origin", "network", "launcher", "runtime", "default_binary", "registry_root"):
        assert getattr(capable, field) == getattr(plain, field), field


def test_j5_a_user_pack_declaring_samples_gets_the_manifest_derivation() -> None:
    from topdown_agent.runtime import sample_derive

    pack = _user_pack("philosopher-report", "my-report", ("sample_grouped_report",))
    got = sample_derive.derive(pack, {}, None, Path("."), per_run=True)
    assert got.params == {"experiments": ["*"]}


def test_j5_a_user_pack_decoy_producer_is_the_runs_database_step() -> None:
    from topdown_agent.templates.semantic_preflight import fasta_database_steps

    pack = replace(
        _user_pack("msfragger-closed", "my-decoys", ("decoy_database_producer",)),
        outputs=TOOL_SPECS["philosopher-database"].outputs,
    )
    template, specs = _with(pack,
        [{"step_id": "db", "tool": pack.name, "params": {"database_path": "/x/a.fasta"}},
         {"step_id": "search", "tool": "msfragger-closed", "params": {"database_path": "/x/b.fasta"}}],
        [{"from": "db", "to": "search"}])
    assert [sid for sid, _ in fasta_database_steps(template, specs=specs)] == ["search"]
    assert "MULTIPLE_DATABASES" not in _codes(preflight_template(template, specs=specs))


# ── P1-4: single-step rules are meta.yml validate[] entries, run for any tool ───────────────

def _labelquant_pack():
    return _user_pack("labelquant", "my-quant", ("isobaric_quant_psm",))


def test_p1_4_a_user_pack_with_the_same_validate_rule_is_refused_at_submit() -> None:
    pack = _labelquant_pack()
    template, specs = _with(pack,
        [{"step_id": "report", "tool": "philosopher-report"}, {"step_id": "lq", "tool": pack.name}],
        [{"from": "report", "to": "lq"}])
    report = preflight_template(template, specs=specs, submitting=True,
                                dataset_context={"labeling": "TMT10"})
    found = [i for i in report.errors if i.code == "LABELQUANT_PLEX_MISSING"]
    assert found and found[0].field == "steps.lq.params.plex"
    assert "TMT10" in found[0].message and found[0].message.isascii()


def test_p1_4_the_rules_are_declared_not_hooks() -> None:
    from topdown_agent.service.checks import PREFLIGHT_RULES

    declared = {(tool, r.code) for tool, s in TOOL_SPECS.items() for r in s.validate_rules
                if r.rule in PREFLIGHT_RULES}
    assert declared >= {("msfragger-closed", "LABILE_Y_ION_CONTRADICTION"),
                        ("ionquant", "MISSING_ANNOTATION"), ("tmtintegrator", "MISSING_ANNOTATION"),
                        ("labelquant", "LABELQUANT_PLEX_MISSING")}
    assert not hasattr(TOOL_SPECS["ionquant"], "preflight") and not hasattr(TOOL_SPECS["labelquant"], "preflight")


def test_p1_4_ionquant_missing_annotation_reads_in_english() -> None:
    template = _template(
        [{"step_id": "report", "tool": "philosopher-report"},
         {"step_id": "quant", "tool": "ionquant", "params": {"perform_isoquant": True}}],
        [{"from": "report", "to": "quant"}])
    found = [i for i in preflight_template(template, submitting=True).errors
             if i.code == "MISSING_ANNOTATION"]
    assert found and found[0].message.isascii() and "quant" in found[0].message


def test_p1_6_an_artifact_filter_follows_the_slot_types_extensions() -> None:
    """A slot that lists no extensions takes those of its artifact type (packs/_formats/types.yaml):
    MSFragger's database slot takes a .fasta product, DIA-NN's library slot a .tsv one."""
    report = preflight_template(_search_with({
        "spectra": {"from": "workflow.raw"}, "database": {"from": "database.fasta"}}))
    assert "INCOMPATIBLE_ARTIFACT" not in _codes(report), report.errors
    assert not any(hasattr(slot, "filter_extensions") for slot in TOOL_SPECS["diann"].inputs)


def test_p2_2_a_preflight_hook_sees_no_tool_names() -> None:
    from dataclasses import fields

    from topdown_agent.service.packs.graph import StepView

    assert "tool" not in {f.name for f in fields(StepView)}
