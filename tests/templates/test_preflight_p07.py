"""P0-7: what preflight now refuses or accepts (A6, A7, A10, A11, A12, TOOL_UNAVAILABLE)."""
from __future__ import annotations

from topdown_agent.templates.loader import validate
from topdown_agent.templates.semantic_preflight import preflight_template


def _template(steps: list[dict], edges: list[dict] | None = None, tid: str = "p07-test"):
    return validate({"id": tid, "label": "p07", "description": "test",
                     "steps": steps, "edges": edges or []}, origin="user")


def _errors(report) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for i in report.errors:
        out.setdefault(i.code, []).append(f"{i.field}: {i.message}")
    return out


# ── A6: a string parameter with a declared choice list ───────────────────────

def test_a_str_param_outside_its_choice_list_is_refused() -> None:
    for tool, param in (("msfragger-closed", "labile_search_mode"),
                        ("msfragger-closed", "output_format"),
                        ("philosopher-database", "enzyme"),
                        ("ionquant", "isotype")):
        report = preflight_template(_template(
            [{"step_id": "s", "tool": tool, "params": {param: "definitely-not-a-choice"}}]))
        fields = [i.field for i in report.errors if i.code == "INVALID_PARAM_VALUE"]
        assert f"steps.s.params.{param}" in fields, (tool, param, report.errors)


def test_a_str_param_inside_its_choice_list_is_accepted() -> None:
    from topdown_agent.service.specs import TOOL_SPECS
    choice = TOOL_SPECS["msfragger-closed"].param_defs["labile_search_mode"].enum_values[0]
    report = preflight_template(_template(
        [{"step_id": "s", "tool": "msfragger-closed", "params": {"labile_search_mode": choice}}]))
    assert "steps.s.params.labile_search_mode" not in [i.field for i in report.errors]


# ── TOOL_UNAVAILABLE: warning while drafting, error when submitting ──────────

def _gone() -> dict:
    from topdown_agent.service.tool_status import DISABLED, MISSING, ToolStatus
    return {"msconvert": ToolStatus("msconvert", MISSING, False, True, "找不到程序 /x/msconvert"),
            "topfd": ToolStatus("topfd", DISABLED, False, True, "工具「TopFD」已在设置中停用")}


def test_a_missing_tool_warns_in_a_draft_and_blocks_a_submit() -> None:
    template = _template([{"step_id": "c", "tool": "msconvert"}])
    draft = preflight_template(template, unavailable=_gone())
    assert any(w.code == "TOOL_UNAVAILABLE" and w.field == "steps.c.tool"
               and "找不到程序" in w.message for w in draft.warnings)
    assert "TOOL_UNAVAILABLE" not in {e.code for e in draft.errors}
    submit = preflight_template(template, unavailable=_gone(), submitting=True,
                                raw_paths=["/d/a.mzML"])
    assert [e.message for e in submit.errors if e.code == "TOOL_UNAVAILABLE"] == [
        "找不到程序 /x/msconvert"]
    assert submit.errors[0].code == "TOOL_UNAVAILABLE"      # said first


def test_a_disabled_tool_is_the_same_structured_issue() -> None:
    template = _template([{"step_id": "d", "tool": "topfd"}])
    report = preflight_template(template, unavailable=_gone(), submitting=True,
                                raw_paths=["/d/a.mzML"])
    assert any(e.code == "TOOL_UNAVAILABLE" and "已在设置中停用" in e.message
               for e in report.errors)


def test_availability_is_off_unless_asked_for() -> None:
    """Saving a template must not fail on a machine that lacks one of its tools."""
    report = preflight_template(_template([{"step_id": "c", "tool": "msconvert"}]),
                                submitting=False)
    assert not [i for i in (*report.errors, *report.warnings) if i.code == "TOOL_UNAVAILABLE"]


# ── A10: a required parameter the run fills from the dataset ─────────────────

_TMT = [
    {"step_id": "convert", "tool": "msconvert", "params": {"output_format": "mzML"}},
    {"step_id": "search", "tool": "msfragger-closed"},
    {"step_id": "perc", "tool": "percolator"},
    {"step_id": "p2p", "tool": "percolator-to-pepxml"},
    {"step_id": "report", "tool": "philosopher-report"},
    {"step_id": "lq", "tool": "labelquant"},
    {"step_id": "tmt", "tool": "tmtintegrator"},
]
_TMT_EDGES = [{"from": a, "to": b} for a, b in (
    ("convert", "search"), ("search", "perc"), ("perc", "p2p"), ("p2p", "report"),
    ("report", "lq"), ("convert", "lq"), ("lq", "tmt"))]


def test_tmt_annotation_is_not_missing_when_the_dataset_supplies_it() -> None:
    report = preflight_template(
        _template(_TMT, _TMT_EDGES), raw_paths=["/d/a.mzML"], fasta_path="/d/db.fasta",
        annotation_path="/d/annotation.txt", dataset_context={"labeling": "TMT10"},
        submitting=True)
    assert not [e for e in report.errors
                if e.field == "steps.tmt.params.annotation_file"], report.errors


def test_tmt_annotation_is_missing_when_nothing_supplies_it() -> None:
    report = preflight_template(
        _template(_TMT, _TMT_EDGES), raw_paths=["/d/a.mzML"], fasta_path="/d/db.fasta",
        dataset_context={"labeling": "TMT10"}, submitting=True)
    assert {e.code for e in report.errors} >= {"MISSING_ANNOTATION"}


def test_maxquant_fasta_param_is_filled_from_the_dataset_fasta() -> None:
    template = _template([{"step_id": "mq", "tool": "maxquant"}])
    assert not [e for e in preflight_template(
        template, raw_paths=["/d/a.raw"], fasta_path="/d/db.fasta", submitting=True).errors
        if e.field == "steps.mq.params.fasta_path"]
    # Submitting with no FASTA anywhere: the parameter really is missing.
    assert [e for e in preflight_template(
        template, raw_paths=["/d/a.raw"], submitting=True).errors
        if e.field == "steps.mq.params.fasta_path"]


# ── A11: a binding must fit the slot it names ────────────────────────────────

def test_raw_bound_to_a_database_slot_is_refused() -> None:
    report = preflight_template(_template([
        {"step_id": "msp", "tool": "mspathfindert",
         "inputs": {"database": {"from": "workflow.raw"}}}]))
    assert "INCOMPATIBLE_WORKFLOW_SOURCE" in _errors(report), report.errors
    assert any("msp" in m for m in _errors(report)["INCOMPATIBLE_WORKFLOW_SOURCE"])


def test_a_fasta_bound_to_a_spectra_slot_is_refused() -> None:
    report = preflight_template(_template(
        [{"step_id": "convert", "tool": "msconvert", "params": {"output_format": "mzML"}},
         {"step_id": "deconv", "tool": "topfd"},
         {"step_id": "search", "tool": "toppic",
          "inputs": {"spectra": {"from": "workflow.fasta"}}}],
        [{"from": "convert", "to": "deconv"}, {"from": "deconv", "to": "search"}]))
    assert any("search" in m for m in _errors(report).get("INCOMPATIBLE_WORKFLOW_SOURCE", [])), \
        report.errors


def test_a_binding_that_fits_its_slot_is_accepted() -> None:
    report = preflight_template(_template([
        {"step_id": "msp", "tool": "mspathfindert",
         "inputs": {"database": {"from": "workflow.fasta"}}}]))
    assert "INCOMPATIBLE_WORKFLOW_SOURCE" not in _errors(report)


def test_a_group_name_binding_fits_the_member_that_takes_the_type() -> None:
    """The false positive the 91-pair matrix caught: four diaPASEF templates bind DIA-NN's
    `spectra` to workflow.raw, which here is a Bruker .d. `spectra` names the whole group
    (spectra / spectra_raw / spectra_bruker_d / spectra_mzxml); the runtime puts the .d in
    the member that takes it. A strict by-role check refused them."""
    template = _template([{"step_id": "q", "tool": "diann",
                           "inputs": {"spectra": {"from": "workflow.raw"}}}])
    report = preflight_template(template, raw_paths=["/d/run1.d", "/d/run2.d"], submitting=True)
    assert "INCOMPATIBLE_WORKFLOW_SOURCE" not in _errors(report), report.errors


# ── A12: the run's real input types, and what msconvert really writes ────────

_CONVERT_CHAIN = [
    {"step_id": "convert", "tool": "msconvert"},
    {"step_id": "search", "tool": "msfragger-closed"},
    {"step_id": "perc", "tool": "percolator"},
    {"step_id": "p2p", "tool": "percolator-to-pepxml"},
]
_CHAIN_EDGES = [{"from": "convert", "to": "search"}, {"from": "search", "to": "perc"},
                {"from": "perc", "to": "p2p"}]


def test_msconvert_to_mzxml_cannot_feed_a_step_that_needs_mzml() -> None:
    steps = [dict(s) for s in _CONVERT_CHAIN]
    steps[0]["params"] = {"output_format": "mzXML"}
    report = preflight_template(
        _template(steps, _CHAIN_EDGES), raw_paths=["/d/a.raw"], fasta_path="/d/db.fasta",
        submitting=True)
    assert any(e.code == "MISSING_INPUT" and "p2p" in e.field for e in report.errors), report.errors


def test_msconvert_to_mzml_still_feeds_it() -> None:
    steps = [dict(s) for s in _CONVERT_CHAIN]
    steps[0]["params"] = {"output_format": "mzML"}
    report = preflight_template(
        _template(steps, _CHAIN_EDGES), raw_paths=["/d/a.raw"], fasta_path="/d/db.fasta",
        submitting=True)
    assert not [e for e in report.errors if e.code == "MISSING_INPUT"], report.errors


def test_msconvert_to_mgf_cannot_feed_msfragger() -> None:
    report = preflight_template(
        _template([{"step_id": "convert", "tool": "msconvert", "params": {"output_format": "mgf"}},
                   {"step_id": "search", "tool": "msfragger-closed"}],
                  [{"from": "convert", "to": "search"}]),
        raw_paths=["/d/a.raw"], fasta_path="/d/db.fasta", submitting=True)
    assert any(e.code == "MISSING_INPUT" and "search" in e.field for e in report.errors), report.errors


def test_mzxml_input_does_not_fill_a_slot_that_wants_mzml() -> None:
    """The run's inputs are mzXML, so a root step that reads only mzML has nothing."""
    template = _template([{"step_id": "p2p", "tool": "percolator-to-pepxml"}])
    with_mzxml = preflight_template(template, raw_paths=["/d/a.mzXML"], submitting=True)
    with_mzml = preflight_template(template, raw_paths=["/d/a.mzML"], submitting=True)
    spectra = lambda r: [e for e in r.errors if e.field.endswith("inputs.spectra")]  # noqa: E731
    assert spectra(with_mzxml) and not spectra(with_mzml)


# ── PF-6: a template's data requirements follow the graph made from it ───────

def test_data_requirements_apply_through_the_source_template_id() -> None:
    steps = [{"step_id": "convert", "tool": "msconvert"}]
    one_shot = _template(steps, tid="oneshot-1a2b3c4d")
    ctx = {"labeling": "LFQ"}
    plain = preflight_template(one_shot, raw_paths=["/d/a.mzML"], dataset_context=ctx,
                               submitting=True)
    assert "LABELING_MISMATCH" not in {e.code for e in plain.errors}      # was invisible
    carried = preflight_template(one_shot, raw_paths=["/d/a.mzML"], dataset_context=ctx,
                                 submitting=True, requirements_id="fp-nonspecific-hla-tmt10")
    mismatch = [e for e in carried.errors if e.code == "LABELING_MISMATCH"]
    assert mismatch and "fp-nonspecific-hla-tmt10" in mismatch[0].message
