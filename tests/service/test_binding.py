"""binding.resolve: typed input slots → files, read-only (design §7.4)."""
from __future__ import annotations


from dataclasses import dataclass, field

from topdown_agent.service.binding import artifact_type, resolve
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.templates.models import InputBinding


@dataclass
class _Step:
    step_id: str
    tool: str
    params: dict = field(default_factory=dict)
    inputs: tuple = ()


@dataclass
class _Edge:
    src: str
    dst: str


@dataclass
class _Template:
    steps: list[_Step]
    edges: list[_Edge]


def _tpl(steps: list[_Step], edges: list[tuple[str, str]]) -> _Template:
    return _Template(steps, [_Edge(a, b) for a, b in edges])


def _run(tpl: _Template, step_id: str, produced: dict, wf: dict | None = None):
    step = next(s for s in tpl.steps if s.step_id == step_id)
    wf = {"raw": ["/w/a.raw"], "fasta": ["/w/target.fasta"], "annotation": [], **(wf or {})}
    return resolve(tpl, step, produced, wf, TOOL_SPECS)


def _roles(res) -> dict[str, dict]:
    return {b["role"]: b for b in res.bindings}


DECOY = "/o/database/database-decoys-x.fas"


# ── artifact types come from the producer's declarations ────────────────────


def test_report_refuses_a_search_engines_unvalidated_pepxml() -> None:
    """P13: MSFragger's pepXML satisfies report's `pepxml` slot by type but has
    no PeptideProphet probabilities; ProteinProphet stopped on it at run time."""
    tpl = _tpl([_Step("search", "msfragger-closed"), _Step("report", "philosopher-report")],
               [("search", "report")])
    res = _run(tpl, "report", {"search": ["/o/search/a.pepXML", "/o/search/a.pin"]})
    assert "psms" not in _roles(res)
    assert [m["role"] for m in res.missing] == ["psms"]
    assert "peptideprophet" in res.missing[0]["reason"]


def test_an_explicit_binding_to_the_unvalidated_pepxml_is_refused_too() -> None:
    tpl = _tpl([_Step("search", "msfragger-closed"),
                _Step("report", "philosopher-report",
                      inputs=(InputBinding("psms", "search"),))],
               [("search", "report")])
    res = _run(tpl, "report", {"search": ["/o/search/a.pepXML"]})
    assert "psms" not in _roles(res)
    assert [m["role"] for m in res.missing] == ["psms"]


def test_report_takes_the_validated_pepxml() -> None:
    tpl = _tpl([_Step("search", "msfragger-closed"), _Step("validate", "peptideprophet"),
                _Step("report", "philosopher-report")],
               [("search", "validate"), ("validate", "report")])
    res = _run(tpl, "report", {"search": ["/o/search/a.pepXML"],
                               "validate": ["/o/validate/interact-a.pep.xml"]})
    assert _roles(res)["psms"]["files"] == ["/o/validate/interact-a.pep.xml"]
    assert res.missing == []


def test_output_type_comes_from_the_producers_declarations() -> None:
    topfd = TOOL_SPECS["topfd"].outputs
    assert artifact_type("/o/deconv/a_ms2.msalign", topfd) == "msalign.ms2"
    assert artifact_type("/o/deconv/a_file/a_ms1.msalign", topfd) == "msalign.ms1"
    assert artifact_type("/o/deconv/a.log", topfd) == "file"
    mq = TOOL_SPECS["maxquant"].outputs
    assert artifact_type("/o/mq/combined/txt/evidence.txt", mq) == "maxquant_txt.evidence"
    assert artifact_type("/o/mq/combined/txt/peptides.txt", mq) == "maxquant_txt"


# ── "any one of" slot groups (A3 convention) ────────────────────────────────


def test_msconvert_takes_raw_or_mzml() -> None:
    tpl = _tpl([_Step("convert", "msconvert")], [])
    raw = _run(tpl, "convert", {})
    assert list(_roles(raw)) == ["spectra"] and raw.missing == []
    mzml = _run(tpl, "convert", {}, {"raw": ["/w/a.mzML"]})
    assert list(_roles(mzml)) == ["spectra_mzml"] and mzml.missing == []
    none = _run(tpl, "convert", {}, {"raw": []})
    assert [(m["role"], m["code"]) for m in none.missing] == [("spectra", "MISSING_INPUT")]


def test_promex_takes_one_of_pbf_mzml_raw() -> None:
    tpl = _tpl([_Step("pbf", "pbfgen"), _Step("features", "promex")], [("pbf", "features")])
    res = _run(tpl, "features", {"pbf": ["/o/pbf/a.pbf"]})
    # The pbf from its parent, and not the workflow raw on top of it.
    assert res.input_files == ["/o/pbf/a.pbf"]
    assert _roles(res)["spectra"]["wiring"] == "edge"
    root = _tpl([_Step("features", "promex")], [])
    assert _run(root, "features", {}).input_files == ["/w/a.raw"]
    assert _run(root, "features", {}, {"raw": ["/w/a.mzML"]}).input_files == ["/w/a.mzML"]


def test_a_group_the_validator_does_not_require_may_stay_empty() -> None:
    tpl = _tpl([_Step("pp", "peptideprophet"), _Step("loc", "ptmprophet")], [("pp", "loc")])
    res = _run(tpl, "loc", {"pp": ["/o/pp/interact-pp.pep.xml"]}, {"raw": []})
    assert res.missing == []


# ── the §7.4 rewrite table ──────────────────────────────────────────────────


def test_msfragger_takes_the_upstream_decoy_db_and_records_the_override() -> None:
    tpl = _tpl([
        _Step("convert", "msconvert"), _Step("database", "philosopher-database"),
        _Step("search", "msfragger-closed", {"database_path": "/data/target_only.fasta"}),
    ], [("convert", "search"), ("database", "search")])
    res = _run(tpl, "search", {"convert": ["/o/convert/a.mzML"], "database": [DECOY]})
    db = _roles(res)["database"]
    assert (db["files"], db["source_step"], db["wiring"]) == ([DECOY], "database", "param_injection")
    assert res.param_values == {"database_path": DECOY}
    assert res.input_files == ["/o/convert/a.mzML"]
    assert [(o["param"], o["requested"], o["effective"]) for o in res.overrides] == [
        ("database_path", "/data/target_only.fasta", DECOY)]


def test_without_a_database_step_the_workflow_fasta_is_used_without_error() -> None:
    tpl = _tpl([_Step("convert", "msconvert"),
                _Step("search", "msfragger-closed", {"database_path": ""})],
               [("convert", "search")])
    res = _run(tpl, "search", {"convert": ["/o/convert/a.mzML"]})
    db = _roles(res)["database"]
    assert (db["files"], db["source_step"], db["wiring"]) == (
        ["/w/target.fasta"], None, "param_injection")
    assert res.missing == [] and res.overrides == []


def test_percolator_to_pepxml_fills_three_slots_from_nearest() -> None:
    tpl = _tpl([
        _Step("convert", "msconvert"), _Step("search", "msfragger-closed"),
        _Step("perc", "percolator"), _Step("p2p", "percolator-to-pepxml"),
    ], [("convert", "search"), ("search", "perc"), ("perc", "p2p")])
    res = _run(tpl, "p2p", {
        "convert": ["/o/convert/a.mzML"],
        "search": ["/o/search/a.pepXML", "/o/search/a.pin"],
        "perc": ["/o/perc/target_psms.tsv", "/o/perc/decoy_psms.tsv"],
    })
    got = {r: (b["files"], b["source_step"], b["wiring"]) for r, b in _roles(res).items()}
    assert got == {
        "percolator_psms": (["/o/perc/target_psms.tsv", "/o/perc/decoy_psms.tsv"], "perc", "edge"),
        "pin": (["/o/search/a.pin"], "search", "ancestor"),
        "pepxml": (["/o/search/a.pepXML"], "search", "ancestor"),
        "spectra": (["/o/convert/a.mzML"], "convert", "ancestor"),
    }
    assert sorted(res.synthetic_edges) == [("convert", "p2p"), ("search", "p2p")]
    assert res.missing == []


def test_tmtintegrator_takes_the_quant_psm_not_the_report_one() -> None:
    tpl = _tpl([
        _Step("report", "philosopher-report"), _Step("quant", "labelquant"),
        _Step("tmt", "tmtintegrator"),
    ], [("report", "quant"), ("report", "tmt"), ("quant", "tmt")])
    res = _run(tpl, "tmt", {
        "report": ["/o/report/psm.tsv", "/o/report/peptide.tsv"],
        "quant": ["/o/quant/psm.tsv"],
    }, {"annotation": ["/w/annotation.tsv"]})
    assert _roles(res)["psms"]["files"] == ["/o/quant/psm.tsv"]
    assert res.param_values == {"annotation_file": "/w/annotation.tsv"}


def test_toppic_feature_slot_may_be_absent() -> None:
    tpl = _tpl([_Step("deconv", "topfd"), _Step("search", "toppic")], [("deconv", "search")])
    res = _run(tpl, "search", {"deconv": ["/o/deconv/a_ms2.msalign", "/o/deconv/a_ms1.msalign"]})
    assert res.input_files == ["/o/deconv/a_ms2.msalign", "/w/target.fasta"]
    assert res.missing == []


def test_an_explicit_binding_wins_and_fills_the_slot_its_files_fit() -> None:
    search = _Step("search", "toppic", inputs=(
        InputBinding("spectra", "deconv._ms2.msalign"),
        InputBinding("fasta", "workflow.fasta"),
        InputBinding("feature", "deconv._ms2.feature"),
    ))
    tpl = _tpl([_Step("deconv", "topfd"), search], [("deconv", "search")])
    res = _run(tpl, "search", {"deconv": [
        "/o/deconv/a_ms1.msalign", "/o/deconv/a_ms2.msalign",
        "/o/deconv/a_ms1.feature", "/o/deconv/a_ms2.feature",
    ]})
    got = {r: (b["files"], b["wiring"]) for r, b in _roles(res).items()}
    assert got == {
        "spectra": (["/o/deconv/a_ms2.msalign"], "edge"),
        "database": (["/w/target.fasta"], "workflow"),
        "feature": (["/o/deconv/a_ms2.feature"], "edge"),
    }
    assert all("explicit binding" in b["reason"] for b in res.bindings)


def test_a_required_slot_nothing_fills_is_missing_input() -> None:
    tpl = _tpl([_Step("search", "msfragger-closed"), _Step("fix", "crystalc")],
               [("search", "fix")])
    res = _run(tpl, "fix", {"search": ["/o/search/a.pepXML", "/o/search/a.pin"]}, {"raw": []})
    assert [(m["role"], m["code"]) for m in res.missing] == [("spectra", "MISSING_INPUT")]


# ── the decoy library is a workflow-wide resource (C1 Task 1) ───────────────


def test_a_database_step_off_the_branch_still_supplies_the_decoy_library() -> None:
    """FragPipe templates draw no database→search edge.

    `nearest` cannot reach the decoy library across branches, so the slot fell
    back to the user's plain target FASTA — a target-only DB makes MSFragger
    emit 0 decoys and silently breaks FDR downstream. The old R7 injected it by
    tool name; the whole-graph scan does it by type.
    """
    tpl = _tpl([
        _Step("convert", "msconvert"), _Step("database", "philosopher-database"),
        _Step("search", "msfragger-closed", {"database_path": ""}),
    ], [("convert", "search")])          # NO database → search edge
    res = _run(tpl, "search", {"convert": ["/o/convert/a.mzML"], "database": [DECOY]})
    db = _roles(res)["database"]
    assert (db["files"], db["source_step"], db["wiring"]) == (
        [DECOY], "database", "workflow_scan")
    assert res.param_values == {"database_path": DECOY}
    assert res.synthetic_edges == [("database", "search")]
    assert [(o["param"], o["requested"], o["effective"]) for o in res.overrides] == [
        ("database_path", "", DECOY)]


def test_a_reachable_database_step_is_still_taken_by_the_ordinary_rule() -> None:
    """The scan is a fallback: an edge to the database step wins as before."""
    tpl = _tpl([
        _Step("convert", "msconvert"), _Step("database", "philosopher-database"),
        _Step("search", "msfragger-closed", {"database_path": ""}),
    ], [("convert", "search"), ("database", "search")])
    res = _run(tpl, "search", {"convert": ["/o/convert/a.mzML"], "database": [DECOY]})
    db = _roles(res)["database"]
    assert (db["files"], db["wiring"]) == ([DECOY], "param_injection")
    assert res.synthetic_edges == []


def test_two_database_steps_are_a_conflict_the_template_author_must_settle() -> None:
    """Picking one of two decoy libraries by luck would search the wrong DB."""
    tpl = _tpl([
        _Step("convert", "msconvert"),
        _Step("db_a", "philosopher-database"), _Step("db_b", "philosopher-database"),
        _Step("search", "msfragger-closed", {"database_path": ""}),
    ], [("convert", "search")])
    res = _run(tpl, "search", {"convert": ["/o/convert/a.mzML"],
                               "db_a": [DECOY], "db_b": ["/o/db_b/b-decoys-x.fas"]})
    assert [(m["role"], m["code"]) for m in res.missing] == [("database", "MISSING_INPUT")]
    assert "db_a" in res.missing[0]["reason"] and "db_b" in res.missing[0]["reason"]
    assert "database" not in _roles(res)


def test_without_any_database_step_the_workflow_fasta_is_still_used() -> None:
    """The scan finds nothing and the existing workflow fallback stands."""
    tpl = _tpl([_Step("convert", "msconvert"),
                _Step("search", "msfragger-closed", {"database_path": ""})],
               [("convert", "search")])
    res = _run(tpl, "search", {"convert": ["/o/convert/a.mzML"]})
    assert _roles(res)["database"]["files"] == ["/w/target.fasta"]
    assert res.missing == [] and res.overrides == [] and res.synthetic_edges == []


def test_a_single_slot_takes_one_file_a_multiple_slot_takes_the_nearest_ring() -> None:
    tpl = _tpl([
        _Step("database", "philosopher-database"), _Step("r1", "philosopher-report"),
        _Step("r2", "philosopher-report"), _Step("iq", "ionquant"),
        _Step("pp", "peptideprophet"),
    ], [("database", "pp"), ("r1", "iq"), ("r2", "iq")])
    pp = _run(tpl, "pp", {"database": [DECOY]})
    assert _roles(pp)["database"]["files"] == [DECOY]   # not the workflow fasta too
    iq = _run(tpl, "iq", {"r1": ["/o/r1/psm.tsv"], "r2": ["/o/r2/psm.tsv"]})
    psms = [(b["source_step"], b["files"]) for b in iq.bindings if b["role"] == "psms"]
    assert psms == [("r1", ["/o/r1/psm.tsv"]), ("r2", ["/o/r2/psm.tsv"])]   # one record per source


# ── PF-34: a database step must not be fed a decoy library by the scan ───────

def test_database_steps_do_not_scan_each_other_into_a_cycle() -> None:
    """decoy-database / philosopher-database take a plain FASTA. The whole-graph scan
    used to hand each one the other's decoy library, giving db_a <-> db_b edges and
    a 'DAG cycle' at submit."""
    for tool_a, tool_b in (("decoy-database", "philosopher-database"),
                           ("philosopher-database", "decoy-database"),
                           ("decoy-database", "decoy-database")):
        tpl = _tpl([_Step("db_a", tool_a), _Step("db_b", tool_b)], [])
        produced = {"db_a": [DECOY], "db_b": ["/o/db_b/b-decoys-x.fas"]}
        edges = []
        for sid in ("db_a", "db_b"):
            res = _run(tpl, sid, produced)
            edges += res.synthetic_edges
            assert res.missing == [], (tool_a, tool_b, sid, res.missing)
        assert edges == [], (tool_a, tool_b, edges)


def test_two_database_steps_in_one_graph_still_topologically_order() -> None:
    """Through the real plan compiler and the runner's own ordering: no 'DAG cycle'."""
    import pytest
    from topdown_agent.runtime.dag_plan import compile_execution_plan
    from topdown_agent.runtime.dag_runner import _topological_order
    from topdown_agent.templates.loader import validate

    for tools in (("decoy-database", "philosopher-database"),
                  ("decoy-database", "decoy-database")):
        t = validate({"id": "t", "label": "t", "description": "t", "schema_version": 1,
                      "steps": [{"step_id": "db1", "tool": tools[0]},
                                {"step_id": "db2", "tool": tools[1]}],
                      "edges": []}, origin="user")
        plan = compile_execution_plan(t)
        try:
            _topological_order(list(t.steps), list(t.edges) + [
                _Edge(a, b) for a, b in plan.synthetic_edges])
        except ValueError as exc:
            pytest.fail(f"{tools}: {exc}")


def test_missing_input_names_a_file_the_slot_would_read_but_cannot_type() -> None:
    from types import SimpleNamespace

    from topdown_agent.service.specs import OutputDecl

    specs = {**TOOL_SPECS, "comet-search": SimpleNamespace(
        outputs=(OutputDecl("*.pep.xml", "file"),), inputs=())}
    tpl = _tpl([_Step("cv", "comet-search"), _Step("pp", "peptideprophet")], [("cv", "pp")])
    step = tpl.steps[1]
    res = resolve(tpl, step, {"cv": ["/o/cv/a.pep.xml"]},
                  {"raw": [], "fasta": ["/w/t.fasta"], "annotation": []}, specs)
    reason = next(m["reason"] for m in res.missing if m["role"] == "psms")
    assert "a.pep.xml (type file, from cv)" in reason
    assert ".pep.xml" in reason and "not pepxml" in reason


def test_binding_record_keeps_explicit_bindings_by_role() -> None:
    from topdown_agent.service.binding import binding_record

    bound = (InputBinding("spectra", "workflow.raw", ("a", "b")), InputBinding("db", "build.tsv"))
    assert binding_record(bound) == {"spectra": {"from": "workflow.raw", "sample_keys": ["a", "b"]},
                                     "db": {"from": "build.tsv"}}
    assert binding_record(()) == {}
