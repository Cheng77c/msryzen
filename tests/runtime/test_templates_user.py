"""A successful run sedimented into a parameterised user template (M7 7c).

The tab under test is the real S05 graph document from the bench self-test
fixture (``scripts/bench/_selftest/fixtures/b2-bu-closed-run/graph_doc.json``):
philosopher-database → MSFragger → PeptideProphet → Philosopher report, with
the two workflow-level bindings a workbench run actually writes.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


import pytest
import yaml

from topdown_agent.runtime import templates_user as tu
from topdown_agent.templates.models import TemplateValidationError

FIXTURE = (
    Path(__file__).resolve().parent.parent.parent
    / "scripts/bench/_selftest/fixtures/b2-bu-closed-run/graph_doc.json"
)


def _tab() -> dict:
    doc = json.loads(FIXTURE.read_text())
    return doc["tabs"][0]


def _tuned_tab() -> dict:
    """The fixture tab as it looks after somebody tuned it and ran it once."""
    tab = _tab()
    by_id = {s["step_id"]: s for s in tab["steps"]}
    by_id["search"]["params"] = {
        "precursor_tolerance_ppm": 20,
        "database_path": "/share/jubao/data/erwinia_td.fasta",
        "binary_path": "/opt/msfragger/MSFragger-4.1.jar",
    }
    by_id["validate"]["params"] = {"decoy_prefix": "rev_", "combine": False}
    return tab


def _nodes() -> list[dict]:
    """What ``list_latest_nodes_by_tab`` hands back after a green run."""
    def node(step_id: str, tool: str, facts: dict | None = None,
             status: str = "COMPLETED") -> dict:
        return {
            "node_id": f"n-{step_id}", "tool": tool, "status": status,
            "duration_seconds": 12.5,
            "metadata": {
                "workflow_step_id": step_id,
                "execution": {"facts": facts} if facts is not None else {},
            },
        }

    return [
        node("db", "philosopher-database",
             {"fasta": {"file": "/share/out/db/rev_erwinia.fasta",
                        "records": 8_420, "target": 4_210, "decoy": 4_210},
              "facts_status": "ok"}),
        node("search", "msfragger-closed",
             {"xml_tag": {"files": {"/share/out/search/a.pepXML": 3_142}, "count": 3_142},
              "facts_status": "ok"}),
        node("validate", "peptideprophet",
             {"psm": {"file": "/share/out/validate/psm.tsv", "rows": 2_800,
                      "target": 2_760, "decoy": 40, "target_at_q": 2_401},
              "facts_status": "ok"}),
        node("report", "philosopher-report",
             {"identifications": {"file": "/share/out/report/psm.tsv",
                                  "count": 2_401, "proteins": 612},
              "facts_status": "ok"}),
    ]


# ── parametrisation ──────────────────────────────────────────────────────────


def test_path_parameters_become_blank_slots_with_a_file_name_hint() -> None:
    data = tu.build_template(tab=_tuned_tab(), template_id="s05-closed",
                             thread_id="t-1")
    search = next(s for s in data["steps"] if s["step_id"] == "search")
    # Blanked, not dropped: database_path is a required parameter and the
    # semantic preflight refuses a template that is missing one.
    assert search["params"]["database_path"] == ""
    hints = {(s["step_id"], s.get("name")): s.get("hint")
             for s in data["metadata"]["slots"] if s["kind"] == "param"}
    assert hints[("search", "database_path")] == "erwinia_td.fasta"
    assert "/share/jubao" not in yaml.safe_dump(data)


def test_tuned_parameters_ride_along_as_the_templates_defaults() -> None:
    data = tu.build_template(tab=_tuned_tab(), template_id="s05-closed")
    search = next(s for s in data["steps"] if s["step_id"] == "search")
    validate = next(s for s in data["steps"] if s["step_id"] == "validate")
    assert search["params"]["precursor_tolerance_ppm"] == 20
    assert validate["params"] == {"decoy_prefix": "rev_", "combine": False}


def test_binary_path_is_dropped_because_it_names_this_machine() -> None:
    data = tu.build_template(tab=_tuned_tab(), template_id="s05-closed")
    search = next(s for s in data["steps"] if s["step_id"] == "search")
    assert "binary_path" not in search["params"]


def test_workflow_bindings_are_kept_and_listed_as_data_slots() -> None:
    data = tu.build_template(tab=_tuned_tab(), template_id="s05-closed")
    search = next(s for s in data["steps"] if s["step_id"] == "search")
    assert search["inputs"] == {"spectra": {"from": "workflow.raw"}}
    inputs = {(s["step_id"], s.get("role")): s.get("source")
              for s in data["metadata"]["slots"] if s["kind"] == "input"}
    assert inputs == {("db", "database"): "workflow.fasta",
                      ("search", "spectra"): "workflow.raw"}


def test_step_sourced_bindings_are_not_slots() -> None:
    data = tu.build_template(tab=_tuned_tab(), template_id="s05-closed")
    validate = next(s for s in data["steps"] if s["step_id"] == "validate")
    assert validate["inputs"] == {"psms": {"from": "search"}}
    assert all(s.get("step_id") != "validate" or s["kind"] != "input"
               for s in data["metadata"]["slots"])


def test_parametrise_false_keeps_the_tab_verbatim() -> None:
    data = tu.build_template(tab=_tuned_tab(), template_id="s05-closed",
                             parametrise=False)
    search = next(s for s in data["steps"] if s["step_id"] == "search")
    assert search["params"]["database_path"] == "/share/jubao/data/erwinia_td.fasta"
    # The data slots are a property of the graph, not of the parametrisation:
    # the workflow-level bindings are still what the next dataset fills.
    kinds = {s["kind"] for s in data["metadata"]["slots"]}
    assert kinds == {"input"}


def test_raw_types_come_from_the_datasets_the_run_used() -> None:
    data = tu.build_template(tab=_tuned_tab(), template_id="s05-closed")
    assert data["metadata"]["raw_types"] == [".mzML"]


def test_topology_survives_unchanged() -> None:
    data = tu.build_template(tab=_tuned_tab(), template_id="s05-closed")
    assert [s["step_id"] for s in data["steps"]] == ["db", "search", "validate", "report"]
    assert data["edges"] == [
        {"from": "db", "to": "search"},
        {"from": "search", "to": "validate"},
        {"from": "validate", "to": "report"},
    ]


# ── the run behind the template ──────────────────────────────────────────────


def test_metadata_records_the_thread_the_tab_and_the_facts() -> None:
    summaries = tu.summarise_nodes(_nodes())
    data = tu.build_template(tab=_tuned_tab(), template_id="s05-closed",
                             thread_id="t-7", saved_by="review",
                             node_summaries=summaries)
    prov = data["metadata"]["provenance"]
    assert prov["thread_id"] == "t-7"
    assert prov["tab_id"] == "tab_5faa3191"
    assert prov["saved_by"] == "review"
    facts = prov["run"]["facts"]
    assert facts["validate"]["psm"]["target_at_q"] == 2_401
    assert facts["report"]["identifications"]["proteins"] == 612


def test_fact_file_names_never_reach_the_template() -> None:
    summaries = tu.summarise_nodes(_nodes())
    data = tu.build_template(tab=_tuned_tab(), template_id="s05-closed",
                             node_summaries=summaries)
    dumped = yaml.safe_dump(data)
    assert "/share/out" not in dumped
    assert "file" not in data["metadata"]["provenance"]["run"]["facts"]["validate"]["psm"]


def test_run_outcome_accepts_a_green_run_with_facts() -> None:
    ok, reason = tu.run_outcome(_tuned_tab(), tu.summarise_nodes(_nodes()))
    assert ok is True, reason


def test_run_outcome_refuses_when_a_step_never_ran() -> None:
    nodes = [n for n in _nodes() if n["metadata"]["workflow_step_id"] != "report"]
    ok, reason = tu.run_outcome(_tuned_tab(), tu.summarise_nodes(nodes))
    assert ok is False
    assert "report" in reason


def test_run_outcome_refuses_a_failed_step() -> None:
    nodes = _nodes()
    nodes[1]["status"] = "FAILED"
    ok, reason = tu.run_outcome(_tuned_tab(), tu.summarise_nodes(nodes))
    assert ok is False
    assert "FAILED" in reason


def test_run_outcome_refuses_a_run_without_facts() -> None:
    nodes = _nodes()
    for node in nodes:
        node["metadata"]["execution"] = {"facts": {"facts_status": "ok"}}
    ok, reason = tu.run_outcome(_tuned_tab(), tu.summarise_nodes(nodes))
    assert ok is False
    assert "事实" in reason


# ── validation (persistence lives in runtime/presets/store.py) ───────────────


def test_a_built_template_round_trips_through_the_loader() -> None:
    from topdown_agent.templates.loader import validate

    data = tu.build_template(tab=_tuned_tab(), template_id="s05-closed",
                             label="S05 闭式检索", thread_id="t-7",
                             node_summaries=tu.summarise_nodes(_nodes()))
    template = validate(data, origin="user")
    assert template.origin == "user" and template.label == "S05 闭式检索"
    assert [s.step_id for s in template.steps] == ["db", "search", "validate", "report"]
    assert data["metadata"]["provenance"]["thread_id"] == "t-7"


def test_the_preflight_still_rejects_a_graph_that_cannot_run() -> None:
    from topdown_agent.templates.loader import validate
    from topdown_agent.templates.semantic_preflight import preflight_template

    tab = _tuned_tab()
    # philosopher-report grouping runs into experiments needs per-run PSMs.
    next(s for s in tab["steps"] if s["step_id"] == "validate")["params"]["combine"] = True
    next(s for s in tab["steps"] if s["step_id"] == "report")["params"] = {"experiments": ["*"]}
    template = validate(tu.build_template(tab=tab, template_id="s05-bad"), origin="user")
    with pytest.raises(TemplateValidationError):
        preflight_template(template).raise_for_errors()


@pytest.mark.parametrize("bad", ["../escape", "/etc/passwd", "Has Spaces", "", "a" * 80])
def test_an_id_that_could_escape_the_directory_is_refused(bad: str) -> None:
    with pytest.raises(tu.UserTemplateError):
        tu.check_id(bad)


def test_the_templates_user_directory_api_is_gone() -> None:
    for name in ("USER_DIR", "user_dir", "save", "read", "list_all", "delete",
                 "provenance_of", "find_by_thread", "validate"):
        assert not hasattr(tu, name), name


def test_resolve_root_honours_the_environment(tmp_path: Path,
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TOPDOWN_TEMPLATES_DIR", str(tmp_path))
    assert tu.resolve_root() == tmp_path
    monkeypatch.delenv("TOPDOWN_TEMPLATES_DIR")
    assert tu.resolve_root().name == "templates"


def test_summarise_nodes_prefers_the_completed_attempt() -> None:
    nodes: list[dict[str, Any]] = [
        {"node_id": "n-old", "tool": "msfragger-closed", "status": "FAILED",
         "metadata": {"workflow_step_id": "search"}},
        {"node_id": "n-new", "tool": "msfragger-closed", "status": "COMPLETED",
         "metadata": {"workflow_step_id": "search",
                      "execution": {"facts": {"xml_tag": {"count": 7}}}}},
    ]
    summary = tu.summarise_nodes(nodes)["search"]
    assert summary["node_id"] == "n-new"
    assert summary["facts"] == {"xml_tag": {"count": 7}}
