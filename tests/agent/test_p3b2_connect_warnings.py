"""P3-B2: connecting two steps warns about a type mismatch and a multi-to-single edge.

Warnings only (DEC-093 P12): the edge is added either way. The one function
`connect_warnings` serves the `connect` op, `/dag/preflight` and `plan_run`.
"""
from __future__ import annotations

import json
from typing import Any

import pytest

from tests.agent.test_edit_workflow import _edit, _tab, adapter  # noqa: F401
from topdown_agent.runtime.dag_plan import (
    CONNECT_MULTI_TO_SINGLE, CONNECT_TYPE_MISMATCH, connect_warnings, edge_warnings)
from topdown_agent.service.specs import TOOL_SPECS


def _s(sid: str, tool: str, **kw: Any) -> dict:
    return {"step_id": sid, "tool": tool, **kw}


def _codes(src: dict, dst: dict) -> list[str]:
    return [w["code"] for w in connect_warnings(src, dst, TOOL_SPECS)]


def test_a_search_result_cannot_feed_a_deconvoluter() -> None:
    ws = connect_warnings(_s("search", "msfragger-closed"), _s("fd", "topfd"), TOOL_SPECS)
    assert [w["code"] for w in ws] == [CONNECT_TYPE_MISMATCH]
    assert "search" in ws[0]["message"] and "fd" in ws[0]["message"]


def test_a_matching_pair_is_silent() -> None:
    assert _codes(_s("c", "msconvert"), _s("fd", "topfd")) == []
    assert _codes(_s("fd", "topfd"), _s("tp", "toppic")) == []


def test_three_pseudo_spectra_into_a_single_file_tool_warn() -> None:
    ws = connect_warnings(_s("umpire", "diaumpire"), _s("cc", "crystalc"), TOOL_SPECS)
    assert [w["code"] for w in ws] == [CONNECT_MULTI_TO_SINGLE]
    assert "umpire" in ws[0]["message"] and "crystalc" in ws[0]["message"]
    assert "map_over" in ws[0]["message"]


@pytest.mark.parametrize("dst", [
    _s("cc", "crystalc", map_over="umpire"),   # mapped over: one run per file
    _s("s", "msfragger-closed"),                # the slot takes many files
    _s("fd", "topfd"),                          # the runner fans it out itself
])
def test_the_multi_to_single_warning_stays_quiet_when_nothing_is_lost(dst: dict) -> None:
    assert CONNECT_MULTI_TO_SINGLE not in _codes(_s("umpire", "diaumpire"), dst)


def test_a_search_engines_per_run_pins_into_percolator_warn() -> None:
    """The N35 shape: MSFragger writes one `*.pin` per run, Percolator takes one."""
    ws = connect_warnings(_s("search", "msfragger-closed"), _s("perc", "percolator"), TOOL_SPECS)
    assert [w["code"] for w in ws] == [CONNECT_MULTI_TO_SINGLE]
    assert "set_map_over" in ws[0]["message"]
    assert _codes(_s("search", "msfragger-closed"), _s("perc", "percolator", map_over="search")) == []


def test_the_warning_names_the_step_that_splits_the_files_upstream() -> None:
    steps = [_s("umpire", "diaumpire"), _s("search", "msfragger-closed"), _s("perc", "percolator")]
    ws = edge_warnings(steps, [{"from": "umpire", "to": "search"}, {"from": "search", "to": "perc"}],
                       TOOL_SPECS)
    assert [w["field"] for w in ws] == ["edges.search>perc"]
    assert "umpire" in ws[0]["message"]


def test_numbered_tables_of_one_tool_are_not_n_files() -> None:
    """flashdeconv writes `*_spec1..4.tsv`, four different tables: the false alarm of the first cut."""
    assert CONNECT_MULTI_TO_SINGLE not in _codes(_s("fd", "flashdeconv"), _s("perc", "percolator"))
    assert CONNECT_MULTI_TO_SINGLE not in _codes(_s("rep", "philosopher-report"), _s("ptm", "ptmshepherd"))


def test_a_glob_star_alone_is_not_evidence_of_many_files() -> None:
    """`*-decoys-*.fas` and `*/psm.tsv` carry a `*` and name one file: 115 false alarms on
    the shipped templates before the rule asked for `?`/`[` or numbered siblings."""
    assert _codes(_s("db", "philosopher-database"), _s("r", "philosopher-report")) == []


def test_unknown_or_undeclared_tools_stay_silent() -> None:
    assert _codes(_s("a", "no-such-tool"), _s("b", "topfd")) == []
    assert edge_warnings([_s("a", "msconvert")], [{"from": "a", "to": "gone"}], TOOL_SPECS) == []


def test_no_shipped_template_edge_warns() -> None:
    from pathlib import Path
    from topdown_agent.templates.loader import load_all
    idx, _ = load_all(Path(__file__).resolve().parents[2] / "templates")
    assert len(idx) > 50
    bad = [(tid, w["code"], w["field"]) for tid, t in idx.items()
           for w in edge_warnings(t.steps, t.edges, TOOL_SPECS)]
    assert bad == []


async def test_connect_adds_the_edge_and_hands_the_agent_the_warning(adapter) -> None:  # noqa: F811
    env = await _edit(adapter, [
        {"op": "add_step", "step_id": "search", "tool": "msfragger-closed"},
        {"op": "add_step", "step_id": "fd", "tool": "topfd"},
        {"op": "connect", "from": "search", "to": "fd"},
    ])
    assert env["ok"] is True, env
    entry = env["data"]["applied"][-1]
    assert [w["code"] for w in entry["warnings"]] == [CONNECT_TYPE_MISMATCH]
    tab = await _tab(adapter, env["data"]["tab_id"])
    assert tab["edges"] == [{"from": "search", "to": "fd"}]            # not refused
    # Since P3 (typed edges, D8-3) the plan preview refuses the incompatible edge outright,
    # naming both steps and both type sets, instead of only warning about it.
    pre = env["data"]["preflight"]
    assert pre["valid"] is False, json.dumps(pre)[:400]
    errs = [e for e in pre["errors"] if e["code"] == "INVALID_DAG"]
    assert errs and "search(msfragger-closed) → fd(topfd)" in errs[0]["message"], json.dumps(pre)[:400]
    assert "incompatible artifact types" in errs[0]["message"]


async def test_a_clean_connect_carries_no_warnings_key(adapter) -> None:  # noqa: F811
    env = await _edit(adapter, [
        {"op": "add_step", "step_id": "convert", "tool": "msconvert"},
        {"op": "add_step", "step_id": "fd", "tool": "topfd"},
        {"op": "connect", "from": "convert", "to": "fd"},
    ])
    assert "warnings" not in env["data"]["applied"][-1]
    assert not [w for w in env["data"]["preflight"]["warnings"] if w["code"].startswith("CONNECT_")]


async def test_the_http_preflight_path_reports_the_same_warning(adapter) -> None:  # noqa: F811
    report = await adapter.preview_dag_execution(
        [_s("umpire", "diaumpire"), _s("cc", "crystalc")], [{"from": "umpire", "to": "cc"}],
        thread_id="", submitting=False)
    assert CONNECT_MULTI_TO_SINGLE in [w["code"] for w in report["warnings"]]


def test_a_source_step_mapped_over_multiplies_its_own_products() -> None:
    """msbooster[map_over] writes one product per shard; percolator takes one."""
    src = _s("boost", "msbooster", map_over="search")
    assert CONNECT_MULTI_TO_SINGLE in _codes(src, _s("perc", "percolator"))
    assert CONNECT_MULTI_TO_SINGLE not in _codes(_s("boost", "msbooster"), _s("perc", "percolator"))


def test_a_fanned_out_source_tool_multiplies_its_products() -> None:
    assert CONNECT_MULTI_TO_SINGLE in _codes(_s("dt", "diatracer"), _s("p2p", "percolator-to-pepxml"))


async def test_a_dangling_edge_does_not_fail_the_whole_batch(adapter) -> None:  # noqa: F811
    from tests.agent.test_edit_workflow import TID
    env = await _edit(adapter, [
        {"op": "add_step", "step_id": "convert", "tool": "msconvert"},
        {"op": "add_step", "step_id": "fd", "tool": "topfd"},
    ])
    tab_id = env["data"]["tab_id"]
    doc = await adapter._jm._store.get_graph_doc(TID)
    tab = next(t for t in doc["tabs"] if t["tab_id"] == tab_id)
    tab["edges"].append({"from": "ghost", "to": "convert"})     # PUT /graph-docs does not check edges
    await adapter._jm._store.save_graph_doc(TID, doc)
    env = await _edit(adapter, [{"op": "connect", "from": "convert", "to": "fd"}], tab_id=tab_id)
    assert env["ok"] is True, env
    assert {"from": "convert", "to": "fd"} in (await _tab(adapter, tab_id))["edges"]
