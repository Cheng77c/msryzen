"""R1-AGENT4：没有任何 FDR 过滤计数的搜库运行，结束报告要指向库头部事实（wrongfasta #1）。

Z 依据：159 条未过滤命中、库头部是细菌条目、样品文件叫 human_lfq，回复只说「不等同 1% FDR」，
没提库可能选错；没有鉴定率可疑，result-analysis 卡也没被加载。
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.helpers.state import make_job_store
from topdown_agent.agent import run_wake
from topdown_agent.agent.tools._shared import library_check_hint

_DB = {"header_examples": ["CDS undefined product 3370209:3370415 forward MW:7735"], "has_decoys": True}


def _node(tmp_path: Path, name: str, facts: dict) -> SimpleNamespace:
    d = tmp_path / name
    (d / ".run").mkdir(parents=True)
    (d / ".run" / "facts.json").write_text(json.dumps(facts))
    return SimpleNamespace(node_id=name, tool=name, status="COMPLETED", output_dir=str(d),
                           error_message=None, error_code=None, log_tail="", output_files=(),
                           parent_node_ids=[])


_RAW = {"database": _DB, "psm": {"count": 159, "scope": "all_hits"}, "facts_status": "ok"}
_CUT = {"psm": {"count": 17, "scope": "fdr_filtered", "fdr": 0.01}, "facts_status": "ok"}


@pytest.mark.asyncio
async def test_unfiltered_search_points_at_header_examples(tmp_path: Path) -> None:
    hint = await library_check_hint([_node(tmp_path, "search", _RAW)])
    assert "header_examples" in hint and "species" in hint


# What the fact layer really writes for each kind of cut (specs.TOOL_FACTS / facts.py): every
# one must keep the hint silent when it rides in any step of the run.
_CUTS = {
    "psm": {"psm": {"count": 17, "scope": "fdr_filtered", "fdr": 0.01}},
    "psm_fdr (percolator)": {"psm": {"count": 90, "scope": "all_hits"},
                             "psm_fdr": {"target_at_q": 17, "q_threshold": 0.01,
                                         "scope": "fdr_filtered", "method": "percolator"}},
    "proteoforms (toppic, evalue)": {"proteoforms": {"count": 23, "scope": "evalue_cutoff",
                                                     "evalue": 0.01}},
    "proteoforms (toppic, fdr)": {"proteoforms": {"count": 23, "scope": "fdr_filtered",
                                                  "fdr": 0.01}},
    "identifications": {"identifications": {"count": 53, "scope": "evalue_cutoff", "evalue": 0.01}},
    "peptides/proteins (philosopher report)": {
        "peptides": {"count": 12, "scope": "fdr_filtered", "fdr": 0.01},
        "proteins": {"count": 9, "scope": "fdr_filtered", "fdr": 0.01}},
    "dia q-value counts": {"precursors": {"count": 324, "files": {}}},
    "q-value count without scope": {"psm_fdr": {"target_at_q": 5, "q_threshold": 0.01}},
}


@pytest.mark.asyncio
@pytest.mark.parametrize("name", list(_CUTS))
async def test_silent_when_any_step_of_the_run_carries_a_cut(tmp_path: Path, name: str) -> None:
    cut = {**_CUTS[name], "facts_status": "ok"}
    assert await library_check_hint([_node(tmp_path, "search", _RAW), _node(tmp_path, "cut", cut)]) == ""
    # ... and alone (a single-step tool such as TopPIC or DIA-NN carries its own library facts)
    assert await library_check_hint([_node(tmp_path, "one", {**cut, "database": _DB})]) == ""


# Steps that sit beside an unfiltered search and say nothing about a cut (cx review round 2):
# none of them may silence the hint.
_BESIDE = {
    "msconvert spectra": {"spectra": {"count": 2600, "files": {}}},
    "decoy-database fasta": {"fasta": {"records": 9228, "target": 4614, "decoy": 4614,
                                       "decoy_tag": "rev_"}, "database": _DB},
    "msbooster psm (pin rows, no scope)": {"psm": {"count": 159, "files": {}}},
    "features": {"features": {"count": 10}},
    "ionquant ions": {"ions": {"count": 156}},
    "unknown fact kind": {"something_new": {"count": 1}},
}


@pytest.mark.asyncio
@pytest.mark.parametrize("name", list(_BESIDE))
async def test_a_step_that_says_nothing_about_a_cut_does_not_silence_the_hint(
        tmp_path: Path, name: str) -> None:
    nodes = [_node(tmp_path, "search", _RAW), _node(tmp_path, "beside", {**_BESIDE[name], "facts_status": "ok"})]
    assert "header_examples" in await library_check_hint(nodes)


@pytest.mark.asyncio
async def test_the_wrongfasta_run_shape_triggers_it(tmp_path: Path) -> None:
    """Z wrongfasta #1: philosopher-database then msfragger-closed, nothing cut."""
    steps = [{"fasta": {"records": 9228, "decoy": 4614}, "database": _DB, "facts_status": "ok"},
             {**_RAW, "input_spectra": {"count": 2600}}]
    nodes = [_node(tmp_path, "target_decoy_db", steps[0]), _node(tmp_path, "closed_search", steps[1])]
    assert "header_examples" in await library_check_hint(nodes)


@pytest.mark.asyncio
async def test_a_run_that_only_builds_a_database_has_nothing_to_doubt(tmp_path: Path) -> None:
    """r0-single-database (Z census): decoy-database alone carries database + fasta facts."""
    facts = {"fasta": {"records": 9228, "decoy": 4614}, "database": _DB, "facts_status": "ok"}
    assert await library_check_hint([_node(tmp_path, "db", facts)]) == ""


@pytest.mark.asyncio
async def test_silent_without_database_facts(tmp_path: Path) -> None:
    assert await library_check_hint([_node(tmp_path, "c", {"psm": {"count": 3, "scope": "all_hits"}})]) == ""
    assert await library_check_hint([SimpleNamespace(node_id="x", status="COMPLETED", output_dir=None)]) == ""


@pytest.mark.asyncio
async def test_the_notice_envelope_carries_it(tmp_path: Path) -> None:
    class _Store:
        async def list_nodes_by_job_group(self, _):
            return [_node(tmp_path, "search", _RAW)]
    env = await run_wake._envelope_from_store(lambda: _Store(), {"job_id": "g", "submitted": "S"})
    assert "header_examples" in env["message"]



@pytest.mark.asyncio
async def test_the_synchronous_run_result_carries_it_and_goes_quiet_with_a_cut(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """run_workflow(wait=True) is the entrance wrongfasta #1 used: no notice follows it."""
    import asyncio

    from tests.agent import test_run_workflow as trw

    store = await make_job_store(tmp_path)
    adapter = trw.AgentAdapter(
        trw.JobManager(service=trw._FakeService(), workspace_root=tmp_path, store=store,
                       lineage_store=trw.LineageStore()), trw._FakeService(), tmp_path)
    try:
        tab_id = await trw._tab(adapter)

        async def _fake(**kwargs):
            done = asyncio.get_running_loop().create_future()
            done.set_result(SimpleNamespace(steps=[], failed_at=None))
            return ({"job_group_id": "grp-1", "node_id": "nd-1", "root_id": "rt-1"}, done)

        monkeypatch.setattr(adapter, "submit_dag_oneshot", _fake)
        for facts, expect in ((_RAW, True), ({**_RAW, **_CUTS["psm_fdr (percolator)"]}, False)):
            node = _node(tmp_path / ("a" if expect else "b"), "search", facts)

            async def _nodes(_job, _node=node):
                return [_node]
            monkeypatch.setattr(store, "list_nodes_by_job_group", _nodes)
            env = await trw._run(adapter, action="start", tab_id=tab_id, scope="all", wait=True)
            assert env["status"] == "COMPLETED", env
            assert ("header_examples" in env["message"]) is expect, env["message"]
    finally:
        await store.close()
