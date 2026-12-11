"""P4-B1 fix round 2 (review FABLE-2): the comparison reads P4-A2's facts_batch.json for totals,
completeness and exclusions, and classifies parameters by each node's own record."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store, seed_thread
from tests.runtime._p4b1_world import THREAD, World, tab, toppic_tables
from tests.runtime.test_dag_runner import _Edge, _Step, _Template
from tests.runtime.test_p4b1_fix1 import DB_STUB, SEARCH_STUB, _stub
from topdown_agent.runtime import compare, facts_batch, run_records
from topdown_agent.runtime.dag_runner import submit_workflow
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.store import JobStore
from topdown_agent.service import service as service_mod
from topdown_agent.service.models import ToolBinaryConfig, ToolServiceConfig
from topdown_agent.service.service import ToolService

P = {"spectrum_cutoff_value": 0.01, "proteoform_cutoff_value": 0.01}


@pytest_asyncio.fixture
async def store(tmp_path: Path):
    s = await make_job_store(tmp_path)
    yield s
    await s.close()


def codes(doc: dict) -> list[str]:
    return [w["code"] for w in doc["warnings"]]


def prsm_rows(path: str) -> int:
    return int(subprocess.run(
        ["awk", "-F\t", "/^Data file name/{f=1;next} f&&NF{n++} END{print n+0}", path],
        capture_output=True, text=True, check=True).stdout)


async def _node(w: World, tmp_path: Path, nid: str, group: str, label: str) -> None:
    d = tmp_path / nid
    d.mkdir()
    await w.add_node(nid, group, label, "toppic", toppic_tables(d, 0.01), P)


def _rows(w: World, *nodes: str) -> int:
    return sum(prsm_rows(next(f for f in w.nodes[n].output_files if f.endswith("_toppic_prsm.tsv"))) for n in nodes)


# ── A. a sample left out by a decision is left out of the total, not recounted ──

async def test_a_decided_exclusion_is_not_a_difference_in_the_same_dataset(store, tmp_path):
    w = World(store, tmp_path)
    await seed_thread(store, THREAD)
    await store.ensure_lineage_root("root", "/data/a.mzML", thread_id=THREAD)
    steps = [("td", "toppic"), ("rp", "toppic")]
    await w.save_tabs([tab("tab_a", steps), tab("tab_b", steps, variant_of="tab_a")])
    plan = {"samples": {"manifest_id": "m1", "version": 3, "excluded": []}}
    for lab in ("td[s1]", "td[s2]", "rp[s1]"):               # rp[s2] never ran: the decision left s2 out
        await _node(w, tmp_path, f"a-{lab}", "gA", lab)
    await w.add_run("run-a", "tab_a", "gA", plan=plan)
    run_records.write_json_atomic(run_records.run_dir(w.group_dirs["gA"]) / "run.json", {
        "passes": [{"excluded": ["s2"]}],
        "steps": [{"step_id": "rp[s2]", "tool": "toppic", "status": "SKIPPED", "excluded": True}]})
    assert await facts_batch.write_facts_batch(store, "gA", w.group_dirs["gA"])
    for lab in ("td[s1]", "td[s2]", "rp[s1]", "rp[s2]"):
        await _node(w, tmp_path, f"b-{lab}", "gB", lab)
    await w.add_run("run-b", "tab_b", "gB", plan=plan)
    assert await facts_batch.write_facts_batch(store, "gB", w.group_dirs["gB"])

    out = await compare.compare(store, THREAD, tab_ids=["tab_a", "tab_b"], write=False)
    # the datasets differ by what the decision left out: P4-A2's dataset.excluded says so
    assert out["dataset_check"]["same"] is False and "DATASET_DIFFERS" in codes(out)
    for step in ("rp", "td"):
        m = next(x for x in out["metrics"] if x["metric"] == "psm@evalue" and x["step"] == step)
        assert m["comparable"] is False and "SAMPLES_DIFFER" in m["reasons"], (step, m.get("reasons"))
        assert m["delta_vs_baseline"] is None
    # td: s2 is out of tab_a's total (P4-A2 says complete); compare does not call it partial
    td = next(x for x in out["metrics"] if x["metric"] == "psm@evalue" and x["step"] == "td")
    assert td["per_member"]["tab_a"]["coverage"]["complete"] is True and "COVERAGE_PARTIAL" not in td["reasons"]
    assert td["per_member"]["tab_a"]["value"] == _rows(w, "a-td[s1]")
    assert td["per_member"]["tab_b"]["value"] == _rows(w, "b-td[s1]", "b-td[s2]")


# ── B. a per-sample step a run reused is read through the batch, not as its first shard ──

async def test_a_reused_sharded_step_is_the_whole_batch_in_both_views(store, tmp_path):
    w = World(store, tmp_path)
    await seed_thread(store, THREAD)
    await store.ensure_lineage_root("root", "/data/a.mzML", thread_id=THREAD)
    await w.save_tabs([tab("tab_a", [("td", "toppic")]), tab("tab_p", [("td", "toppic")], variant_of="tab_a")])
    samples = {"manifest_id": "m1", "version": 3, "excluded": []}
    for s in ("s1", "s2"):
        await _node(w, tmp_path, f"a-td-{s}", "gA", f"td[{s}]")
    await w.add_run("run-a", "tab_a", "gA", plan={"samples": samples})
    assert await facts_batch.write_facts_batch(store, "gA", w.group_dirs["gA"])
    gp = w.group_dir("gP")
    await w.add_run("run-p", "tab_p", "gP", plan={"samples": samples, "reused": {"td": {
        "node_id": "a-td-s1", "source": "latest",       # the first shard's node, as the planner writes it
        "output_files": [f for s in ("s1", "s2") for f in w.nodes[f"a-td-{s}"].output_files],
        "shards": {s: {"node_id": f"a-td-{s}", "output_files": list(w.nodes[f"a-td-{s}"].output_files)}
                   for s in ("s1", "s2")}}}})
    run_records.write_json_atomic(run_records.run_dir(gp) / "run.json", {"steps": [
        {"step_id": f"td[{s}]", "tool": "toppic", "status": "REUSED", "node_id": f"a-td-{s}"} for s in ("s1", "s2")]})
    assert await facts_batch.write_facts_batch(store, "gP", gp)
    both = _rows(w, "a-td-s1", "a-td-s2")
    for runs in (None, ["gA", "gP"]):
        out = await compare.compare(store, THREAD, tab_ids=["tab_a", "tab_p"], runs=runs, write=False)
        m = next(x for x in out["metrics"] if x["metric"] == "psm@evalue")
        assert [m["per_member"][k]["value"] for k in ("tab_a", "tab_p")] == [both, both], runs
        assert m["comparable"] and m["delta_vs_baseline"] == {"tab_p": 0}, (runs, m.get("reasons"))
        assert m["per_member"]["tab_p"]["shards"] == 2
        assert not {"PARAMS_UNKNOWN", "SHARDED_NO_BATCH", "STEP_UNMATCHED"} & set(codes(out)), codes(out)


async def test_a_reused_sharded_step_without_a_batch_file_is_not_compared(store, tmp_path):
    w = World(store, tmp_path)
    await seed_thread(store, THREAD)
    await store.ensure_lineage_root("root", "/data/a.mzML", thread_id=THREAD)
    await w.save_tabs([tab("tab_a", [("td", "toppic")]), tab("tab_p", [("td", "toppic")], variant_of="tab_a")])
    for s in ("s1", "s2"):
        await _node(w, tmp_path, f"a-td-{s}", "gA", f"td[{s}]")
    await w.add_run("run-a", "tab_a", "gA")
    w.group_dir("gP")
    await w.add_run("run-p", "tab_p", "gP", plan={"reused": {"td": {"node_id": "a-td-s1", "source": "latest", "shards": {
        s: {"node_id": f"a-td-{s}"} for s in ("s1", "s2")}}}})
    out = await compare.compare(store, THREAD, tab_ids=["tab_a", "tab_p"], write=False)
    assert "SHARDED_NO_BATCH" in codes(out) and out["metrics"] == []


# ── C. each node's own record decides what is an input and what a setting ──

async def _two_tabs(tmp_path: Path, store: JobStore, monkeypatch, b_overrides: dict | None):
    monkeypatch.setitem(service_mod.TOOL_SPECS, "philosopher-database",
                        _stub(service_mod.TOOL_SPECS["philosopher-database"], DB_STUB))
    monkeypatch.setitem(service_mod.TOOL_SPECS, "msfragger-closed",
                        _stub(service_mod.TOOL_SPECS["msfragger-closed"], SEARCH_STUB))
    svc = ToolService(ToolServiceConfig(binaries={
        t: ToolBinaryConfig(binary=sys.executable, launcher="", version=None)
        for t in ("philosopher-database", "msfragger-closed")}))
    raw = tmp_path / "data" / "run1.mzML"
    raw.parent.mkdir(exist_ok=True)
    raw.write_text("<mzML/>")
    fasta = tmp_path / "data" / "db.fasta"
    fasta.write_text(">sp|P1|X\nMKV\n")
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store, lineage_store=LineageStore())
    steps = [("db", "philosopher-database"), ("search", "msfragger-closed")]
    w = World(store, tmp_path)
    await seed_thread(store, THREAD)
    await store.ensure_lineage_root("root", str(raw), thread_id=THREAD)
    await w.save_tabs([tab("tab_a", steps), tab("tab_b", steps, variant_of="tab_a")])
    for t, ov in (("a", None), ("b", b_overrides)):
        template = _Template(id=f"x-{t}", steps=[_Step("db", "philosopher-database"),
                                                 _Step("search", "msfragger-closed")],
                             edges=[_Edge("db", "search")])
        out = tmp_path / f"out-{t}"
        out.mkdir()
        ref = await submit_workflow(
            jm, template=template, raw_files=[str(raw)], fasta_path=str(fasta), output_root=out,
            thread_id=THREAD, job_group_id=f"g{t}", tab_id=f"tab_{t}", overrides=ov)
        assert all(s.status == "COMPLETED" for s in ref.steps), [(s.step_id, s.status, s.error) for s in ref.steps]
        await w.add_run(f"run-{t}", f"tab_{t}", f"g{t}")


async def test_a_bound_upstream_path_is_an_input_and_not_a_drift(store, tmp_path, monkeypatch):
    await _two_tabs(tmp_path, store, monkeypatch, {"search": {"precursor_tolerance_ppm": 25.0}})
    out = await compare.compare(store, THREAD, tab_ids=["tab_a", "tab_b"], write=False)
    s = next(x for x in out["steps"] if x["align_key"] == "search")
    assert [d["param"] for d in s["params_diff"]] == ["precursor_tolerance_ppm"]
    assert [i["param"] for i in s["input_diff"]] == ["database_path"]
    assert "database_path" not in [d.get("param") for d in s["drift"]], s["drift"]
    md = compare.render_md(out)
    assert "输入差异" in md and "database_path" in md
    assert any(d.get("param") == "precursor_tolerance_ppm" for d in s["drift"]) and "身份漂移" in md


async def test_a_path_the_user_set_by_hand_is_a_parameter_difference(store, tmp_path, monkeypatch):
    hand = tmp_path / "hand" / "hand.fasta"
    hand.parent.mkdir()
    hand.write_text(">sp|P2|Y\nMKVL\n>rev_sp|P2|Y\nLVKM\n")
    await _two_tabs(tmp_path, store, monkeypatch, {"search": {"database_path": str(hand)}})
    out = await compare.compare(store, THREAD, tab_ids=["tab_a", "tab_b"], write=False)
    s = next(x for x in out["steps"] if x["align_key"] == "search")
    d = next((x for x in s["params_diff"] if x["param"] == "database_path"), None)
    assert d is not None and d["other"] == str(hand), (s["params_diff"], s["input_diff"])
    assert s["input_diff"] == []
    assert str(hand) in compare.render_md(out)
