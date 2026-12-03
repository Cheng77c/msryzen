"""P4-B1 fix round 3 (review FABLE-3): the live view of a per-sample step, newest run wins."""
from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path

import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store, seed_thread
from tests.runtime._p4b1_world import THREAD, World, tab, toppic_tables
from topdown_agent.runtime import compare, facts_batch, run_records

PA = {"spectrum_cutoff_value": 0.01, "proteoform_cutoff_value": 0.01}
PP = {"spectrum_cutoff_value": 0.01, "proteoform_cutoff_value": 0.005}
SAMPLES = {"manifest_id": "m1", "version": 3, "excluded": []}


@pytest_asyncio.fixture
async def store(tmp_path: Path):
    s = await make_job_store(tmp_path)
    yield s
    await s.close()


def codes(doc: dict) -> list[str]:
    return [w["code"] for w in doc["warnings"]]


def pf_rows(w: World, *nodes: str) -> int:        # counted by awk on the products
    n = 0
    for node in nodes:
        f = next(x for x in w.nodes[node].output_files if x.endswith("_toppic_proteoform_single.tsv"))
        n += int(subprocess.run(["awk", "-F\t", "/^Data file name/{f=1;next} f&&NF{n++} END{print n+0}", f],
                                capture_output=True, text=True, check=True).stdout)
    return n


async def _own(w: World, tmp_path: Path, prefix: str, group: str, params: dict, cut: float) -> None:
    for s in ("s1", "s2"):
        d = tmp_path / f"{prefix}-{s}"
        d.mkdir()
        await w.add_node(f"{prefix}-td-{s}", group, f"td[{s}]", "toppic", toppic_tables(d, cut), params)


async def _reuse_run(w: World, run_id: str, group: str, shard_ids: dict[str, str]) -> None:
    gp = w.group_dir(group)
    await w.add_run(run_id, "tab_p", group, plan={"samples": SAMPLES, "reused": {"td": {
        "node_id": shard_ids["s1"], "source": "latest",
        "shards": {s: {"node_id": nid} for s, nid in shard_ids.items()}}}})
    run_records.write_json_atomic(run_records.run_dir(gp) / "run.json", {"steps": [
        {"step_id": f"td[{s}]", "tool": "toppic", "status": "REUSED", "node_id": nid} for s, nid in shard_ids.items()]})
    assert await facts_batch.write_facts_batch(w.store, group, gp)


async def _base(store, tmp_path) -> World:
    w = World(store, tmp_path)
    await seed_thread(store, THREAD)
    await store.ensure_lineage_root("root", "/data/a.mzML", thread_id=THREAD)
    await w.save_tabs([tab("tab_a", [("td", "toppic")]), tab("tab_p", [("td", "toppic")], variant_of="tab_a")])
    await _own(w, tmp_path, "a", "gA", PA, 0.01)
    await w.add_run("run-a", "tab_a", "gA", plan={"samples": SAMPLES})
    assert await facts_batch.write_facts_batch(store, "gA", w.group_dirs["gA"])
    return w


A_SHARDS = {"s1": "a-td-s1", "s2": "a-td-s2"}


async def test_an_older_reuse_does_not_override_a_newer_own_run(store, tmp_path):
    w = await _base(store, tmp_path)
    await _reuse_run(w, "run-p1", "gP1", A_SHARDS)
    await asyncio.sleep(1.1)                               # submitted_at has one-second resolution
    await _own(w, tmp_path, "p", "gP2", PP, 0.005)
    await w.add_run("run-p2", "tab_p", "gP2", plan={"samples": SAMPLES})
    assert await facts_batch.write_facts_batch(store, "gP2", w.group_dirs["gP2"])
    out = await compare.compare(store, THREAD, tab_ids=["tab_a", "tab_p"], write=False)
    m = next(x for x in out["metrics"] if x["metric"] == "proteoform@cutoff")
    assert m["per_member"]["tab_p"]["value"] == pf_rows(w, "p-td-s1", "p-td-s2")       # its own, newer run
    assert m["comparable"] is False and "CUT_DIFFERS" in m["reasons"] and m["delta_vs_baseline"] is None
    s = next(x for x in out["steps"] if x["align_key"] == "td")
    assert [d["param"] for d in s["params_diff"]] == ["proteoform_cutoff_value"]


async def test_a_newer_reuse_still_overrides_an_older_own_run(store, tmp_path):
    w = await _base(store, tmp_path)
    await _own(w, tmp_path, "p", "gP1", PP, 0.005)
    await w.add_run("run-p1", "tab_p", "gP1", plan={"samples": SAMPLES})
    assert await facts_batch.write_facts_batch(store, "gP1", w.group_dirs["gP1"])
    await asyncio.sleep(1.1)
    await _reuse_run(w, "run-p2", "gP2", A_SHARDS)
    out = await compare.compare(store, THREAD, tab_ids=["tab_a", "tab_p"], write=False)
    m = next(x for x in out["metrics"] if x["metric"] == "proteoform@cutoff")
    both = pf_rows(w, "a-td-s1", "a-td-s2")
    assert [c["value"] for c in m["per_member"].values()] == [both, both] and m["comparable"]


async def test_a_sharded_cell_and_a_plain_cell_of_one_basis_are_compared(store, tmp_path):
    w = World(store, tmp_path)
    await seed_thread(store, THREAD)
    await store.ensure_lineage_root("root", "/data/a.mzML", thread_id=THREAD)
    await w.save_tabs([tab("tab_a", [("td", "toppic")]), tab("tab_b", [("td", "toppic")], variant_of="tab_a")])
    d = tmp_path / "a-s1"
    d.mkdir()
    await w.add_node("a-td-s1", "gA", "td[s1]", "toppic", toppic_tables(d, 0.01), PA)
    await w.add_run("run-a", "tab_a", "gA", plan={"samples": SAMPLES})
    assert await facts_batch.write_facts_batch(store, "gA", w.group_dirs["gA"])
    d = tmp_path / "b"
    d.mkdir()
    await w.add_node("b-td", "gB", "td", "toppic", toppic_tables(d, 0.01), PA)
    await w.add_run("run-b", "tab_b", "gB")
    out = await compare.compare(store, THREAD, tab_ids=["tab_a", "tab_b"], write=False)
    assert not any("SAMPLES_DIFFER" in (m.get("reasons") or []) for m in out["metrics"])
    m = next(x for x in out["metrics"] if x["metric"] == "proteoform@cutoff")
    assert m["comparable"] and m["delta_vs_baseline"] == {"tab_b": 0}


async def test_a_reused_sharded_step_whose_sources_are_gone_says_origin_missing(store, tmp_path):
    w = await _base(store, tmp_path)
    await _reuse_run(w, "run-p", "gP", {"s1": "ghost-s1", "s2": "ghost-s2"})
    out = await compare.compare(store, THREAD, tab_ids=["tab_a", "tab_p"], write=False)
    s = next(x for x in out["steps"] if x["align_key"] == "td")
    assert next(p for p in s["per_member"] if p["tab_id"] == "tab_p")["status"] == "ORIGIN_MISSING"
    m = next(x for x in out["metrics"] if x["metric"] == "proteoform@cutoff")
    assert m["per_member"]["tab_p"]["reason"] == "ORIGIN_MISSING" and m["comparable"] is False
    # the dataset is still judged, from the run's own facts_batch.json
    assert next(x for x in out["members"] if x["tab_id"] == "tab_p")["dataset"]["excluded"] == []
    assert out["dataset_check"]["same"] is True and "DATASET_UNKNOWN" not in codes(out)
