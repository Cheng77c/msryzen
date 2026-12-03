"""P4-B1 fix round 1 (after review FABLE-1): each test is the shape of a review finding."""
from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import aiosqlite
import pytest
import pytest_asyncio

from tests.runtime._p4b1_world import (
    PANEL, PEPXML, THREAD, World, make_world, report_rows, tab, toppic_tables,
)
from tests.runtime.test_dag_runner import _Edge, _Step, _Template
from topdown_agent.runtime import compare
from topdown_agent.runtime.dag_runner import submit_workflow
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.store import JobStore
from topdown_agent.service import service as service_mod
from topdown_agent.service.models import ToolBinaryConfig, ToolServiceConfig
from topdown_agent.service.service import ToolService
from tests.helpers.state import make_job_store, seed_thread


@pytest_asyncio.fixture
async def store(tmp_path: Path):
    s = await make_job_store(tmp_path)
    yield s
    await s.close()


def codes(doc: dict) -> list[str]:
    return [w["code"] for w in doc["warnings"]]


# ── 1. three members, one lacks a step ──────────────────────────────────────

async def test_three_members_one_lacks_a_step(store, tmp_path):
    w = await make_world(store, tmp_path)
    doc = await store.get_graph_doc(THREAD)
    await w.save_tabs([*doc["tabs"], tab("tab_y", [("td", "toppic")])])
    (tmp_path / "y").mkdir()
    await w.add_node("y-td", "gY", "td", "toppic", toppic_tables(tmp_path / "y", 0.01),
                     {"spectrum_cutoff_value": 0.01, "proteoform_cutoff_value": 0.01})
    await w.add_run("run-y", "tab_y", "gY", plan={"samples": {"manifest_id": "m1", "version": 3, "excluded": []}})
    out = await compare.compare(store, THREAD, tab_ids=["tab_a", "tab_b", "tab_y"], write=True)
    for s in out["steps"]:                                  # design 3.2: one cell per member
        assert [p["tab_id"] for p in s["per_member"]] == ["tab_a", "tab_b", "tab_y"], s["align_key"]
    rep = next(s for s in out["steps"] if s["align_key"] == "report")
    assert next(p for p in rep["per_member"] if p["tab_id"] == "tab_y")["status"] == "STEP_MISSING"
    for m in out["metrics"]:
        assert sorted(m["per_member"]) == ["tab_a", "tab_b", "tab_y"]
    assert out["files"] is not None, codes(out)
    assert Path(out["files"]["md"]).read_text(encoding="utf-8")
    compare.render_md(out)                                  # no KeyError


async def test_a_failed_write_leaves_no_orphan_json(store, tmp_path, monkeypatch):
    w = await make_world(store, tmp_path)
    monkeypatch.setattr(compare, "render_md", lambda doc: (_ for _ in ()).throw(ValueError("boom")))
    out = await compare.compare(store, THREAD, tab_ids=["tab_a", "tab_b"], write=True)
    assert out["files"] is None and "COMPARE_FILE_NOT_WRITTEN" in codes(out)
    assert not list((w.group_dirs["gA"] / ".run").rglob("compare.json"))


# ── 2. two runs pinned different nodes of one step ──────────────────────────

async def _set_time(store, table: str, key: str, value: str, ts: str) -> None:
    async with aiosqlite.connect(store.db_path) as db:
        await db.execute(f"UPDATE {table} SET submitted_at = ? WHERE {key} = ?", (ts, value))
        await db.commit()


async def _pinning_world(store, tmp_path, *, node_times: tuple[str, str]):
    w = await make_world(store, tmp_path)
    await w.add_node("a-search-2", "gA2", "search", "msfragger-closed", [PEPXML], {"precursor_tolerance_ppm": 25})
    doc = await store.get_graph_doc(THREAD)
    await w.save_tabs([*doc["tabs"], tab("tab_p", [("search", "msfragger-closed")])])
    await w.add_run("run-p1", "tab_p", "gP1", plan={"reused": {"search": {"node_id": "a-search", "source": "pinned"}}})
    await w.add_run("run-p2", "tab_p", "gP2", plan={"reused": {"search": {"node_id": "a-search-2", "source": "pinned"}}})
    for nid, ts in zip(("a-search", "a-search-2"), node_times):
        await _set_time(store, "nodes", "node_id", nid, ts)
    for rid, ts in (("run-p1", "2026-10-03T00:00:00Z"), ("run-p2", "2026-10-04T00:00:00Z")):
        await _set_time(store, "runs", "run_id", rid, ts)
    return w


@pytest.mark.parametrize("node_times", [("2026-10-01T00:00:00Z", "2026-10-02T00:00:00Z"),
                                        ("2026-10-02T00:00:00Z", "2026-10-01T00:00:00Z")])
async def test_the_newest_run_decides_which_pin_counts(store, tmp_path, node_times):
    await _pinning_world(store, tmp_path, node_times=node_times)
    out = await compare.compare(store, THREAD, tab_ids=["tab_a", "tab_p"], write=False)
    s = next(x for x in out["steps"] if x["align_key"] == "search")
    p = next(m for m in s["per_member"] if m["tab_id"] == "tab_p")
    assert p["origin_node_id"] == "a-search-2" and p["via"] == "pinned"     # run-p2 is the newest run


# ── 3. what makes numbers the same kind ─────────────────────────────────────

def _set(key: str, value):
    return lambda facts: facts["psm"].__setitem__(key, value)


@pytest.mark.parametrize("key,value,reason", [
    ("decoy_status", "present", "DECOY_STATUS_DIFFERS"),
    ("decoy_tag_source", "declared", "DECOY_TAG_SOURCE_DIFFERS"),
    ("basis", "another way of counting rows", "BASIS_DIFFERS"),
])
async def test_a_different_decoy_state_or_basis_is_not_given_a_difference(store, tmp_path, key, value, reason):
    # the same tool, the same cut; only one fact key differs between the two runs
    w = await make_world(store, tmp_path, patch={"a-report": _set(key, "none_found" if key != "basis" else "rows"),
                                                 "b-report": _set(key, value)})
    out = await compare.compare(store, THREAD, tab_ids=["tab_a", "tab_b"], write=False)
    m = next(x for x in out["metrics"] if x["metric"] == "psm@fdr" and x["step"] == "report")
    assert m["comparable"] is False and reason in m["reasons"] and m["delta_vs_baseline"] is None
    assert all(c["value"] is not None for c in m["per_member"].values())      # the numbers still stand side by side


# ── 4. a step run per sample ────────────────────────────────────────────────

async def _sharded_world(store, tmp_path, *, with_batch: bool):
    from topdown_agent.runtime import facts_batch
    w = World(store, tmp_path)
    await seed_thread(store, THREAD)
    await store.ensure_lineage_root("root", "/data/a.mzML", thread_id=THREAD)
    await w.save_tabs([tab("tab_a", [("td", "toppic")]), tab("tab_b", [("td", "toppic")], variant_of="tab_a")])
    for t, cuts in (("a", (0.01, 0.01)), ("b", (0.005, 0.005))):
        for i, cut in enumerate(cuts, 1):
            d = tmp_path / f"{t}{i}"
            d.mkdir()
            await w.add_node(f"{t}-td-s{i}", f"g{t.upper()}", f"td[s{i}]", "toppic", toppic_tables(d, cut),
                             {"spectrum_cutoff_value": 0.01, "proteoform_cutoff_value": cut})
        await w.add_run(f"run-{t}", f"tab_{t}", f"g{t.upper()}",
                        plan={"samples": {"manifest_id": "m1", "version": 3, "excluded": []}})
        if with_batch:
            assert await facts_batch.write_facts_batch(store, f"g{t.upper()}", w.group_dirs[f"g{t.upper()}"])
    return w


async def test_a_sharded_step_is_compared_by_its_batch_total(store, tmp_path):
    w = await _sharded_world(store, tmp_path, with_batch=True)
    out = await compare.compare(store, THREAD, tab_ids=["tab_a", "tab_b"], write=False)
    assert [s["align_key"] for s in out["steps"]] == ["td"]                  # no step[shard] rows, no bare NOT_RUN
    assert {p["status"] for p in out["steps"][0]["per_member"]} == {"COMPLETED"}
    bad = {"PARAMS_UNKNOWN", "OVERLAP_NO_METRIC", "STEP_UNMATCHED", "OVERLAP_UNREADABLE"} & set(codes(out))
    assert not bad, codes(out)
    m = next(x for x in out["metrics"] if x["metric"] == "psm@evalue" and x["step"] == "td")

    def prsm_rows(node: str) -> int:        # counted by awk on the products, shard by shard
        import subprocess
        f = next(p for p in w.nodes[node].output_files if p.endswith("_toppic_prsm.tsv"))
        return int(subprocess.run(
            ["awk", "-F\t", "/^Data file name/{f=1;next} f&&NF{n++} END{print n+0}", f],
            capture_output=True, text=True, check=True).stdout)
    expect = {t: prsm_rows(f"{t}-td-s1") + prsm_rows(f"{t}-td-s2") for t in "ab"}
    assert m["per_member"]["tab_a"]["value"] == expect["a"] and m["per_member"]["tab_b"]["value"] == expect["b"]
    assert m["comparable"] and m["delta_vs_baseline"] == {"tab_b": expect["b"] - expect["a"]}


async def test_a_sharded_step_without_a_batch_file_says_so(store, tmp_path):
    await _sharded_world(store, tmp_path, with_batch=False)
    out = await compare.compare(store, THREAD, tab_ids=["tab_a", "tab_b"], write=False)
    assert "SHARDED_NO_BATCH" in codes(out)
    assert not {"PARAMS_UNKNOWN", "OVERLAP_NO_METRIC", "OVERLAP_UNREADABLE", "STEP_UNMATCHED"} & set(codes(out))
    assert not any(p["status"] == "NOT_RUN" for s in out["steps"] for p in s["per_member"])
    assert out["metrics"] == []                                              # no per-shard number passes as the step's


# ── 5. the write against a deleting conversation ────────────────────────────

async def test_write_files_refuses_a_conversation_being_deleted_and_builds_nothing_above_the_group(store, tmp_path):
    from topdown_agent.runtime import deletion_gate
    w = await make_world(store, tmp_path)
    doc, group = await compare.build_compare(store, THREAD, tab_ids=["tab_a", "tab_b"])
    gone = tmp_path / "jobs" / "deleted-run" / "gX"           # a group directory that is no longer there
    with pytest.raises(OSError):
        compare.write_files(doc, gone)
    assert not gone.exists() and not gone.parent.exists()
    deletion_gate.clear()
    deletion_gate.mark(THREAD)
    try:
        with pytest.raises(deletion_gate.SessionDeletingError):
            compare.write_files(doc, group)
        assert not (group / ".run" / "compare").exists()
        out = await compare.compare(store, THREAD, tab_ids=["tab_a", "tab_b"], write=True)
        assert out["files"] is None and "COMPARE_FILE_NOT_WRITTEN" in codes(out)
        assert await compare.write_for_variant(store, THREAD, "tab_b") is None
        assert not (group / ".run" / "compare").exists()
    finally:
        deletion_gate.clear()


# ── 7. an input bound from upstream is not a setting (the real runner) ──────

DB_STUB = 'import sys, pathlib\npathlib.Path(sys.argv[1], "x-decoys-db.fas").write_text(">sp|P1|X\\nMKV\\n")\n'
SEARCH_STUB = ('import sys, pathlib\nfor p in sys.argv[2:]:\n    pass\n'
               'pathlib.Path(sys.argv[1], "s.pepXML").write_text("<x/>")\n')


def _stub(real, script: str):
    def build(params, inputs, output_root):
        real.build_command(params, inputs, output_root)             # the real builder runs first
        return [sys.executable, "-c", script, str(output_root)] + [str(getattr(i, "path", i)) for i in inputs]
    return dataclasses.replace(real, build_command=build, hooks={**real.hooks, "validate_inputs": lambda *a: None})


async def _two_tabs_each_run_their_own_upstream(tmp_path: Path, store: JobStore, monkeypatch):
    monkeypatch.setitem(service_mod.TOOL_SPECS, "philosopher-database",
                        _stub(service_mod.TOOL_SPECS["philosopher-database"], DB_STUB))
    monkeypatch.setitem(service_mod.TOOL_SPECS, "msfragger-closed",
                        _stub(service_mod.TOOL_SPECS["msfragger-closed"], SEARCH_STUB))
    svc = ToolService(ToolServiceConfig(binaries={
        t: ToolBinaryConfig(binary=sys.executable, launcher="", version=None)
        for t in ("philosopher-database", "msfragger-closed")}))
    raw = tmp_path / "data" / "run1.mzML"
    raw.parent.mkdir()
    raw.write_text("<mzML/>")
    fasta = tmp_path / "data" / "db.fasta"
    fasta.write_text(">sp|P1|X\nMKV\n")
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store, lineage_store=LineageStore())
    steps = [("db", "philosopher-database"), ("search", "msfragger-closed")]
    w = World(store, tmp_path)
    await seed_thread(store, THREAD)
    await store.ensure_lineage_root("root", str(raw), thread_id=THREAD)
    await w.save_tabs([tab("tab_a", steps), tab("tab_b", steps, variant_of="tab_a")])
    for t, ppm in (("a", None), ("b", 25.0)):
        template = _Template(id=f"p4b1-{t}", steps=[_Step("db", "philosopher-database"),
                                                    _Step("search", "msfragger-closed")],
                             edges=[_Edge("db", "search")])
        out = tmp_path / f"out-{t}"
        out.mkdir()
        ref = await submit_workflow(
            jm, template=template, raw_files=[str(raw)], fasta_path=str(fasta), output_root=out,
            thread_id=THREAD, job_group_id=f"g{t}", tab_id=f"tab_{t}",
            overrides={"search": {"precursor_tolerance_ppm": ppm}} if ppm else None)
        assert all(s.status == "COMPLETED" for s in ref.steps), [(s.step_id, s.status, s.error) for s in ref.steps]
        await w.add_run(f"run-{t}", f"tab_{t}", f"g{t}")
    return w


async def test_g4_2_params_diff_holds_only_the_key_that_was_changed(store, tmp_path, monkeypatch):
    await _two_tabs_each_run_their_own_upstream(tmp_path, store, monkeypatch)
    out = await compare.compare(store, THREAD, tab_ids=["tab_a", "tab_b"], write=False)
    s = next(x for x in out["steps"] if x["align_key"] == "search")
    assert [d["param"] for d in s["params_diff"]] == ["precursor_tolerance_ppm"], s["params_diff"]
    assert [i["param"] for i in s["input_diff"]] == ["database_path"]       # the two upstream products, apart


# ── 8. TopPIC overlap on real E-value-cut tables ────────────────────────────

REAL = Path(__file__).resolve().parents[1] / "data" / "p4b1"


def _awk_rows(path: Path) -> int:
    import subprocess
    return int(subprocess.run(
        ["awk", "-F\t", "/^Data file name/{f=1;next} f&&NF{n++} END{print n+0}", str(path)],
        capture_output=True, text=True, check=True).stdout)


def _write_real_pair(src: Path, dest_dir: Path, stem: str) -> tuple[Path, Path]:
    lines = src.read_text(encoding="utf-8").splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith("Data file name\t"))
    mass_col = lines[start].split("\t").index("Proteoform mass")
    single_rows = [ln for ln in lines[start + 1:] if ln.strip() and ln.split("\t")[mass_col].strip()]
    dest_dir.mkdir(parents=True, exist_ok=True)
    multi = dest_dir / f"{stem}_toppic_proteoform.tsv"
    single = dest_dir / f"{stem}_toppic_proteoform_single.tsv"
    multi.write_text("\n".join(lines) + "\n", encoding="utf-8")
    single.write_text("\n".join([*lines[:start + 1], *single_rows]) + "\n", encoding="utf-8")
    return multi, single


async def test_toppic_overlap_on_real_evalue_tables_adds_up(store, tmp_path):
    # two real TopPIC outputs of one sample ("Proteoform-level cutoff type: EVALUE"): _single
    # omits multi-protein continuation rows and supplies both proteoform@cutoff and overlap
    w = World(store, tmp_path)
    await seed_thread(store, THREAD)
    await store.ensure_lineage_root("root", "/data/a.mzML", thread_id=THREAD)
    singles: dict[str, Path] = {}
    for t in "ab":
        multi, single = _write_real_pair(REAL / f"real_evalue_{t}_toppic_proteoform.tsv",
                                         tmp_path / f"real-{t}", f"real_evalue_{t}")
        singles[t] = single
        await w.add_node(f"n-{t}", f"g{t}", "td", "toppic", [multi, single],
                         {"proteoform_cutoff_value": 0.01})
    ra, rb = (_awk_rows(singles[t]) for t in "ab")
    assert (ra, rb) == (89, 72)                       # unique proteoform rows, by awk
    out = await compare.compare(store, THREAD, node_ids=["n-a", "n-b"], write=False)
    m = next(x for x in out["metrics"] if x["metric"] == "proteoform@cutoff")
    assert [m["per_member"][k]["value"] for k in ("n-a", "n-b")] == [ra, rb]
    assert "OVERLAP_MISMATCH" not in codes(out), codes(out)
    ov = next(o for o in out["overlap"] if o["role"] == "proteoform_tsv")
    p = ov["pairs"][0]
    assert ov["complete"] is True and (p["a_total"], p["b_total"]) == (ra, rb)
    assert p["both"] + p["only_a"] == ra and p["both"] + p["only_b"] == rb and 0 < p["both"] <= min(ra, rb)


# ── 9. drift (3.3) and the digest check (3.4) ───────────────────────────────

async def test_a_variant_with_another_identity_names_why(store, tmp_path):
    await make_world(store, tmp_path)
    out = await compare.compare(store, THREAD, tab_ids=["tab_a", "tab_b"], write=False)
    s = next(x for x in out["steps"] if x["align_key"] == "report")
    d = [x for x in s["drift"] if x["param"] == "peptide_fdr"]
    assert d and d[0]["code"] == "params_changed" and d[0]["member"] == "tab_b", s["drift"]
    same = next(x for x in out["steps"] if x["align_key"] == "search")       # shared upstream: nothing drifted
    assert same["drift"] == []


async def _manifest_for(store, w, node_id: str, extra: Path) -> None:
    from topdown_agent.runtime import identity, run_records
    n = w.nodes[node_id]
    rel = run_records.write_manifest(n.output_dir, "r1", identity.build_manifest(
        "r1", sys.executable, [], [{"path": str(extra)}]))
    execution = dict(n.metadata["execution"], manifest=rel)
    await store.merge_node_metadata({node_id: {"execution": execution}})


async def test_write_checks_the_run_manifest_digests_and_a_read_does_not(store, tmp_path):
    w = await make_world(store, tmp_path)
    extra = Path(w.nodes["b-report"].output_dir) / "notes.txt"          # a product no fact reads
    extra.write_text("as the run closed\n")
    await _manifest_for(store, w, "b-report", extra)
    extra.write_text("rewritten later, and longer\n")
    read = await compare.compare(store, THREAD, tab_ids=["tab_a", "tab_b"], write=False)
    assert "FACTS_STALE" not in codes(read)                           # stat of the fact's own files: unchanged
    wrote = await compare.compare(store, THREAD, tab_ids=["tab_a", "tab_b"], write=True)
    assert "FACTS_STALE" in codes(wrote)
    m = next(x for x in wrote["metrics"] if x["metric"] == "psm@fdr" and x["step"] == "report")
    assert m["comparable"] is False and "FACTS_STALE" in m["reasons"]
