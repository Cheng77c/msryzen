"""P4-B1: comparing tabs. Real extractors, real tool output rows, expected numbers counted
with awk / comm on the files (never read from the code under test)."""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest
import pytest_asyncio

from tests.runtime._p4b1_world import (
    PANEL, PEPXML, THREAD, make_world, report_rows, tab, toppic_tables,
)
from topdown_agent.runtime import compare
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.service import ToolService
from tests.helpers.state import make_job_store


@pytest_asyncio.fixture
async def store(tmp_path: Path):
    s = await make_job_store(tmp_path)
    yield s
    await s.close()


# ── independent truth: the files, counted by tools that are not ours ─────────

def sh(cmd: str) -> str:
    return subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, check=True).stdout


def awk_rows(path: str) -> int:
    return int(sh(f"awk 'NR>1 && NF' '{path}' | wc -l"))


def awk_toppic_rows(path: str) -> int:
    return int(sh("awk -F'\\t' '/^Data file name/{f=1;next} f&&NF{n++} END{print n+0}' '" + path + "'"))


def psm_keys(path: str) -> str:
    return ("awk -F'\\t' 'NR==1{for(i=1;i<=NF;i++){if($i==\"Spectrum\")s=i;if($i==\"Peptide\")p=i}} "
            f"NR>1&&NF{{print $s\"|\"$p}}' '{path}' | sort -u")


def comm_counts(left_cmd: str, right_cmd: str) -> tuple[int, int, int]:
    both = int(sh(f"comm -12 <({left_cmd}) <({right_cmd}) | wc -l"))
    only_l = int(sh(f"comm -23 <({left_cmd}) <({right_cmd}) | wc -l"))
    only_r = int(sh(f"comm -13 <({left_cmd}) <({right_cmd}) | wc -l"))
    return both, only_l, only_r


def toppic_keys(path: str) -> str:
    return ("awk -F'\\t' '/^Data file name/{f=1;for(i=1;i<=NF;i++){if($i==\"Protein accession\")a=i;"
            "if($i==\"Proteoform mass\")m=i;if($i==\"Proteoform-level Q-value\")q=i}next} "
            f"f&&NF&&$q+0<=0.01{{print $a\"|\"$m}}' '{path}' | sort -u")


def node_file(w, node_id: str, name: str) -> str:
    return next(f for f in w.nodes[node_id].output_files if Path(f).name == name)


def metric(doc: dict, name: str, step: str) -> dict:
    return next(m for m in doc["metrics"] if m["metric"] == name and m["step"] == step)


def step_of(doc: dict, key: str) -> dict:
    return next(s for s in doc["steps"] if s["align_key"] == key)


def warning_codes(doc: dict) -> list[str]:
    return [w["code"] for w in doc["warnings"]]


# ── G4-2: two tabs, one of them reuses the upstream ──────────────────────────

async def test_g4_2_two_tabs_one_reuses_the_upstream(store, tmp_path):
    w = await make_world(store, tmp_path, batches=True)
    doc = await compare.compare(store, THREAD, tab_ids=["tab_a", "tab_b"])

    # metrics: what the files hold
    assert doc["baseline"] == "tab_a"                       # B is a variant of A
    n_search = int(sh(f"grep -o '<spectrum_query' '{node_file(w, 'a-search', 'pxd000001.pepXML')}' | wc -l"))
    s = metric(doc, "psm@all_hits", "search")
    assert [s["per_member"][k]["value"] for k in ("tab_a", "tab_b")] == [n_search, n_search]
    assert s["comparable"] and s["delta_vs_baseline"] == {"tab_b": 0}     # the reused upstream has a number
    na, nb = (awk_rows(node_file(w, n, "psm.tsv")) for n in ("a-report", "b-report"))
    r = metric(doc, "psm@fdr", "report")
    assert (r["per_member"]["tab_a"]["value"], r["per_member"]["tab_b"]["value"]) == (na, nb)
    assert r["comparable"] and r["delta_vs_baseline"] == {"tab_b": nb - na}
    ta, tb = (awk_toppic_rows(node_file(w, n, "s_toppic_prsm.tsv")) for n in ("a-td", "b-td"))
    assert metric(doc, "psm@evalue", "td")["delta_vs_baseline"] == {"tab_b": tb - ta}
    pa, pb = (awk_toppic_rows(node_file(w, n, "s_toppic_proteoform_single.tsv")) for n in ("a-td", "b-td"))
    pf = metric(doc, "proteoform@cutoff", "td")
    assert (pf["per_member"]["tab_a"]["value"], pf["per_member"]["tab_b"]["value"]) == (pa, pb)
    assert pf["comparable"] is False and pf["reasons"] == ["CUT_DIFFERS"] and pf["delta_vs_baseline"] is None

    # parameters: only the key that was changed, labelled by who changed it; threads are ignored
    assert step_of(doc, "report")["params_diff"] == [
        {"param": "peptide_fdr", "baseline": 0.01, "other": 0.05, "kind": "changed",
         "by": {"baseline": "template", "other": "agent"}, "member": "tab_b", "source": "params_effective"}]
    td = step_of(doc, "td")
    assert [d["param"] for d in td["params_diff"]] == ["proteoform_cutoff_value"]
    assert td["ignored_params"] == [{"param": "thread_number", "why": "RESOURCE_PARAM", "member": "tab_b"}]

    # the shared upstream: the very same node, nothing differs
    se = step_of(doc, "search")
    b = next(m for m in se["per_member"] if m["tab_id"] == "tab_b")
    assert b["same_node_as_baseline"] and b["same_identity_as_baseline"] and b["via"] == "pinned"
    assert b["node_id"] == b["origin_node_id"] == "a-search"
    assert se["params_diff"] == []

    # overlap: comm on the two tables
    ov = {o["role"]: o for o in doc["overlap"]}
    both, only_a, only_b = comm_counts(psm_keys(node_file(w, "a-report", "psm.tsv")),
                                       psm_keys(node_file(w, "b-report", "psm.tsv")))
    p = ov["psm_tsv"]["pairs"][0]
    assert (p["both"], p["only_a"], p["only_b"], p["a_total"], p["b_total"]) == (both, only_a, only_b, na, nb)
    assert p["both"] + p["only_a"] == p["a_total"] and p["both"] + p["only_b"] == p["b_total"]
    assert min(both, only_a, only_b) > 0                                  # a real overlap, not a subset
    both, only_a, only_b = comm_counts(toppic_keys(node_file(w, "a-td", "s_toppic_proteoform_single.tsv")),
                                       toppic_keys(node_file(w, "b-td", "s_toppic_proteoform_single.tsv")))
    p = ov["proteoform_tsv"]["pairs"][0]
    assert (p["both"], p["only_a"], p["only_b"]) == (both, only_a, only_b)   # B is a subset of A: exact == tolerance
    assert ov["psm_tsv"]["complete"] and ov["proteoform_tsv"]["complete"]
    assert doc["warnings"] == [] and doc["dataset_check"]["same"] is True


async def test_an_alias_node_reads_its_origins_metrics(store, tmp_path):
    w = await make_world(store, tmp_path, pinned=False)
    jm = JobManager(service=ToolService(ToolServiceConfig(binaries={})), workspace_root=tmp_path,
                    store=store, lineage_store=LineageStore())
    await jm.record_reused(w.nodes["a-search"], tool="msfragger-closed", input_specs=[], params={},
                           parent_node_id=None, thread_id=THREAD, job_group_id="gB",
                           metadata={"workflow_step_id": "search"})
    doc = await compare.compare(store, THREAD, tab_ids=["tab_a", "tab_b"])
    b = next(m for m in step_of(doc, "search")["per_member"] if m["tab_id"] == "tab_b")
    assert b["via"] == "alias" and b["origin_node_id"] == "a-search" and b["node_id"] != "a-search"
    assert b["same_node_as_baseline"] is True
    s = metric(doc, "psm@all_hits", "search")
    assert s["per_member"]["tab_b"]["value"] == s["per_member"]["tab_a"]["value"] > 0


# ── comparability: no difference unless the definitions agree ────────────────

async def _extra_tab(store, w, tab_id: str, *, steps, nodes) -> None:
    """Add a tab to the world with its own run; ``nodes`` are (id, label, tool, files, params, kw)."""
    doc = await store.get_graph_doc(THREAD)
    await w.save_tabs([*doc["tabs"], tab(tab_id, steps)])
    group = f"g_{tab_id}"
    for nid, label, tool, files, params, kw in nodes:
        await w.add_node(nid, group, label, tool, files, params, **kw)
    await w.add_run(f"run-{tab_id}", tab_id, group, plan={"samples": {"manifest_id": "m1", "version": 3, "excluded": []}})


async def test_a_different_scope_is_not_given_a_difference(store, tmp_path):
    w = await make_world(store, tmp_path)
    (tmp_path / "c").mkdir()
    # same TopPIC step, but its table says it was cut by FDR on a target+decoy search
    await _extra_tab(store, w, "tab_c", steps=[("td", "toppic")], nodes=[
        ("c-td", "td", "toppic", toppic_tables(tmp_path / "c", 0.01, fdr=True),
         {"spectrum_cutoff_value": 0.01, "proteoform_cutoff_value": 0.01}, {})])
    doc = await compare.compare(store, THREAD, tab_ids=["tab_a", "tab_c"])
    m = metric(doc, "psm@evalue", "td")
    assert m["per_member"]["tab_a"]["scope"] == "evalue_cutoff"
    assert m["per_member"]["tab_c"]["scope"] == "fdr_filtered"
    assert m["comparable"] is False and "SCOPE_DIFFERS" in m["reasons"]
    assert m["delta_vs_baseline"] is None
    assert m["per_member"]["tab_a"]["value"] == m["per_member"]["tab_c"]["value"] == 14   # numbers still shown


async def test_a_different_cut_is_not_given_a_difference(store, tmp_path):
    w = await make_world(store, tmp_path)
    (tmp_path / "d").mkdir()
    await _extra_tab(store, w, "tab_d", steps=[("report", "philosopher-report")], nodes=[
        ("d-report", "report", "philosopher-report", [report_rows(tmp_path / "d" / "psm.tsv", 0.05)],
         {"psm_fdr": 0.05, "peptide_fdr": 0.05}, {})])
    doc = await compare.compare(store, THREAD, tab_ids=["tab_a", "tab_d"])
    m = metric(doc, "psm@fdr", "report")
    assert m["per_member"]["tab_a"]["cut"] == {"fdr": 0.01} and m["per_member"]["tab_d"]["cut"] == {"fdr": 0.05}
    assert m["comparable"] is False and m["reasons"] == ["CUT_DIFFERS"] and m["delta_vs_baseline"] is None
    assert m["per_member"]["tab_d"]["value"] == awk_rows(node_file(w, "d-report", "psm.tsv"))


async def test_a_fact_not_read_in_full_is_not_given_a_difference(store, tmp_path):
    def partial(facts):
        facts["psm"]["coverage"].update(complete=False, why="row_cap")
    w = await make_world(store, tmp_path, patch={"b-report": partial})
    assert w
    doc = await compare.compare(store, THREAD, tab_ids=["tab_a", "tab_b"])
    m = metric(doc, "psm@fdr", "report")
    assert m["comparable"] is False and "COVERAGE_PARTIAL" in m["reasons"] and m["delta_vs_baseline"] is None
    assert "FACT_COVERAGE_PARTIAL" in warning_codes(doc)


async def test_a_product_changed_after_its_fact_was_read_is_stale(store, tmp_path):
    w = await make_world(store, tmp_path)
    with open(node_file(w, "b-report", "psm.tsv"), "a", encoding="utf-8") as fh:
        fh.write("late\trow\n")
    doc = await compare.compare(store, THREAD, tab_ids=["tab_a", "tab_b"])
    b = next(m for m in step_of(doc, "report")["per_member"] if m["tab_id"] == "tab_b")
    assert b["facts_stale"] is True and b["stale_reasons"] == ["psm:changed:psm.tsv"]
    m = metric(doc, "psm@fdr", "report")
    assert m["comparable"] is False and "FACTS_STALE" in m["reasons"] and m["delta_vs_baseline"] is None
    assert "FACTS_STALE" in warning_codes(doc)


async def test_an_unknown_identity_is_not_the_same(store, tmp_path):
    w = await make_world(store, tmp_path, with_identity=False)
    assert w
    doc = await compare.compare(store, THREAD, tab_ids=["tab_a", "tab_b"])
    r = step_of(doc, "report")["per_member"]
    b = next(m for m in r if m["tab_id"] == "tab_b")
    assert b["identity_key"] is None and b["same_identity_as_baseline"] is False
    assert b["same_node_as_baseline"] is False


async def test_unknown_params_are_unknown_not_same(store, tmp_path):
    w = await make_world(store, tmp_path)
    n = w.nodes["b-report"]
    meta = {**n.metadata, "execution": {"facts": n.metadata["execution"]["facts"]}}   # no params_effective
    meta.pop("param_record", None)
    await _set_metadata(store, "b-report", meta)
    doc = await compare.compare(store, THREAD, tab_ids=["tab_a", "tab_b"])
    assert step_of(doc, "report")["params_diff"] is None
    assert "PARAMS_UNKNOWN" in warning_codes(doc)


async def _set_metadata(store, node_id: str, meta: dict) -> None:
    import aiosqlite
    async with aiosqlite.connect(store.db_path) as db:
        meta = {k: v for k, v in meta.items() if k != "identity"}
        await db.execute("UPDATE nodes SET metadata_json = ? WHERE node_id = ?", (json.dumps(meta), node_id))
        await db.commit()


# ── overlap: counts that do not add up give no counts ────────────────────────

async def test_an_overlap_that_does_not_add_up_gives_no_counts(store, tmp_path):
    def inflate(facts):
        facts["psm"]["count"] += 1                      # the fact says one row more than the table has
    w = await make_world(store, tmp_path, patch={"b-report": inflate})
    assert w
    doc = await compare.compare(store, THREAD, tab_ids=["tab_a", "tab_b"])
    o = next(x for x in doc["overlap"] if x["role"] == "psm_tsv")
    p = o["pairs"][0]
    assert o["complete"] is False and "OVERLAP_MISMATCH" in warning_codes(doc)
    assert (p["both"], p["only_a"], p["only_b"]) == (None, None, None)
    # the other overlap is untouched
    assert next(x for x in doc["overlap"] if x["role"] == "proteoform_tsv")["complete"] is True


async def test_a_table_over_the_row_cap_is_not_counted(store, tmp_path):
    w = await make_world(store, tmp_path)
    big = tmp_path / "big"
    big.mkdir()
    lines = report_rows(tmp_path / "tmp_psm.tsv", 0.01).read_text().splitlines()
    head, rows = lines[0], lines[1:]
    with open(big / "psm.tsv", "w", encoding="utf-8") as fh:
        fh.write(head + "\n")
        for i in range(compare.OVERLAP_ROW_CAP + 1):
            fh.write(rows[i % len(rows)].replace(rows[i % len(rows)].split("\t")[0], f"spec.{i}", 1) + "\n")
    await _extra_tab(store, w, "tab_e", steps=[("report", "philosopher-report")], nodes=[
        ("e-report", "report", "philosopher-report", [big / "psm.tsv"], {"psm_fdr": 0.01, "peptide_fdr": 0.01}, {})])
    doc = await compare.compare(store, THREAD, tab_ids=["tab_a", "tab_e"])
    o = next(x for x in doc["overlap"] if x["role"] == "psm_tsv")
    assert o["complete"] is False and "OVERLAP_TOO_LARGE" in warning_codes(doc)
    p = o["pairs"][0]
    assert (p["both"], p["only_a"], p["only_b"]) == (None, None, None) and p["cap"] == 500_000
    assert metric(doc, "psm@fdr", "report")["per_member"]["tab_e"]["value"] == 500_001   # the metric is still read


async def test_one_bad_product_is_a_warning_not_a_failure(store, tmp_path):
    w = await make_world(store, tmp_path)
    Path(node_file(w, "a-report", "psm.tsv")).write_bytes(b"\xff\xfe\x00garbage\x00" * 50)
    doc = await compare.compare(store, THREAD, tab_ids=["tab_a", "tab_b"])
    assert "OVERLAP_UNREADABLE" in warning_codes(doc)
    assert next(x for x in doc["overlap"] if x["role"] == "psm_tsv")["complete"] is False
    assert metric(doc, "psm@all_hits", "search")["comparable"] is True        # the rest is intact


# ── the files ────────────────────────────────────────────────────────────────

def _numbers(text: str) -> set[float]:
    return {float(x) for x in re.findall(r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?", text, flags=re.I)}


def _leaves(v, out: set[float]) -> None:
    if isinstance(v, bool) or v is None:
        return
    if isinstance(v, (int, float)):
        out.add(float(v))
    elif isinstance(v, str):
        out |= _numbers(v)
    elif isinstance(v, dict):
        for x in v.values():
            _leaves(x, out)
    elif isinstance(v, list):
        for x in v:
            _leaves(x, out)


async def test_the_files_are_the_answer_and_say_nothing_more(store, tmp_path):
    w = await make_world(store, tmp_path)
    doc = await compare.compare(store, THREAD, tab_ids=["tab_a", "tab_b"], write=True)
    files = doc["files"]
    base = w.group_dirs["gA"] / ".run" / "compare" / doc["compare_id"]
    assert Path(files["json"]) == base / "compare.json" and Path(files["md"]) == base / "compare.md"
    on_disk = json.loads(Path(files["json"]).read_text(encoding="utf-8"))
    assert on_disk == {k: v for k, v in doc.items() if k != "files"}
    md = Path(files["md"]).read_text(encoding="utf-8")
    assert len(md.splitlines()) <= 120
    known: set[float] = set()
    _leaves(on_disk, known)
    shown = _numbers(md.replace(doc["compare_id"], ""))
    assert shown <= known, sorted(shown - known)
    # same input, same directory, overwritten in place
    again = await compare.compare(store, THREAD, tab_ids=["tab_a", "tab_b"], write=True)
    assert again["files"] == files and sorted(p.name for p in base.iterdir()) == ["compare.json", "compare.md"]


async def test_write_false_writes_nothing(store, tmp_path):
    w = await make_world(store, tmp_path)
    doc = await compare.compare(store, THREAD, tab_ids=["tab_a", "tab_b"], write=False)
    assert doc["files"] is None and not (w.group_dirs["gA"] / ".run").exists()


async def test_a_link_out_of_the_group_directory_is_not_followed(store, tmp_path):
    w = await make_world(store, tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (w.group_dirs["gA"] / ".run").symlink_to(outside, target_is_directory=True)
    doc = await compare.compare(store, THREAD, tab_ids=["tab_a", "tab_b"], write=True)
    assert doc["files"] is None and "COMPARE_FILE_NOT_WRITTEN" in warning_codes(doc)
    assert list(outside.iterdir()) == []


async def test_a_variant_run_ending_writes_its_comparison(store, tmp_path):
    w = await make_world(store, tmp_path)
    doc = await compare.write_for_variant(store, THREAD, "tab_b")
    assert doc is not None and Path(doc["files"]["json"]).is_file() and doc["baseline"] == "tab_a"
    assert await compare.write_for_variant(store, THREAD, "tab_a") is None       # not a variant
    assert w


async def test_no_comparison_while_the_baseline_has_no_finished_run(store, tmp_path):
    w = await make_world(store, tmp_path, final_a=None)
    assert await compare.write_for_variant(store, THREAD, "tab_b") is None
    assert not (w.group_dirs["gA"] / ".run").exists()


# ── requests ─────────────────────────────────────────────────────────────────

async def test_requests_that_cannot_be_answered(store, tmp_path):
    w = await make_world(store, tmp_path)
    doc = await store.get_graph_doc(THREAD)
    closed = {**doc["tabs"][0], "tab_id": "tab_x", "closed_at": "2026-10-06T00:00:00Z"}
    await w.save_tabs([*doc["tabs"], closed])

    async def code(**kw) -> tuple[int, str]:
        with pytest.raises(compare.CompareError) as e:
            await compare.compare(store, THREAD, **kw)
        return e.value.status, e.value.code

    assert await code(tab_ids=["tab_a"]) == (400, "BAD_MEMBERS")
    assert await code(tab_ids=["tab_a", "tab_a"]) == (400, "BAD_MEMBERS")
    assert await code(tab_ids=[f"t{i}" for i in range(7)]) == (400, "BAD_MEMBERS")
    assert await code(tab_ids=["tab_a", "tab_b"], node_ids=["a-report", "b-report"]) == (400, "BAD_MEMBERS")
    assert await code(tab_ids=["tab_a", "nope"]) == (404, "TAB_NOT_FOUND")
    assert await code(tab_ids=["tab_a", "tab_x"]) == (404, "TAB_CLOSED")
    assert await code(tab_ids=["tab_a", "tab_b"], baseline="tab_z") == (400, "BAD_BASELINE")
    assert await code(tab_ids=["tab_a", "tab_b"], runs=["gA"]) == (400, "BAD_RUNS")
    assert await code(tab_ids=["tab_a", "tab_b"], runs=["gB", "gA"]) == (400, "RUN_NOT_OF_TAB")
    assert await code(node_ids=["a-report", "a-td"]) == (400, "BAD_MEMBERS")          # not one tool


async def test_explicit_runs_and_nodes_give_the_same_numbers(store, tmp_path):
    w = await make_world(store, tmp_path)
    live = await compare.compare(store, THREAD, tab_ids=["tab_a", "tab_b"], write=False)
    pinned = await compare.compare(store, THREAD, tab_ids=["tab_a", "tab_b"], runs=["gA", ""], write=False)
    assert pinned["metrics"] == live["metrics"] and pinned["overlap"] == live["overlap"]
    nodes = await compare.compare(store, THREAD, node_ids=["a-report", "b-report"], write=False)
    m = metric(nodes, "psm@fdr", "philosopher-report")
    assert m["per_member"]["a-report"]["value"] == awk_rows(node_file(w, "a-report", "psm.tsv"))
    assert nodes["overlap"][0]["pairs"][0]["both"] == live["overlap"][0]["pairs"][0]["both"]


async def test_steps_without_a_counterpart_are_reported_not_guessed(store, tmp_path):
    w = await make_world(store, tmp_path)
    doc = await store.get_graph_doc(THREAD)
    await w.save_tabs([*doc["tabs"], tab("tab_y", [("only_here", "msfragger-closed"), ("td", "toppic")]),
                       tab("tab_z", [("s1", "msfragger-closed"), ("s2", "msfragger-closed")])])
    out = await compare.compare(store, THREAD, tab_ids=["tab_a", "tab_y"], write=False)
    msgs = [x["message"] for x in out["warnings"] if x["code"] == "STEP_UNMATCHED"]
    assert any("report" in m for m in msgs)                       # nothing in tab_y stands for it
    # tool pairing: the one msfragger-closed step each side has left is a pair
    search = step_of(out, "search")
    assert [m["step_id"] for m in search["per_member"]] == ["search", "only_here"]
    # two candidates on one side: not a guess, both reported
    out = await compare.compare(store, THREAD, tab_ids=["tab_a", "tab_z"], write=False)
    msgs = " ".join(x["message"] for x in out["warnings"] if x["code"] == "STEP_UNMATCHED")
    assert "s1" in msgs and "s2" in msgs and "search" in msgs and out["steps"] == []
