"""P4-A2: alias nodes read their origin's facts; the batch summary counts a sample once."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.agent.tools._shared import _read_group_facts, library_check_hint
from topdown_agent.runtime import run_records
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.models import NodeFact
from topdown_agent.runtime.node_origin import resolve_origin  # exists since C1
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.service import ToolService

TH = "t-test"

_SEARCH_FACTS = {"database": {"header_examples": [">sp|P1|X_BACT"]},
                 "psm": {"count": 3, "scope": "all_hits"}}


@pytest_asyncio.fixture
async def env(tmp_path: Path):
    store = await make_job_store(tmp_path)
    await seed_thread(store, TH)
    jm = JobManager(service=ToolService(ToolServiceConfig(binaries={})), workspace_root=tmp_path,
                    store=store, lineage_store=LineageStore())
    await seed_thread(store, "t")
    await store.ensure_lineage_root("root", "/data/a.mzML", thread_id="t")
    yield SimpleNamespace(store=store, jm=jm, tmp=tmp_path)
    await store.close()


async def _own(env, node_id: str, label: str, facts: dict | None, *, group: str = "g0",
               sample_key: str | None = "?", status: str = "COMPLETED", disk: bool = True,
               in_metadata: bool = True, submitted_at: str | None = None) -> NodeFact:
    out = env.tmp / "out" / group / node_id
    out.mkdir(parents=True, exist_ok=True)
    meta: dict = {"workflow_step_id": label}
    if sample_key == "?":
        sample_key = label.partition("[")[2].rstrip("]") or None
    if sample_key:
        meta["sample_key"] = sample_key
    if facts is not None and in_metadata:
        meta["execution"] = {"facts": facts}
    if facts is not None and disk:
        run_records.write_facts(out, facts)
    n = NodeFact(node_id=node_id, root_id="root", parent_node_id=None, job_group_id=group,
                 tool="toppic", status=status, output_dir=str(out), metadata=meta)
    if submitted_at:
        n.submitted_at = submitted_at
    await env.store.insert_node(n)
    return n


async def _alias(env, prior: NodeFact, node_id_label: str, group: str, *, metadata: dict | None = None) -> str:
    return await env.jm.record_reused(
        prior, tool="toppic", input_specs=[], params={}, parent_node_id=None, thread_id="t",
        job_group_id=group, metadata={"workflow_step_id": node_id_label, **(metadata or {})})


# ── resolve_origin ──────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_alias_resolves_to_origin_and_a_draft_forked_from_it_does_not(env) -> None:
    orig = await _own(env, "orig", "toppic", {"identifications": {"count": 5}})
    alias_id = await _alias(env, orig, "toppic", "g1")
    alias = await env.store.get_node(alias_id)
    o = await resolve_origin(env.store, alias)
    assert o.via == "alias" and o.node.node_id == "orig"
    draft = NodeFact(node_id="d", root_id="root", parent_node_id=None, job_group_id="g1", tool="toppic",
                     status="PENDING", metadata=dict(alias.metadata))
    od = await resolve_origin(env.store, draft)
    assert od.via == "alias" and od.node is None


# ── the three readers ───────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_run_report_reads_an_aliases_facts_from_its_origin(env) -> None:
    orig = await _own(env, "orig", "search", _SEARCH_FACTS)
    alias = await env.store.get_node(await _alias(env, orig, "search", "g1"))
    assert alias.output_dir is None
    # unresolved (no store): as before, nothing
    assert _read_group_facts([alias])[0] == []
    from topdown_agent.agent.tools._shared import _alias_origins
    origins = await _alias_origins([alias], env.store)
    facts, _ = _read_group_facts([alias], origins)
    assert facts and facts[0]["_node"] == alias.node_id and facts[0]["psm"]["count"] == 3
    assert "header_examples" in await library_check_hint([alias], env.store)


@pytest.mark.asyncio
async def test_run_report_does_not_read_facts_for_an_unfinished_draft_alias(env) -> None:
    orig = await _own(env, "orig", "search", _SEARCH_FACTS)
    alias = await env.store.get_node(await _alias(env, orig, "search", "g1"))
    draft = NodeFact(node_id="d", root_id="root", parent_node_id=None, job_group_id="g1", tool="toppic",
                     status="COMPLETED", metadata={"reused_from": "orig"})
    draft.status = "PENDING"
    from topdown_agent.agent.tools._shared import _alias_origins
    assert await _alias_origins([draft], env.store) == {}
    assert await library_check_hint([draft], env.store) == ""
    assert alias.status == "COMPLETED"


# ── batch summary ───────────────────────────────────────────────────────────

def _batch_step(doc: dict, sid: str = "toppic") -> dict:
    return next(s for s in doc["steps"] if s["step_id"] == sid)


@pytest.mark.asyncio
async def test_batch_of_120_samples_counts_each_sample_once(env) -> None:
    expected: dict[str, int] = {}
    origs: dict[str, NodeFact] = {}
    for i in range(120):
        sk = f"S{i:03d}"
        c = 10 + i
        if i % 4 == 0:                      # a quarter of them are aliases of an earlier run
            o = await _own(env, f"o{i}", f"toppic[{sk}]", {"identifications": {"count": c}}, group="g0")
            origs[sk] = o
            await _alias(env, o, f"toppic[{sk}]", "g1", metadata={"sample_key": sk})
        else:
            await _own(env, f"n{i}", f"toppic[{sk}]", {"identifications": {"count": c}}, group="g1")
        if i % 10 == 0:                     # a retry left an older, different node for the same sample
            await _own(env, f"old{i}", f"toppic[{sk}]", {"identifications": {"count": 999}}, group="g1",
                       submitted_at="2000-01-01T00:00:00Z")
        expected[sk] = c
    from topdown_agent.runtime import facts_batch
    base = env.tmp / "out" / "g1"
    base.mkdir(parents=True, exist_ok=True)
    path = await facts_batch.write_facts_batch(env.store, "g1", base)
    assert path == base / ".run" / "facts_batch.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    f = _batch_step(doc)["facts"]["identifications"]
    assert f["per_sample"] == expected
    assert f["additive"]["count"] == sum(expected.values()) == sum(f["per_sample"].values())
    assert f["shards_counted"] == 120 and f["complete"] is True and f["missing"] == []
    assert len(f["dedupe"]["dropped"]) == 12


@pytest.mark.asyncio
async def test_a_bad_node_is_a_missing_entry_not_a_failure(env) -> None:
    await _own(env, "ok", "toppic[A]", {"identifications": {"count": 4}}, group="g2")
    await _own(env, "failed", "toppic[B]", None, group="g2", status="FAILED")
    await _own(env, "nofacts", "toppic[C]", None, group="g2")
    # an alias whose origin row is gone, one whose facts are junk
    gone = NodeFact(node_id="gone", root_id="root", parent_node_id=None, job_group_id="g2", tool="toppic",
                    status="COMPLETED", metadata={"workflow_step_id": "toppic[D]", "sample_key": "D",
                                                  "reused_from": "no-such"})
    await env.store.insert_node(gone)
    await _own(env, "junk", "toppic[E]", {"identifications": "x", "other": 7}, group="g2")
    from topdown_agent.runtime import facts_batch
    base = env.tmp / "out" / "g2"
    path = await facts_batch.write_facts_batch(env.store, "g2", base)
    assert path is not None
    st = _batch_step(json.loads(path.read_text(encoding="utf-8")))
    f = st["facts"]["identifications"]
    assert f["additive"] == {"count": 4} and f["per_sample"] == {"A": 4} and f["complete"] is False
    why = {m["sample_key"]: m["why"] for m in f["missing"]}
    assert why == {"B": "step_failed", "C": "no_facts", "D": "origin_missing", "E": "no_facts"}


@pytest.mark.asyncio
async def test_batch_write_failure_never_raises(env) -> None:
    from topdown_agent.runtime import facts_batch

    class Boom:
        async def list_nodes_by_job_group(self, g):
            raise RuntimeError("db gone")
    assert await facts_batch.write_facts_batch(Boom(), "g", env.tmp / "x") is None


@pytest.mark.asyncio
async def test_a_finished_workflow_leaves_a_batch_file(env) -> None:
    from tests.runtime.test_dag_runner import _Edge, _Step, _Template
    from topdown_agent.runtime.dag_runner import submit_workflow
    from tests.runtime.test_tmt35_empty_fanout import _service
    raw = env.tmp / "data" / "x.mzML"
    raw.parent.mkdir(exist_ok=True)
    raw.write_text('<?xml version="1.0"?><mzML/>')
    jm = JobManager(service=_service(env.tmp, "exit 0\n"), workspace_root=env.tmp, store=env.store,
                    lineage_store=LineageStore())
    template = _Template(id="p4a2", steps=[_Step("convert", "msconvert")], edges=[])
    ref = await submit_workflow(jm, template=template, raw_files=[str(raw)], fasta_path=None,
                                output_root=env.tmp / "wf", thread_id=TH)
    found = list((env.tmp / "wf").glob("*/.run/facts_batch.json"))
    assert len(found) == 1, ref
    assert json.loads(found[0].read_text(encoding="utf-8"))["schema"] == 1


# ── fix round 1 ─────────────────────────────────────────────────────────────

def _manifest(base: Path, steps: list[dict]) -> None:
    run_records.write_run_manifest(base, {"job_group_id": "g", "steps": steps})


@pytest.mark.asyncio
async def test_a_sample_the_user_excluded_in_the_second_pass_is_not_missing(env) -> None:
    from topdown_agent.runtime import facts_batch
    await _own(env, "ok", "toppic[A]", {"identifications": {"count": 4}}, group="g3")
    await _own(env, "bad", "toppic[B]", None, group="g3", status="FAILED")
    base = env.tmp / "out" / "g3"
    _manifest(base, [{"step_id": "toppic[A]", "tool": "toppic", "status": "COMPLETED"},
                     {"step_id": "toppic[B]", "tool": "toppic", "status": "FAILED", "excluded": True}])
    doc = json.loads((await facts_batch.write_facts_batch(env.store, "g3", base)).read_text("utf-8"))
    st = _batch_step(doc)
    f = st["facts"]["identifications"]
    assert f["missing"] == [] and f["complete"] is True and f["shards_expected"] == 1
    assert st["excluded"] == ["B"]


@pytest.mark.asyncio
async def test_a_step_reused_under_a_scoped_run_is_read_from_its_run_json_node(env) -> None:
    from topdown_agent.runtime import facts_batch
    await _own(env, "mine", "toppic[A]", {"identifications": {"count": 4}}, group="g4")
    await _own(env, "prior", "toppic[R]", {"identifications": {"count": 9}}, group="g-earlier")
    base = env.tmp / "out" / "g4"
    _manifest(base, [{"step_id": "toppic[A]", "tool": "toppic", "status": "COMPLETED"},
                     {"step_id": "toppic[R]", "tool": "toppic", "status": "REUSED",
                      "node_id": "prior", "reused": "pinned"},
                     {"step_id": "toppic[Q]", "tool": "toppic", "status": "REUSED",
                      "node_id": "gone", "reused": "latest"}])
    doc = json.loads((await facts_batch.write_facts_batch(env.store, "g4", base)).read_text("utf-8"))
    f = _batch_step(doc)["facts"]["identifications"]
    assert f["per_sample"] == {"A": 4, "R": 9} and f["additive"]["count"] == 13
    assert [m["sample_key"] for m in f["missing"]] == ["Q"] and f["missing"][0]["why"] == "origin_missing"


@pytest.mark.asyncio
async def test_the_newest_attempt_decides_between_counted_and_missing(env) -> None:
    from topdown_agent.runtime import facts_batch
    await _own(env, "old", "toppic[A]", {"identifications": {"count": 4}}, group="g5",
               submitted_at="2000-01-01T00:00:00Z")
    await _own(env, "new", "toppic[A]", None, group="g5", status="FAILED",
               submitted_at="2001-01-01T00:00:00Z")
    base = env.tmp / "out" / "g5"
    doc = await facts_batch.build_facts_batch(env.store, "g5", base)
    st = _batch_step(doc)
    assert st["missing"] == [{"sample_key": "A", "why": "step_failed"}]
    assert st["facts"].get("identifications", {}).get("per_sample", {}) == {}


@pytest.mark.asyncio
async def test_a_run_that_reused_every_step_still_names_its_batch_file(env) -> None:
    from topdown_agent.runtime import facts_batch
    orig = await _own(env, "orig", "toppic", {"identifications": {"count": 5}}, group="g-earlier")
    alias = await env.store.get_node(await _alias(env, orig, "toppic", "g6abcdefgh"))
    root = env.tmp / "root"
    base = root / "tpl__g6abcdef"
    await facts_batch.write_facts_batch(env.store, "g6abcdefgh", base)
    got = await facts_batch.batch_path_for_nodes([alias], str(root), "g6abcdefgh")
    assert got == str(base / ".run" / "facts_batch.json")


# ── fix round 2 ─────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_a_sample_excluded_by_decision_is_out_of_every_step_and_of_dataset(env) -> None:
    from topdown_agent.runtime import facts_batch
    for sid in ("topfd", "toppic"):
        await _own(env, f"{sid}-A", f"{sid}[A]", {"identifications": {"count": 4}}, group="g7")
    await _own(env, "topfd-B", "topfd[B]", {"identifications": {"count": 6}}, group="g7")   # finished upstream
    await _own(env, "toppic-B", "toppic[B]", None, group="g7", status="FAILED")
    base = env.tmp / "out" / "g7"
    run_records.write_run_manifest(base, {
        "job_group_id": "g7", "passes": [{"pass": 2, "excluded": ["B"]}],
        "steps": [{"step_id": f"{s}[{k}]", "tool": s, "status": "COMPLETED" if (s, k) != ("toppic", "B") else "FAILED"}
                  for s in ("topfd", "toppic") for k in ("A", "B")]})
    doc = await facts_batch.build_facts_batch(env.store, "g7", base)
    assert doc["dataset"] is None or "B" in doc["dataset"]["excluded"]
    for sid in ("topfd", "toppic"):
        st = _batch_step(doc, sid)
        f = st["facts"]["identifications"]
        assert f["per_sample"] == {"A": 4} and f["shards_expected"] == 1 and f["complete"] is True
        assert st["excluded"] == ["B"] and f["missing"] == []


@pytest.mark.asyncio
async def test_a_reused_source_that_failed_is_a_missing_origin(env) -> None:
    from topdown_agent.runtime import facts_batch
    await _own(env, "bad", "toppic[S]", None, group="g-earlier", status="FAILED")
    base = env.tmp / "out" / "g8"
    run_records.write_run_manifest(base, {"job_group_id": "g8", "steps": [
        {"step_id": "toppic[S]", "tool": "toppic", "status": "REUSED", "node_id": "bad", "reused": "latest"}]})
    doc = await facts_batch.build_facts_batch(env.store, "g8", base)
    assert {m["sample_key"]: m["why"] for m in _batch_step(doc)["missing"]} == {"S": "origin_missing"}


@pytest.mark.asyncio
async def test_dataset_excluded_is_the_frozen_plan_plus_the_last_pass(env) -> None:
    from topdown_agent.runtime import facts_batch
    base = env.tmp / "out" / "g9"
    run_records.write_run_manifest(base, {"job_group_id": "g9", "steps": [],
                                          "passes": [{"pass": 1, "excluded": []}, {"pass": 2, "excluded": ["B"]}]})

    class S:
        async def list_nodes_by_job_group(self, g):
            return []

        async def get_run(self, **kw):
            return {"run_id": "r"}

        async def get_run_plan(self, rid):
            return {"samples": {"manifest_id": "m", "version": 1, "excluded": ["N07"]}}
    doc = await facts_batch.build_facts_batch(S(), "g9", base)
    assert doc["dataset"]["excluded"] == ["B", "N07"]
